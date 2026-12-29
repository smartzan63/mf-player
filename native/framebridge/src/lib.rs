//! First-party GPU motion interpolation behind Media3's existing JNI contract.
use jni::{
    objects::{JByteBuffer, JClass, JDoubleArray, JString},
    sys::{jboolean, jdouble, jdoubleArray, jint, jlong, jstring},
    JNIEnv,
};
mod gpu;
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
mod neon_worker;
#[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
mod neon_worker {
    pub struct Worker;
    impl Worker {
        pub fn start(_: usize, _: usize) -> std::io::Result<Self> {
            Err(std::io::Error::other("requires arm64 Android"))
        }
        pub fn enqueue(&mut self, _: u64, _: usize, _: &[u8]) {}
        pub fn disable(&mut self) {}
        pub fn active(&self) -> bool {
            false
        }
        pub fn pause(&mut self, _: bool) {}
        pub fn retarget(&mut self, _: f64, _: f64, _: f64) {}
        pub fn queued(&mut self, _: u64, _: usize, _: u64) {}
        pub fn measured(&mut self, _: u64, _: usize, _: u64, _: bool) {}
        pub fn result(&mut self, _: usize, _: u64) -> Option<Box<[u8; 16320]>> {
            None
        }
    }
}
mod hint;
mod motion;
mod shaders;
mod vulkan;
pub use vulkan::{Crop, DecoderColor, Display, HdrInput, Presented};
mod neural;
mod qnn;
mod rpcmem;
mod vfp;

// NativeInterpolator.FINAL_SOURCE requests a direct copy after the GL grid has drained.
const FINAL_SOURCE: i32 = -1;

/// Coarsest-level motion search mode. Finer levels always search +-2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchQuality {
    /// Coarse radius 4 (default).
    Standard,
    /// Coarse radius 12: reaches larger motion at higher coarse-pass cost.
    Wide,
}
impl SearchQuality {
    /// Native/JNI ids: 0 Standard, 1 Wide. Anything else is an error.
    pub fn from_id(id: i32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::Standard),
            1 => Ok(Self::Wide),
            _ => Err(format!(
                "Unknown interpolation quality id {id}; expected 0 (standard) or 1 (wide)"
            )),
        }
    }
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "standard" => Ok(Self::Standard),
            "wide" => Ok(Self::Wide),
            _ => Err(format!(
                "Unknown interpolation quality {name:?}; expected standard or wide"
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Wide => "wide",
        }
    }
    pub fn coarse_radius(self) -> u32 {
        match self {
            Self::Standard => shaders::COARSE_RADIUS_STANDARD,
            Self::Wide => shaders::COARSE_RADIUS_WIDE,
        }
    }
    pub(crate) fn coarse_defines(self) -> &'static str {
        match self {
            Self::Standard => shaders::COARSE_DEFINES,
            Self::Wide => shaders::COARSE_WIDE_DEFINES,
        }
    }
    fn describe(self) -> String {
        format!(
            "{} motion search (coarse radius {}, fine radius {})",
            self.name(),
            self.coarse_radius(),
            shaders::FINE_RADIUS
        )
    }
}

/// Appended to the backend description while the reduced motion search runs.
const LOW_SEARCH_NOTE: &str = ", reduced motion search (analysis at 1/8)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendPreference {
    Gpu,
    Npu,
}
impl BackendPreference {
    pub fn from_id(id: i32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::Gpu),
            1 => Ok(Self::Npu),
            _ => Err(format!(
                "Unknown interpolation backend id {id}; expected 0 (GPU) or 1 (NPU)"
            )),
        }
    }
}
// One engine per interpolator, built once and never moved on the frame path,
// so boxing the large variant would buy nothing.
#[allow(clippy::large_enum_variant)]
enum Engine {
    Vulkan(vulkan::VulkanEngine),
    Gles(motion::MotionEngine),
}
/// Owns frames and motion fields; EGL/AHB transport stays on Media3's GL thread.
pub struct Interpolator {
    engine: Engine,
    description: String,
    gpu_description: String,
    quality: SearchQuality,
    npu_requested: bool,
    reported_failure: Option<String>,
}
impl Interpolator {
    /// Diagnostic/probe entry: quality from `SMOOTH_QUALITY=standard|wide`
    /// (unset means standard; any other value is an error).
    // Directory is retained in the JNI interface for compatibility; no plugins are loaded.
    pub fn new(
        directory: &str,
        width: usize,
        height: usize,
        source: f64,
        target: f64,
    ) -> Result<Self, String> {
        let quality = match std::env::var("SMOOTH_QUALITY") {
            Ok(name) => {
                SearchQuality::from_name(&name).map_err(|e| format!("SMOOTH_QUALITY: {e}"))?
            }
            Err(std::env::VarError::NotPresent) => SearchQuality::Standard,
            Err(e) => return Err(format!("SMOOTH_QUALITY: {e}")),
        };
        if std::env::var("SMOOTH_ENGINE").as_deref() == Ok("npu") {
            let models = std::env::var("SMOOTH_NPU_MODEL_DIR")
                .map_err(|e| format!("SMOOTH_NPU_MODEL_DIR: {e}"))?;
            let mut engine = Self::new_with_backend(
                directory,
                &models,
                width,
                height,
                source,
                target,
                quality,
                BackendPreference::Npu,
            )?;
            if !engine.npu_active() {
                return Err(engine.description.clone());
            }
            if let Engine::Vulkan(v) = &mut engine.engine {
                v.set_npu_fail_after(neural::diagnostic_fail_after_from_env()?);
            }
            return Ok(engine);
        }
        Self::new_with_quality(directory, width, height, source, target, quality)
    }
    /// Explicit quality; ignores `SMOOTH_QUALITY`.
    pub fn new_with_quality(
        _directory: &str,
        width: usize,
        height: usize,
        source: f64,
        target: f64,
        quality: SearchQuality,
    ) -> Result<Self, String> {
        let requested = std::env::var("SMOOTH_ENGINE").unwrap_or_else(|_| "auto".into());
        Self::new_gpu(width, height, source, target, quality, &requested)
    }
    fn new_gpu(
        width: usize,
        height: usize,
        source: f64,
        target: f64,
        quality: SearchQuality,
        requested: &str,
    ) -> Result<Self, String> {
        let failure = match requested {
            "auto" | "vulkan" => {
                match vulkan::VulkanEngine::new(width, height, source, target, quality) {
                    Ok(engine) => {
                        let description = format!(
                            "Vulkan compute (AHB/EGL transport, blocking fences), {}",
                            quality.describe()
                        );
                        let mut this = Self {
                            engine: Engine::Vulkan(engine),
                            gpu_description: description.clone(),
                            description,
                            quality,
                            npu_requested: false,
                            reported_failure: None,
                        };
                        this.note_low_search();
                        return Ok(this);
                    }
                    Err(error) if requested == "vulkan" => return Err(error),
                    Err(error) => Some(error),
                }
            }
            "gles" => None,
            _ => {
                return Err(format!(
                    "Unknown SMOOTH_ENGINE={requested:?}; expected auto, vulkan or gles"
                ))
            }
        };
        let engine = motion::MotionEngine::new(width, height, source, target, quality)?;
        let backend = match failure {
            Some(reason) => format!("GLES compatibility (Vulkan initialization failed: {reason})"),
            None => "GLES compatibility (explicit)".into(),
        };
        let description = format!("{backend}, {}", quality.describe());
        Ok(Self {
            engine: Engine::Gles(engine),
            gpu_description: description.clone(),
            description,
            quality,
            npu_requested: false,
            reported_failure: None,
        })
    }
    /// Production selection is explicit and ignores diagnostic engine/quality environment values.
    // The parameters mirror the JNI create call one to one.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_backend(
        directory: &str,
        models: &str,
        width: usize,
        height: usize,
        source: f64,
        target: f64,
        quality: SearchQuality,
        backend: BackendPreference,
    ) -> Result<Self, String> {
        // NPU has one model size. Preserve the stored GPU search preference outside this engine.
        let quality = if backend == BackendPreference::Npu {
            SearchQuality::Standard
        } else {
            quality
        };
        let mut this = Self::new_gpu(width, height, source, target, quality, "auto")?;
        this.enable_backend(directory, models, quality, backend);
        Ok(this)
    }
    /// Vulkan-only engine on `display`'s device (the app's Vulkan frame path): decoder
    /// input, [`render_into`](Self::render_into) output, no GL. Backend choice as [`new_with_backend`](Self::new_with_backend).
    // The inputs of new_with_backend plus the display; its one caller holds them separately.
    #[allow(clippy::too_many_arguments)]
    pub fn new_on_display(
        display: &vulkan::Display,
        directory: &str,
        models: &str,
        width: usize,
        height: usize,
        source: f64,
        target: f64,
        backend: BackendPreference,
    ) -> Result<Self, String> {
        let quality = SearchQuality::Standard;
        let engine = display.engine(width, height, source, target)?;
        let description = format!(
            "Vulkan compute (decoder input, Vulkan present, blocking fences), {}",
            quality.describe()
        );
        let mut this = Self {
            engine: Engine::Vulkan(engine),
            gpu_description: description.clone(),
            description,
            quality,
            npu_requested: false,
            reported_failure: None,
        };
        this.note_low_search();
        this.enable_backend(directory, models, quality, backend);
        Ok(this)
    }
    /// NPU requested: enables it, or keeps the GPU and records why.
    fn enable_backend(
        &mut self,
        directory: &str,
        models: &str,
        quality: SearchQuality,
        backend: BackendPreference,
    ) {
        if backend == BackendPreference::Gpu {
            return;
        }
        let this = self;
        this.npu_requested = true;
        let result = match &mut this.engine {
            Engine::Vulkan(v) => v.enable_npu(directory, models, quality),
            Engine::Gles(_) => {
                Err("NPU synthesis requires Vulkan; this device selected GLES compatibility".into())
            }
        };
        match result {
            Ok(()) => {
                if let Engine::Vulkan(v) = &this.engine {
                    this.description = format!(
                        "NPU / Vulkan synthesis: {}",
                        v.npu_description()
                            .unwrap_or_else(|| "HTP model active".into())
                    );
                }
            }
            Err(reason) => {
                neural::log(&format!("NPU unavailable; retaining GPU: {reason}"));
                this.description = format!("{}; NPU fallback: {reason}", this.gpu_description);
                this.reported_failure = Some(reason);
            }
        }
    }
    pub fn npu_active(&self) -> bool {
        matches!(&self.engine,Engine::Vulkan(v) if v.npu_active())
    }
    pub fn npu_availability(
        directory: &str,
        models: &str,
        _quality: SearchQuality,
    ) -> Result<String, String> {
        neural::probe(directory, models, SearchQuality::Standard)
    }
    fn refresh_backend(&mut self) {
        if !self.npu_requested {
            return;
        }
        if let Engine::Vulkan(v) = &self.engine {
            if let Some(reason) = v.npu_failure() {
                if self.reported_failure.as_deref() != Some(reason) {
                    self.description = format!("{}; NPU fallback: {reason}", self.gpu_description);
                    self.reported_failure = Some(reason.to_owned());
                }
            }
        }
    }
    pub fn quality(&self) -> SearchQuality {
        self.quality
    }
    pub fn backend_description(&self) -> &str {
        &self.description
    }
    pub fn enable_texture_path(&mut self) -> bool {
        true
    }
    pub fn queue(&mut self, rgba: &[u8], pts: i64) -> Result<(), String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.queue(rgba, pts),
            Engine::Gles(e) => e.queue(rgba, pts),
        }
    }
    pub fn queue_texture(&mut self, texture: u32, pts: i64) -> Result<(), String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.queue_texture(texture, pts),
            Engine::Gles(e) => e.queue_texture(texture, pts),
        }
    }
    pub fn render(&mut self, index: i32, rgba: &mut [u8]) -> Result<bool, String> {
        let result = match &mut self.engine {
            Engine::Vulkan(e) => e.render(index, rgba),
            Engine::Gles(e) => e.render(index, rgba),
        };
        self.refresh_backend();
        result
    }
    pub fn render_texture(&mut self, index: i32, texture: u32) -> Result<bool, String> {
        let result = match &mut self.engine {
            Engine::Vulkan(e) => e.render_texture(index, texture),
            Engine::Gles(e) => e.render_texture(index, texture),
        };
        self.refresh_backend();
        result
    }
    pub fn end(&mut self) {
        match &mut self.engine {
            Engine::Vulkan(e) => e.end(),
            Engine::Gles(e) => e.end(),
        }
    }
    /// Generated-frame level (`vulkan::GENERATED_LEVELS`); false: the GLES engine has none.
    pub fn set_generated_level(&mut self, level: u8) -> Result<bool, String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.set_generated_level(level).map(|_| true),
            Engine::Gles(_) => Ok(false),
        }
    }
    /// Decoder input (`VulkanEngine::queue_hardware_buffer`); the GLES engine has none.
    /// # Safety
    /// `ahb` is a live AHardwareBuffer whose producer finished writing it.
    pub unsafe fn queue_hardware_buffer(
        &mut self,
        ahb: *mut std::ffi::c_void,
        crop: vulkan::Crop,
        color: vulkan::DecoderColor,
        pts: i64,
    ) -> Result<(), String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.queue_hardware_buffer(ahb, crop, color, pts),
            Engine::Gles(_) => Err("decoder input needs the Vulkan engine".into()),
        }
    }
    /// The decoder is about to free `ahb`.
    pub fn forget_hardware_buffer(&mut self, ahb: *mut std::ffi::c_void) -> Result<(), String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.forget_hardware_buffer(ahb),
            Engine::Gles(_) => Ok(()),
        }
    }
    /// Generated outputs written straight into the caller's output textures (`VulkanEngine::adopt_outputs`); false: the GLES engine copies.
    pub fn adopt_output_textures(&mut self) -> bool {
        match &mut self.engine {
            Engine::Vulkan(e) => {
                e.adopt_outputs();
                true
            }
            Engine::Gles(_) => false,
        }
    }
    /// The caller is about to delete `texture`, an output texture it rendered into.
    pub fn forget_output_texture(&mut self, texture: u32) -> Result<(), String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.forget_output(texture),
            Engine::Gles(_) => Ok(()),
        }
    }
    /// Output rate change from output `index` (the next one): the new origin time (us); None: the GLES engine cannot.
    /// Predicted engine time per source pair and the source interval, both in
    /// microseconds, at output rate `fps` (Vulkan without the NPU only).
    pub fn predicted_pair_cost(&self, fps: f64) -> Option<(f64, f64)> {
        match &self.engine {
            Engine::Vulkan(e) => e
                .predicted_pair_us(fps)
                .map(|p| (p, e.source_interval_us())),
            Engine::Gles(_) => None,
        }
    }
    /// The cost governor's average wall time per source pair at the current output rate and the
    /// source interval, in microseconds (NPU included); None: GLES, or no pair yet.
    pub fn governor_pair_cost(&self) -> Option<(f64, f64)> {
        match &self.engine {
            Engine::Vulkan(e) => e.governor_pair_us().map(|p| (p, e.source_interval_us())),
            Engine::Gles(_) => None,
        }
    }
    /// As [`predicted_pair_cost`](Self::predicted_pair_cost) with the reduced motion search
    /// (`VulkanEngine::low_search_pair_us`); None: not offered (GLES, NPU) or no measurement yet.
    pub fn low_search_pair_cost(&self, fps: f64) -> Option<(f64, f64)> {
        match &self.engine {
            Engine::Vulkan(e) => e
                .low_search_pair_us(fps)
                .map(|p| (p, e.source_interval_us())),
            Engine::Gles(_) => None,
        }
    }
    /// Measured cost of the current search (`VulkanEngine::cost_model`); None: the GLES engine has none.
    pub fn cost_model(&self) -> Option<(f64, f64, u32, bool)> {
        match &self.engine {
            Engine::Vulkan(e) => Some(e.cost_model()),
            Engine::Gles(_) => None,
        }
    }
    /// Whether the last output was generated (`VulkanEngine::last_output_generated`); false for GLES.
    pub fn last_output_generated(&self) -> bool {
        match &self.engine {
            Engine::Vulkan(e) => e.last_output_generated(),
            Engine::Gles(_) => false,
        }
    }
    /// Source rate and generated level (`VulkanEngine::rate_and_level`); None for GLES.
    pub fn rate_and_level(&self) -> Option<(f64, u8)> {
        match &self.engine {
            Engine::Vulkan(e) => Some(e.rate_and_level()),
            Engine::Gles(_) => None,
        }
    }
    /// Switches the engine to the reduced motion search (`VulkanEngine::enable_low_search`); false: not offered.
    pub fn enable_low_search(&mut self) -> Result<bool, String> {
        let on = match &mut self.engine {
            Engine::Vulkan(e) => e.enable_low_search()?,
            Engine::Gles(_) => false,
        };
        if on {
            self.note_low_search();
        }
        Ok(on)
    }
    fn note_low_search(&mut self) {
        let low = matches!(&self.engine,Engine::Vulkan(v) if v.low_search());
        if low && !self.gpu_description.ends_with(LOW_SEARCH_NOTE) {
            // Low search runs only without the NPU, so the description is the GPU one (plus a fallback reason).
            self.gpu_description.push_str(LOW_SEARCH_NOTE);
            self.description.push_str(LOW_SEARCH_NOTE);
        }
    }
    /// The ladder's performance hint rule (`VulkanEngine::cost_limited`); the GLES engine has no hint.
    pub fn cost_limited(&mut self, limited: bool, reason: &str) {
        if let Engine::Vulkan(e) = &mut self.engine {
            e.cost_limited(limited, reason)
        }
    }
    /// Debug rung hold window (`VulkanEngine::hold_window`); the GLES engine has no pass timing.
    pub fn hold_window(&self, label: &str) {
        if let Engine::Vulkan(e) = &self.engine {
            e.hold_window(label)
        }
    }
    /// Surface lost or back (`VulkanEngine::pause_hint`).
    pub fn pause_hint(&mut self, paused: bool) {
        if let Engine::Vulkan(e) = &mut self.engine {
            e.pause_hint(paused)
        }
    }
    pub fn retarget(&mut self, fps: f64, index: i64) -> Result<Option<f64>, String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.retarget(fps, index).map(Some),
            Engine::Gles(_) => Ok(None),
        }
    }
    /// Window presentation (`VulkanEngine::attach_window`); the GLES engine has none.
    /// # Safety
    /// `window` is a live `ANativeWindow` with no other producer connected.
    pub unsafe fn attach_window(
        &mut self,
        window: *mut std::ffi::c_void,
        width: u32,
        height: u32,
        rotation_degrees: u32,
    ) -> Result<String, String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.attach_window(window, width, height, rotation_degrees),
            Engine::Gles(_) => Err("window presentation needs the Vulkan engine".into()),
        }
    }
    /// Stops using the window before returning.
    pub fn detach_window(&mut self) {
        if let Engine::Vulkan(e) = &mut self.engine {
            e.detach_window()
        }
    }
    pub(crate) fn render_for_display(
        &mut self,
        display: &mut Display,
        index: i32,
        id: usize,
    ) -> Result<bool, String> {
        let result = match &mut self.engine {
            Engine::Vulkan(e) => display.render(e, index, id),
            Engine::Gles(_) => Err("display output requires Vulkan".into()),
        };
        self.refresh_backend();
        result
    }
    /// Vulkan-only output into a display image (`VulkanEngine::render_into`).
    pub fn render_into(
        &mut self,
        index: i32,
        target: (ash::vk::Image, ash::vk::ImageView),
    ) -> Result<bool, String> {
        let result = match &mut self.engine {
            Engine::Vulkan(e) => e.render_into(index, target),
            Engine::Gles(_) => Err("Vulkan output needs the Vulkan engine".into()),
        };
        self.refresh_backend();
        result
    }
    /// Presents the last rendered output `index` at `desired_present_ns` (CLOCK_MONOTONIC, 0: as soon as possible).
    pub fn present(&mut self, index: i64, desired_present_ns: i64) -> Result<Presented, String> {
        match &mut self.engine {
            Engine::Vulkan(e) => e.present(index, desired_present_ns),
            Engine::Gles(_) => Err("window presentation needs the Vulkan engine".into()),
        }
    }
}

/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_npuAvailability(
    mut env: JNIEnv,
    _: JClass,
    directory: JString,
    models: JString,
    quality: jint,
) -> jstring {
    let result = (|| -> Result<(), String> {
        let quality = SearchQuality::from_id(quality)?;
        let directory: String = env
            .get_string(&directory)
            .map_err(|e| e.to_string())?
            .into();
        let models: String = env.get_string(&models).map_err(|e| e.to_string())?.into();
        Interpolator::npu_availability(&directory, &models, quality).map(|_| ())
    })();
    let reason = result.err().unwrap_or_default();
    match env.new_string(reason) {
        Ok(s) => s.into_raw(),
        Err(e) => {
            throw(&mut env, e.to_string());
            std::ptr::null_mut()
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_createWithBackend(
    mut env: JNIEnv,
    _: JClass,
    directory: JString,
    models: JString,
    w: jint,
    h: jint,
    source: jdouble,
    target: jdouble,
    quality: jint,
    backend: jint,
) -> jlong {
    let result = (|| {
        let quality = SearchQuality::from_id(quality)?;
        let backend = BackendPreference::from_id(backend)?;
        let directory: String = env
            .get_string(&directory)
            .map_err(|e| e.to_string())?
            .into();
        let models: String = env.get_string(&models).map_err(|e| e.to_string())?.into();
        Interpolator::new_with_backend(
            &directory, &models, w as usize, h as usize, source, target, quality, backend,
        )
    })();
    match result {
        Ok(s) => Box::into_raw(Box::new(s)) as jlong,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_backendDescription(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jstring {
    let result = (|| {
        let description = state(handle)?.backend_description();
        env.new_string(description)
            .map(|s| s.into_raw())
            .map_err(|e| e.to_string())
    })();
    match result {
        Ok(s) => s,
        Err(e) => {
            throw(&mut env, e);
            std::ptr::null_mut()
        }
    }
}

fn throw(env: &mut JNIEnv, error: String) {
    let _ = env.throw_new("java/lang/IllegalStateException", error);
}
unsafe fn state<'a>(handle: jlong) -> Result<&'a mut Interpolator, String> {
    if handle == 0 {
        Err("Interpolator is closed".into())
    } else {
        Ok(&mut *(handle as *mut Interpolator))
    }
}

/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_create(
    mut env: JNIEnv,
    _: JClass,
    dir: JString,
    w: jint,
    h: jint,
    source: jdouble,
    target: jdouble,
) -> jlong {
    // Legacy signature: always Standard, independent of SMOOTH_QUALITY.
    create_engine(
        &mut env,
        &dir,
        w,
        h,
        source,
        target,
        Ok(SearchQuality::Standard),
    )
}
/// `quality`: 0 Standard, 1 Wide; other ids throw. Ignores `SMOOTH_QUALITY`.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_createWithQuality(
    mut env: JNIEnv,
    _: JClass,
    dir: JString,
    w: jint,
    h: jint,
    source: jdouble,
    target: jdouble,
    quality: jint,
) -> jlong {
    create_engine(
        &mut env,
        &dir,
        w,
        h,
        source,
        target,
        SearchQuality::from_id(quality),
    )
}
fn create_engine(
    env: &mut JNIEnv,
    dir: &JString,
    w: jint,
    h: jint,
    source: jdouble,
    target: jdouble,
    quality: Result<SearchQuality, String>,
) -> jlong {
    let result = (|| {
        let quality = quality?;
        let directory: String = env.get_string(dir).map_err(|e| e.to_string())?.into();
        Interpolator::new_with_quality(&directory, w as usize, h as usize, source, target, quality)
    })();
    match result {
        Ok(s) => Box::into_raw(Box::new(s)) as jlong,
        Err(e) => {
            throw(env, e);
            0
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
/// `buffer` is a direct buffer that Java does not read or write until this call returns.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_queue(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    buffer: JByteBuffer,
    pts: jlong,
) {
    let result = (|| {
        let size = env
            .get_direct_buffer_capacity(&buffer)
            .map_err(|e| e.to_string())?;
        let p = env
            .get_direct_buffer_address(&buffer)
            .map_err(|e| e.to_string())?;
        state(handle)?.queue(std::slice::from_raw_parts(p, size), pts)
    })();
    if let Err(e) = result {
        throw(&mut env, e);
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
/// `buffer` is a direct buffer that Java does not read or write until this call returns.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_render(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    index: jint,
    buffer: JByteBuffer,
) -> jboolean {
    let result = (|| {
        let size = env
            .get_direct_buffer_capacity(&buffer)
            .map_err(|e| e.to_string())?;
        let p = env
            .get_direct_buffer_address(&buffer)
            .map_err(|e| e.to_string())?;
        state(handle)?.render(index, std::slice::from_raw_parts_mut(p, size))
    })();
    match result {
        Ok(ready) => ready as jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_enableTexturePath(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jboolean {
    match state(handle) {
        Ok(s) => s.enable_texture_path() as jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_queueTexture(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    texture: jint,
    pts: jlong,
) {
    let result = (|| {
        if texture <= 0 {
            return Err(format!("Invalid input texture ID {texture}"));
        }
        state(handle)?.queue_texture(texture as u32, pts)
    })();
    if let Err(e) = result {
        throw(&mut env, e);
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_renderTexture(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    index: jint,
    texture: jint,
) -> jboolean {
    let result = (|| {
        if texture <= 0 {
            return Err(format!("Invalid output texture ID {texture}"));
        }
        state(handle)?.render_texture(index, texture as u32)
    })();
    match result {
        Ok(ready) => ready as jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_adoptOutputTextures(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jboolean {
    match state(handle) {
        Ok(s) => s.adopt_output_textures() as jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_forgetOutputTexture(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    texture: jint,
) {
    let result = (|| {
        if texture <= 0 {
            return Err(format!("Invalid output texture ID {texture}"));
        }
        state(handle)?.forget_output_texture(texture as u32)
    })();
    if let Err(e) = result {
        throw(&mut env, e);
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_setGeneratedLevel(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    level: jint,
) -> jboolean {
    let result = (|| {
        let level = u8::try_from(level).map_err(|_| format!("Invalid generated level {level}"))?;
        state(handle)?.set_generated_level(level)
    })();
    match result {
        Ok(applied) => applied as jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_retarget(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    fps: jdouble,
    index: jint,
) -> jdouble {
    match state(handle).and_then(|s| s.retarget(fps, i64::from(index))) {
        Ok(origin) => origin.unwrap_or(f64::NAN),
        Err(e) => {
            throw(&mut env, e);
            f64::NAN
        }
    }
}
/// Predicted engine time per source pair at `fps` as a fraction of the source
/// interval; NaN while unmeasured or for an engine without a cost model.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_pairCostRatio(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    fps: jdouble,
) -> jdouble {
    match state(handle) {
        Ok(s) => s
            .predicted_pair_cost(fps)
            .map_or(f64::NAN, |(pair, interval)| pair / interval),
        Err(e) => {
            throw(&mut env, e);
            f64::NAN
        }
    }
}
/// The cost governor's average wall time per source pair at the current output rate as a fraction
/// of the source interval (NPU included); NaN for GLES or before the first pair.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_governorCostRatio(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jdouble {
    match state(handle) {
        Ok(s) => s
            .governor_pair_cost()
            .map_or(f64::NAN, |(pair, interval)| pair / interval),
        Err(e) => {
            throw(&mut env, e);
            f64::NAN
        }
    }
}
/// [`pairCostRatio`](Java_com_brouken_player_interpolation_NativeInterpolator_pairCostRatio) with the
/// reduced motion search; NaN when not offered or unmeasured.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_lowSearchCostRatio(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    fps: jdouble,
) -> jdouble {
    match state(handle) {
        Ok(s) => s
            .low_search_pair_cost(fps)
            .map_or(f64::NAN, |(pair, interval)| pair / interval),
        Err(e) => {
            throw(&mut env, e);
            f64::NAN
        }
    }
}
/// The ladder's performance hint rule: `limited` latches the engine's ADPF session.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_costLimited(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    limited: jboolean,
    reason: JString,
) {
    let reason: String = match env.get_string(&reason) {
        Ok(r) => r.into(),
        Err(e) => {
            throw(&mut env, e.to_string());
            return;
        }
    };
    match state(handle) {
        Ok(s) => s.cost_limited(limited != 0, &reason),
        Err(e) => throw(&mut env, e),
    }
}
/// Switches to the reduced motion search; false when not offered.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_enableLowSearch(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jboolean {
    match state(handle).and_then(|s| s.enable_low_search()) {
        Ok(on) => on as jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}
/// For the performance test: `[first_us, extra_us, measured outputs, npu active 0|1]` of the
/// current search; NaN terms while unmeasured, null for the GLES engine.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_costModel<
    'l,
>(
    mut env: JNIEnv<'l>,
    _: JClass,
    handle: jlong,
) -> jdoubleArray {
    let result = state(handle).map(|s| s.cost_model());
    match result {
        Ok(Some((first, extra, samples, npu))) => doubles(
            &mut env,
            &[
                first,
                extra,
                f64::from(samples),
                if npu { 1.0 } else { 0.0 },
            ],
        ),
        Ok(None) => std::ptr::null_mut(),
        Err(e) => {
            throw(&mut env, e);
            std::ptr::null_mut()
        }
    }
}
/// For the FPS overlay: `[microseconds, outputs]` of the player GPU time summed over every
/// Vulkan engine of this process (`vulkan::player_gpu_totals`); needs no handle or GL context.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_playerGpuTotals<
    'l,
>(
    mut env: JNIEnv<'l>,
    _: JClass,
) -> jdoubleArray {
    let (us, outputs) = vulkan::player_gpu_totals();
    doubles(&mut env, &[us as f64, outputs as f64])
}
/// The performance limit (`smooth_timeline::limit::plan`). `costs` is
/// `[normal first, normal extra, reduced first, reduced extra]` in us at 1920x1080 (NaN: not
/// measured), `ladder_rates` the player's descending ladder. Returns `[best, then per position
/// (Saver..Max) rung index, rung fps, pair us]`, -1 or NaN where none.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_limitPlan<
    'l,
>(
    mut env: JNIEnv<'l>,
    _: JClass,
    costs: JDoubleArray<'l>,
    source_fps: jdouble,
    ladder_rates: JDoubleArray<'l>,
    scale: jdouble,
) -> jdoubleArray {
    use smooth_timeline::limit;
    let result = (|| -> Result<Vec<f64>, String> {
        let costs = read_doubles(&mut env, &costs)?;
        let rates = read_doubles(&mut env, &ladder_rates)?;
        if costs.len() != 4
            || rates.is_empty()
            || source_fps.is_nan()
            || source_fps <= 0.0
            || scale.is_nan()
            || scale <= 0.0
        {
            return Err(format!(
                "limitPlan: costs {costs:?}, rates {rates:?}, source {source_fps}, scale {scale}"
            ));
        }
        let measured = limit::Measured::from_costs([costs[0], costs[1], costs[2], costs[3]]);
        let plan = limit::plan(&measured, scale, source_fps, &rates);
        let rungs = smooth_timeline::rungs_for(&rates, source_fps);
        let mut out = vec![limit::best(&plan).map_or(-1.0, |b| b as f64)];
        for s in plan {
            match s {
                Some(s) => out.extend([
                    s.rung.map_or(-1.0, |r| r as f64),
                    s.rung.map_or(f64::NAN, |r| rungs[r]),
                    s.pair_us,
                ]),
                None => out.extend([-1.0, f64::NAN, f64::NAN]),
            }
        }
        Ok(out)
    })();
    match result {
        Ok(v) => doubles(&mut env, &v),
        Err(e) => {
            throw(&mut env, e);
            std::ptr::null_mut()
        }
    }
}
/// `[first_us, extra_us]` from the mean time per source pair at levels 3 and 0
/// (`limit::fit_from_levels`, the NPU's measurement); null when they give no valid cost.
///
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_fitCost<
    'l,
>(
    mut env: JNIEnv<'l>,
    _: JClass,
    source_fps: jdouble,
    fps: jdouble,
    level3_pair_us: jdouble,
    level0_pair_us: jdouble,
) -> jdoubleArray {
    match smooth_timeline::limit::fit_from_levels(source_fps, fps, level3_pair_us, level0_pair_us) {
        Some(c) => doubles(&mut env, &[c.first_us, c.extra_us]),
        None => std::ptr::null_mut(),
    }
}
/// Whether a stored performance result applies now (`limit::applies`):
/// 0 yes, 1 rerun (engine changed), 2 other power-save state, 3 other refresh rate.
#[no_mangle]
pub extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_limitApplies(
    _: JNIEnv,
    _: JClass,
    stored_engine: jint,
    stored_power_save: jboolean,
    stored_hz: jdouble,
    engine: jint,
    power_save: jboolean,
    hz: jdouble,
) -> jint {
    use smooth_timeline::limit::{applies, Applies, Conditions};
    let stored = Conditions {
        engine_version: stored_engine,
        power_save: stored_power_save != 0,
        refresh_hz: stored_hz,
        charging: false,
    };
    let now = Conditions {
        engine_version: engine,
        power_save: power_save != 0,
        refresh_hz: hz,
        charging: false,
    };
    match applies(&stored, &now) {
        Applies::Yes => 0,
        Applies::Rerun => 1,
        Applies::PowerSave => 2,
        Applies::Refresh => 3,
    }
}
/// `limit::first_run_needed` (negative: none stored).
#[no_mangle]
pub extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_firstRunNeeded(
    _: JNIEnv,
    _: JClass,
    result_engine: jint,
    declined_engine: jint,
    failed_engine: jint,
    failed_build: jint,
    engine: jint,
    build: jint,
) -> jboolean {
    u8::from(smooth_timeline::limit::first_run_needed(
        result_engine,
        declined_engine,
        failed_engine,
        failed_build,
        engine,
        build,
    ))
}
/// `limit::prior_pair_us`: the GL path's start prediction, the performance test's cost scaled by
/// `scale` and by `limit::PRIOR_PLAYBACK_FACTOR` (no fixed work on this path); NaN when the cost
/// terms are not usable.
#[no_mangle]
pub extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_priorPairUs(
    _: JNIEnv,
    _: JClass,
    first_us: jdouble,
    extra_us: jdouble,
    scale: jdouble,
    source_fps: jdouble,
    fps: jdouble,
    level: jint,
) -> jdouble {
    use smooth_timeline::limit;
    match (limit::Cost::new(first_us, extra_us), u8::try_from(level)) {
        (Some(cost), Ok(level)) if source_fps > 0.0 && scale > 0.0 => limit::prior_pair_us(
            cost,
            scale,
            limit::FixedWork::default(),
            source_fps,
            fps,
            level,
        ),
        _ => f64::NAN,
    }
}
fn read_doubles(env: &mut JNIEnv, array: &JDoubleArray) -> Result<Vec<f64>, String> {
    let n = env.get_array_length(array).map_err(|e| e.to_string())?;
    let mut v = vec![0.0; n as usize];
    env.get_double_array_region(array, 0, &mut v)
        .map_err(|e| e.to_string())?;
    Ok(v)
}
fn doubles(env: &mut JNIEnv, values: &[f64]) -> jdoubleArray {
    let made = env
        .new_double_array(values.len() as i32)
        .and_then(|a| env.set_double_array_region(&a, 0, values).map(|()| a));
    match made {
        Ok(a) => a.into_raw(),
        Err(e) => {
            throw(env, e.to_string());
            std::ptr::null_mut()
        }
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`,
/// and no other call uses the same handle at the same time.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_end(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) {
    match state(handle) {
        Ok(s) => s.end(),
        Err(e) => throw(&mut env, e),
    }
}
/// # Safety
/// Only the JVM calls this, through JNI, on an attached thread with a valid `env`.
/// `handle` is 0 or a value from a create call that was not yet passed to `destroy`.
/// No call may use it during or after this one.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_NativeInterpolator_destroy(
    _: JNIEnv,
    _: JClass,
    handle: jlong,
) {
    if handle != 0 {
        drop(Box::from_raw(handle as *mut Interpolator));
    }
}
