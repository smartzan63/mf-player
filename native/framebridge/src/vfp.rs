//! JNI side of the Vulkan frame path: `VulkanFramePath.java`
//! forwards Media3's `VideoFrameProcessor` calls here, all on one worker
//! thread. The decisions are the timeline [`Session`]; this file only
//! implements its [`Backend`] on a [`Display`] plus per-segment engines and
//! turns its notices into Java callbacks after each call returns.
//!
//! Inputs are decoder frames held by Java as `Image` + `HardwareBuffer`
//! (ids chosen by Java); their AHardwareBuffer pointers stay valid until the
//! `onNativeReleaseInput(id)` callback, after which Java closes them.

use std::collections::HashMap;
use std::ffi::c_void;

use jni::objects::{GlobalRef, JByteArray, JClass, JDoubleArray, JObject, JString, JValue};
use jni::sys::{jboolean, jdouble, jfloat, jint, jlong, jstring};
use jni::JNIEnv;
use smooth_timeline::limit::{self, WorkMean};
use smooth_timeline::rate::LADDER_COST_MARGIN;
use smooth_timeline::session::{Backend, Notice, Session, MAX_IMAGES};
use smooth_timeline::{Config, Hold};

use crate::vulkan::{Crop, DecoderColor, Display};
use crate::{neural, BackendPreference, Interpolator, SearchQuality};

/// `C.TIME_UNSET`.
const TIME_UNSET: i64 = i64::MIN + 1;
/// Outputs between polls of the actual backend while the NPU is requested (as FISP).
const BACKEND_POLL_INTERVAL: u64 = 32;

type FromHardwareBuffer = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type FromSurface = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type WindowRelease = unsafe extern "C" fn(*mut c_void);

extern "C" {
    fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}

/// `AHardwareBuffer_fromHardwareBuffer`, `ANativeWindow_fromSurface`, `ANativeWindow_release` (libandroid, API 26).
struct Jni {
    from_hardware_buffer: FromHardwareBuffer,
    from_surface: FromSurface,
    window_release: WindowRelease,
}

impl Jni {
    fn load() -> Result<Self, String> {
        // SAFETY: plain dynamic loading; signatures follow the NDK headers.
        unsafe {
            let lib = dlopen(c"libandroid.so".as_ptr(), 2);
            if lib.is_null() {
                return Err("dlopen(libandroid.so) failed".into());
            }
            let sym = |name: &std::ffi::CStr| {
                let p = dlsym(lib, name.as_ptr());
                if p.is_null() {
                    Err(format!("libandroid lacks {}", name.to_string_lossy()))
                } else {
                    Ok(p)
                }
            };
            Ok(Jni {
                from_hardware_buffer: std::mem::transmute::<*mut c_void, FromHardwareBuffer>(sym(
                    c"AHardwareBuffer_fromHardwareBuffer",
                )?),
                from_surface: std::mem::transmute::<*mut c_void, FromSurface>(sym(
                    c"ANativeWindow_fromSurface",
                )?),
                window_release: std::mem::transmute::<*mut c_void, WindowRelease>(sym(
                    c"ANativeWindow_release",
                )?),
            })
        }
    }
}

/// What Java hears after a call, in order.
enum Out {
    Notice(Notice),
    Release(u64),
}

struct VkBackend {
    // Drop order: the engine before the device's other images.
    engine: Option<Interpolator>,
    display: Display,
    queued_ns: Option<i64>,
    inputs: HashMap<u64, (*mut c_void, Crop, DecoderColor)>,
    /// How the current stream's buffers are converted (set by `registerStream`).
    color: DecoderColor,
    out: Vec<Out>,
    backend: BackendPreference,
    runtime_directory: String,
    model_directory: String,
    last_backend: Option<String>,
    outputs: u64,
    /// The surface is gone: engines keep their performance hint session closed.
    hint_paused: bool,
    /// Worker work outside the engine's cost model: decoder-input conversion per
    /// queued source, each output the engine does not generate, each present. One set
    /// read while the output runs at an interpolating rung (`[0]`) and one at plain (`[1]`), kept
    /// per stream size for the app process ([`FIXED_MEMORY`]).
    /// The fourth mean tracks discounted acquisition time for diagnostics only.
    fixed: [[WorkMean; 4]; 2],
    fixed_size: (i32, i32),
    /// The engine's output rate: which reading a sample belongs to.
    output_fps: f64,
    /// The performance test's engine cost for this path's search at 1920x1080
    /// (GPU backend only): the start prediction while the engine has no measurement.
    prior: Option<limit::Cost>,
    /// A prediction at an interpolating rate used a plain reading and said so (once per size).
    plain_noted: bool,
}

/// Stream size and its fixed-work readings.
type FixedReadings = ((i32, i32), [[WorkMean; 4]; 2]);

/// Fixed-work readings per stream size for the app process: a new path or engine of
/// a size measured before starts with them (the ladder memory's counterpart for the worker work).
static FIXED_MEMORY: std::sync::Mutex<Vec<FixedReadings>> = std::sync::Mutex::new(Vec::new());

impl VkBackend {
    /// The [`limit::FixedReadings`] measured so far.
    fn readings(&self) -> limit::FixedReadings {
        let terms = |set: &[WorkMean; 4]| [set[0].us(), set[1].us(), set[2].us()];
        limit::FixedReadings {
            interpolating: terms(&self.fixed[0]),
            plain: terms(&self.fixed[1]),
        }
    }
    /// Index of the reading a sample taken now belongs to.
    fn reading_index(&self) -> usize {
        match self.engine.as_ref().and_then(|e| e.rate_and_level()) {
            Some((source_fps, _)) if self.output_fps <= source_fps * 1.001 => 1,
            _ => 0,
        }
    }
    /// The fixed work per source pair at `fps` and its reading ([`limit::fixed_for`]),
    /// 0 without an engine. A plain reading for an interpolating rate is logged once.
    fn fixed_pair(&mut self, fps: f64) -> (f64, limit::FixedReading) {
        let Some((source_fps, level)) = self.engine.as_ref().and_then(|e| e.rate_and_level())
        else {
            return (0.0, limit::FixedReading::None);
        };
        let (work, reading) = limit::fixed_for(&self.readings(), source_fps, fps);
        let us = limit::fixed_pair_us(work, source_fps, fps, level);
        if reading == limit::FixedReading::Plain && fps > source_fps * 1.001 && !self.plain_noted {
            self.plain_noted = true;
            neural::log(&format!(
                "Fixed work at {fps:.3} fps predicted from a plain reading: {:.1} ms per source pair (no reading at an interpolating rung for {}x{} yet; plain readings run high)",
                us / 1000.0,
                self.fixed_size.0,
                self.fixed_size.1
            ));
        }
        (us, reading)
    }
    /// The fixed work per source pair at `fps`, 0 without an engine.
    fn fixed_pair_us(&mut self, fps: f64) -> f64 {
        self.fixed_pair(fps).0
    }
    /// Stores the readings for the app process.
    fn remember_fixed(&self) {
        if self.fixed_size == (0, 0) {
            return;
        }
        if let Ok(mut m) = FIXED_MEMORY.lock() {
            match m.iter_mut().find(|e| e.0 == self.fixed_size) {
                Some(e) => e.1 = self.fixed,
                None => m.push((self.fixed_size, self.fixed)),
            }
        }
    }
    fn engine(&mut self) -> Result<&mut Interpolator, String> {
        self.engine.as_mut().ok_or_else(|| "no engine".into())
    }
    fn input(&self, id: u64) -> Result<(*mut c_void, Crop, DecoderColor), String> {
        self.inputs
            .get(&id)
            .copied()
            .ok_or_else(|| format!("input {id} unknown"))
    }
    /// FISP `reportBackend`: NPU requested only, on change.
    fn report_backend(&mut self) {
        if self.backend != BackendPreference::Npu {
            return;
        }
        let Some(description) = self
            .engine
            .as_ref()
            .map(|e| e.backend_description().to_owned())
        else {
            return;
        };
        if self.last_backend.as_deref() != Some(description.as_str()) {
            neural::log(&format!(
                "Interpolation backend changed (NPU requested): {description}"
            ));
            self.last_backend = Some(description.clone());
            self.out.push(Out::Notice(Notice::Backend(description)));
        }
    }
    /// Surface lost or back: closes or allows the engine's hint session.
    fn pause_hint(&mut self, paused: bool) {
        self.hint_paused = paused;
        if let Some(e) = &mut self.engine {
            e.pause_hint(paused);
        }
    }
}

impl Backend for VkBackend {
    fn create_engine(
        &mut self,
        width: i32,
        height: i32,
        source_fps: f64,
        target_fps: f64,
        generated_level: i32,
    ) -> Result<(), String> {
        let mut engine = Interpolator::new_on_display(
            &self.display,
            &self.runtime_directory,
            &self.model_directory,
            width as usize,
            height as usize,
            source_fps,
            target_fps,
            self.backend,
        )?;
        if generated_level != 0
            && !engine
                .set_generated_level(u8::try_from(generated_level).map_err(|e| e.to_string())?)?
        {
            neural::log(&format!("Generated level {generated_level} unsupported by the native engine: all frames generated"));
        }
        neural::log(&format!(
            "Vulkan frame path: engine {width}x{height} {source_fps:.3} -> {target_fps:.3} fps, backend={}",
            engine.backend_description()
        ));
        engine.pause_hint(self.hint_paused);
        if self.fixed_size != (width, height) {
            self.remember_fixed();
            self.fixed_size = (width, height);
            self.fixed = FIXED_MEMORY
                .lock()
                .ok()
                .and_then(|m| m.iter().find(|e| e.0 == (width, height)).map(|e| e.1))
                .unwrap_or_default();
            self.plain_noted = false;
        }
        // The engine starts at the target rate (the program retargets a kept rung at output 0).
        self.output_fps = target_fps;
        self.engine = Some(engine);
        self.report_backend();
        Ok(())
    }
    fn end_engine(&mut self) {
        if let Some(e) = &mut self.engine {
            e.end();
        }
    }
    fn destroy_engine(&mut self) {
        self.remember_fixed();
        self.engine = None;
    }
    fn queue(&mut self, input: u64, pts_us: i64) -> Result<(), String> {
        let (ahb, crop, color) = self.input(input)?;
        let started = std::time::Instant::now();
        // SAFETY: Java keeps the image open until onNativeReleaseInput.
        unsafe {
            self.engine()?
                .queue_hardware_buffer(ahb, crop, color, pts_us)?
        };
        let k = self.reading_index();
        self.fixed[k][0].add(started.elapsed().as_micros() as f64);
        Ok(())
    }
    fn render(&mut self, index: i32, image: usize) -> Result<bool, String> {
        let started = std::time::Instant::now();
        let ready = self
            .engine
            .as_mut()
            .ok_or("no engine")?
            .render_for_display(&mut self.display, index, image)?;
        if ready {
            if !self.engine()?.last_output_generated() {
                let k = self.reading_index();
                self.fixed[k][1].add(started.elapsed().as_micros() as f64);
            }
            self.outputs += 1;
            if self.outputs.is_multiple_of(BACKEND_POLL_INTERVAL) {
                self.report_backend();
            }
        }
        Ok(ready)
    }
    fn retarget(&mut self, fps: f64, index: i32) -> Result<f64, String> {
        let origin = self
            .engine()?
            .retarget(fps, i64::from(index))?
            .unwrap_or(f64::NAN);
        if !origin.is_nan() {
            self.output_fps = fps;
            self.remember_fixed();
        }
        Ok(origin)
    }
    fn create_image(&mut self, width: i32, height: i32) -> Result<usize, String> {
        self.display.create_target(width as u32, height as u32)
    }
    fn destroy_image(&mut self, image: usize) {
        self.display.destroy_target(image);
    }
    fn convert(&mut self, input: u64, image: usize) -> Result<(), String> {
        let (ahb, crop, color) = self.input(input)?;
        // SAFETY: as in `queue`.
        unsafe { self.display.convert(ahb, crop, color, image) }
    }
    fn release_input(&mut self, input: u64) {
        self.inputs.remove(&input);
        self.out.push(Out::Release(input));
    }
    fn present(&mut self, image: usize, desired_ns: i64) -> Result<(), String> {
        let started = std::time::Instant::now();
        let (presented, acquire_us) = self.display.present_timed(image, desired_ns)?;
        if matches!(presented, crate::vulkan::Presented::Queued) {
            let queued_ns = monotonic_ns();
            self.queued_ns = Some(queued_ns);
            let elapsed_us = started.elapsed().as_micros() as u64;
            let work_us = limit::present_work_us(
                elapsed_us,
                acquire_us,
                desired_ns.saturating_sub(queued_ns),
            );
            let k = self.reading_index();
            self.fixed[k][2].add(work_us as f64);
            self.fixed[k][3].add((elapsed_us - work_us) as f64);
        }
        Ok(())
    }
    fn notify(&mut self, notice: Notice) {
        self.out.push(Out::Notice(notice));
    }
    fn log(&mut self, line: &str) {
        neural::log(line);
    }
    /// The engine's pair cost plus the measured fixed work per pair, so the ladder's
    /// fit check is the worker's predicted busy share; `None` while the engine has no model (NPU).
    fn pair_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        let (pair_us, interval_us) = self.engine.as_ref()?.predicted_pair_cost(fps)?;
        Some((pair_us + self.fixed_pair_us(fps), interval_us))
    }
    fn low_search_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        let (pair_us, interval_us) = self.engine.as_ref()?.low_search_pair_cost(fps)?;
        Some((pair_us + self.fixed_pair_us(fps), interval_us))
    }
    /// The performance test's engine cost (GPU backend, the path's search) scaled to
    /// the stream's pixels, plus the fixed work per pair; `None` without a stored result.
    fn prior_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        let cost = self
            .prior
            .filter(|_| self.backend != BackendPreference::Npu)?;
        let (source_fps, level) = self.engine.as_ref()?.rate_and_level()?;
        let scale = limit::pixel_scale(
            self.fixed_size.0.max(0) as u32,
            self.fixed_size.1.max(0) as u32,
        );
        let (work, _) = limit::fixed_for(&self.readings(), source_fps, fps);
        Some((
            limit::prior_pair_us(cost, scale, work, source_fps, fps, level),
            1_000_000.0 / source_fps,
        ))
    }
    fn prior_note(&mut self) -> String {
        let Some(cost) = self.prior else {
            return String::from("none");
        };
        let scale = limit::pixel_scale(
            self.fixed_size.0.max(0) as u32,
            self.fixed_size.1.max(0) as u32,
        );
        let source_fps = self
            .engine
            .as_ref()
            .and_then(|e| e.rate_and_level())
            .map_or(0.0, |r| r.0);
        let (_, reading) = limit::fixed_for(&self.readings(), source_fps, f64::INFINITY);
        format!(
            "engine {:.1} ms first + {:.1} ms further outputs at 1920x1080, x{scale:.2} for {}x{}, x{:.2} playback over test, fixed work {}",
            cost.first_us / 1000.0,
            cost.extra_us / 1000.0,
            self.fixed_size.0,
            self.fixed_size.1,
            limit::PRIOR_PLAYBACK_FACTOR,
            reading.name()
        )
    }
    /// The prediction here is the whole worker's busy share (engine plus fixed work).
    fn retry_skip_share(&mut self) -> f64 {
        smooth_timeline::rate::LADDER_COST_RETRY_SKIP_SHARE_WORKER
    }
    /// The engine governor's average wall time per source pair (NPU included).
    fn governor_cost(&mut self) -> Option<(f64, f64)> {
        self.engine.as_ref()?.governor_pair_cost()
    }
    fn enable_low_search(&mut self) -> Result<bool, String> {
        match self.engine.as_mut() {
            Some(engine) => engine.enable_low_search(),
            None => Ok(false),
        }
    }
    fn cost_limited(&mut self, limited: bool, reason: &str) {
        if let Some(engine) = self.engine.as_mut() {
            engine.cost_limited(limited, reason);
        }
    }
    fn hold_window(&mut self, label: &str) {
        if let Some(engine) = self.engine.as_ref() {
            engine.hold_window(label);
        }
    }
}

/// Debug rung hold: `adb shell setprop debug.smooth.hold_rung 30,20` holds the 30 fps
/// rung for 20 s once reached (`30,20,start`: every segment also starts there); empty or unset:
/// today's ladder. Read once per path (Android only).
fn hold_property() -> Option<Hold> {
    #[cfg(target_os = "android")]
    {
        extern "C" {
            fn __system_property_get(
                name: *const std::ffi::c_char,
                value: *mut std::ffi::c_char,
            ) -> std::ffi::c_int;
        }
        // PROP_VALUE_MAX is 92 bytes including the NUL.
        let mut value = [0 as std::ffi::c_char; 92];
        // SAFETY: NUL-terminated name, buffer of PROP_VALUE_MAX bytes.
        let n = unsafe {
            __system_property_get(c"debug.smooth.hold_rung".as_ptr(), value.as_mut_ptr())
        };
        if n <= 0 {
            return None;
        }
        // SAFETY: the property call NUL-terminates the value.
        let text = unsafe { std::ffi::CStr::from_ptr(value.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let hold = Hold::parse(&text);
        if hold.is_none() {
            neural::log(&format!("debug.smooth.hold_rung='{text}' not understood (want <fps>,<seconds>[,start]): no hold"));
        }
        hold
    }
    #[cfg(not(target_os = "android"))]
    {
        None
    }
}

/// HDR output switch: `adb shell setprop debug.smooth.hdr_output 1` before the video
/// starts; anything else or unset: SDR output. Read once per path (Android only).
fn hdr_output_property() -> bool {
    #[cfg(target_os = "android")]
    {
        extern "C" {
            fn __system_property_get(
                name: *const std::ffi::c_char,
                value: *mut std::ffi::c_char,
            ) -> std::ffi::c_int;
        }
        let mut value = [0 as std::ffi::c_char; 92];
        // SAFETY: NUL-terminated name, buffer of PROP_VALUE_MAX bytes.
        let n = unsafe {
            __system_property_get(c"debug.smooth.hdr_output".as_ptr(), value.as_mut_ptr())
        };
        // SAFETY: the property call NUL-terminates the value.
        n > 0 && unsafe { std::ffi::CStr::from_ptr(value.as_ptr()) }.to_bytes() == b"1"
    }
    #[cfg(not(target_os = "android"))]
    {
        false
    }
}

fn processing_size(
    source: (i32, i32),
    surface: (i32, i32),
    level: i32,
    ratio: f32,
    color: DecoderColor,
    backend: BackendPreference,
) -> (i32, i32) {
    if level == 3
        && backend == BackendPreference::Npu
        && ratio == 1.0
        && source == (3840, 2160)
        && surface == (1920, 1080)
        && color == DecoderColor::media3(8)
    {
        return surface;
    }
    source
}

#[test]
fn uhd_low_on_full_hd_surface() {
    let full = (3840, 2160);
    let hd = (1920, 1080);
    let sdr = DecoderColor::media3(8);
    let size = |surface, level, ratio, color| {
        processing_size(full, surface, level, ratio, color, BackendPreference::Npu)
    };
    assert_eq!(size(hd, 3, 1.0, sdr), hd);
    assert_eq!(
        processing_size(full, hd, 3, 1.0, sdr, BackendPreference::Gpu),
        full
    );
    for surface in [full, (0, 0), (2340, 1080), (2560, 1440)] {
        assert_eq!(size(surface, 3, 1.0, sdr), full);
    }
    for level in 0..3 {
        assert_eq!(size(hd, level, 1.0, sdr), full);
    }
    assert_eq!(size(hd, 3, 1.2, sdr), full);
    assert_eq!(size(hd, 3, 1.0, DecoderColor::media3(10)), full);
    assert_eq!(
        processing_size(hd, hd, 3, 1.0, sdr, BackendPreference::Npu),
        hd
    );
}

struct Path {
    surface_size: (i32, i32),
    pixel_ratio: f32,
    generated_level: i32,
    session: Session<VkBackend>,
    callback: GlobalRef,
    jni: Jni,
    stats: Stats,
}

/// Bionic `struct timespec`: `time_t` and `long` are both C `long` (32-bit on 32-bit ABIs).
#[repr(C)]
struct Timespec {
    tv_sec: std::ffi::c_long,
    tv_nsec: std::ffi::c_long,
}

extern "C" {
    fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
}

/// CLOCK_MONOTONIC in nanoseconds (Media3's release times use `System.nanoTime`, the same clock).
// c_long is 32 bits on armeabi-v7a and x86, so the casts are needed on some ABIs.
#[allow(clippy::unnecessary_cast)]
fn monotonic_ns() -> i64 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid out pointer; CLOCK_MONOTONIC is 1 on Linux/Android.
    unsafe { clock_gettime(1, &mut ts) };
    (ts.tv_sec as i64)
        .wrapping_mul(1_000_000_000)
        .wrapping_add(ts.tv_nsec as i64)
}

/// Window line of the Vulkan frame path (diagnostics only, always on while the
/// program interpolates, one line per 0.5 s of wall time): what the renderer asked for, what
/// was presented and where the worker waited. `renderOutputFrame(DROP_OUTPUT_FRAME)` is the
/// renderer's own drop (a frame late at release), which Media3 also counts in the drop counter
/// the ladder reads (inferred from the Media3 sources, not verified); `no_output` is a
/// render request without an available output (the program's queue was empty).
#[derive(Default)]
struct Stats {
    window_start: Option<std::time::Instant>,
    /// The segment's first PTS and its wall start, for `since_start`.
    segment: Option<(i64, std::time::Instant)>,
    drops_start: i64,
    timed: u32,
    immediate: u32,
    dropped: u32,
    other_time: u32,
    no_output: u32,
    presented: u32,
    lateness_us: Vec<i64>,
    intervals_us: Vec<i64>,
    last_present: Option<i64>,
    post_queue_us: Vec<i64>,
    counters: [u64; 7],
    /// Wall time inside this path's input and render calls: the worker's busy time.
    busy_us: u64,
}

const STATS_WINDOW: std::time::Duration = std::time::Duration::from_millis(500);
/// `since_start` is logged for this long after a segment start (long enough to show a slow start).
const STATS_START_US: u128 = 5_000_000;

fn wait_counters() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        crate::vulkan::ENGINE_FENCE_US.load(Relaxed),
        crate::vulkan::ENGINE_FENCES.load(Relaxed),
        crate::vulkan::ACQUIRE_WAIT_US.load(Relaxed),
        crate::vulkan::ACQUIRES.load(Relaxed),
        crate::vulkan::ACQUIRE_FAILURES.load(Relaxed),
        crate::vulkan::PRESENT_FENCE_US.load(Relaxed),
        0,
    ]
}

/// `min/median/max` in milliseconds of `values` (microseconds), `-` when empty.
fn spread_ms(values: &mut [i64]) -> String {
    if values.is_empty() {
        return "-".into();
    }
    values.sort_unstable();
    let ms = |v: i64| v as f64 / 1000.0;
    format!(
        "{:.1}/{:.1}/{:.1}",
        ms(values[0]),
        ms(values[values.len() / 2]),
        ms(values[values.len() - 1])
    )
}

impl Stats {
    // Releasing an output can synchronously synthesize its replacement.
    // Keep that work out of both the queue interval and the release margin.
    fn record_queue(&mut self, queued: i64, finished: i64) {
        self.presented += 1;
        self.post_queue_us.push((finished - queued) / 1000);
        if let Some(last) = self.last_present.replace(queued) {
            self.intervals_us.push((queued - last) / 1000);
        }
    }

    /// One `renderOutputFrame(render_time_ns)` call and whether an output was available; logs
    /// and starts a new window when the current one is over.
    fn render_call(
        &mut self,
        session: &mut Session<VkBackend>,
        render_time_ns: i64,
        drops: i64,
        available: bool,
        queued_ns: Option<i64>,
    ) {
        use smooth_timeline::Mode;
        let now = std::time::Instant::now();
        let program = session.program();
        if program.mode() != Mode::Interpolating {
            *self = Stats::default();
            return;
        }
        let first = program.segment_first_pts_us();
        if self.segment.is_none_or(|s| s.0 != first) {
            self.segment = Some((first, now));
        }
        if self.window_start.is_none() {
            self.window_start = Some(now);
            self.drops_start = drops;
            self.counters = wait_counters();
            crate::vulkan::ENGINE_FENCE_MAX_US.swap(0, std::sync::atomic::Ordering::Relaxed);
            crate::vulkan::ACQUIRE_WAIT_MAX_US.swap(0, std::sync::atomic::Ordering::Relaxed);
        }
        match render_time_ns {
            smooth_timeline::session::DROP_OUTPUT_FRAME => self.dropped += 1,
            -1 => self.immediate += 1,
            t if t < 0 => self.other_time += 1,
            t => {
                self.timed += 1;
                if let Some(queued) = queued_ns {
                    self.lateness_us.push((t - queued) / 1000);
                }
            }
        }
        if !available {
            self.no_output += 1;
        }
        if let Some(queued) = queued_ns {
            self.record_queue(queued, monotonic_ns());
        }
        let start = self.window_start.expect("set above");
        if now.duration_since(start) < STATS_WINDOW {
            return;
        }
        let c = wait_counters();
        let d: Vec<u64> = c
            .iter()
            .zip(self.counters.iter())
            .map(|(a, b)| a.wrapping_sub(*b))
            .collect();
        let engine_max =
            crate::vulkan::ENGINE_FENCE_MAX_US.swap(0, std::sync::atomic::Ordering::Relaxed);
        let acquire_max =
            crate::vulkan::ACQUIRE_WAIT_MAX_US.swap(0, std::sync::atomic::Ordering::Relaxed);
        let program = session.program();
        let (rung, fps) = (program.rung(), program.output_fps());
        let since = self
            .segment
            .map(|s| now.duration_since(s.1).as_micros())
            .filter(|&us| us < STATS_START_US);
        let rungs = program.rungs().to_vec();
        let backend = session.backend_mut();
        let cost = match backend.pair_cost(fps) {
            Some((pair_us, _)) => format!("{:.1}", pair_us / 1000.0),
            None => "-".into(),
        };
        // The worker's measured busy share, the fixed work per pair at this rate and
        // the predicted busy share with the fit verdict at every rung.
        let wall_us = now.duration_since(start).as_micros().max(1) as f64;
        let (fixed_us, reading) = backend.fixed_pair(fps);
        let fits: Vec<String> = rungs
            .iter()
            .map(|&r| match backend.pair_cost(r) {
                Some((pair_us, interval_us)) => {
                    let share = limit::busy_share(pair_us, interval_us);
                    format!(
                        "{r:.3} {share:.2} {}",
                        if share <= LADDER_COST_MARGIN {
                            "fits"
                        } else {
                            "over"
                        }
                    )
                }
                None => format!("{r:.3} -"),
            })
            .collect();
        let pacing_us = backend.fixed[backend.reading_index()][3]
            .us()
            .unwrap_or(0.0);
        let busy = format!(
            ", worker busy {:.2} of wall (engine fence {:.2}), fixed {:.1} ms per pair ({}), predicted busy at margin {LADDER_COST_MARGIN} [{}], acquire discount {:.2} ms per output",
            self.busy_us as f64 / wall_us,
            d[0] as f64 / wall_us,
            fixed_us / 1000.0,
            reading.name(),
            fits.join(", "),
            pacing_us / 1000.0
        );
        let line = format!(
            "Vulkan frame path window{}: {:.0} ms, output {fps:.3} fps rung {rung}, cost {cost} ms per pair, render calls timed={} immediate={} drop={} other={} no_output={}, presented={} (interval min/median/max {} ms), release lateness min/median/max {} ms (negative: late), renderer drop counter +{}, engine fence waits {} in {:.1} ms (max {:.1}), acquire {} in {:.1} ms (max {:.1}, failures {}), present fence {:.1} ms{busy}, post_queue min/median/max {} ms",
            since.map_or_else(String::new, |us| format!(" (since_start {:.1} s)", us as f64 / 1e6)),
            now.duration_since(start).as_secs_f64() * 1000.0,
            self.timed,
            self.immediate,
            self.dropped,
            self.other_time,
            self.no_output,
            self.presented,
            spread_ms(&mut self.intervals_us),
            spread_ms(&mut self.lateness_us),
            drops.wrapping_sub(self.drops_start),
            d[1],
            d[0] as f64 / 1000.0,
            engine_max as f64 / 1000.0,
            d[3],
            d[2] as f64 / 1000.0,
            acquire_max as f64 / 1000.0,
            d[4],
            d[5] as f64 / 1000.0,
            spread_ms(&mut self.post_queue_us),
        );
        neural::log(&line);
        let (segment, last_present) = (self.segment, self.last_present);
        *self = Stats {
            segment,
            last_present,
            ..Stats::default()
        };
        self.window_start = Some(now);
        self.drops_start = drops;
        self.counters = c;
    }
}

fn throw(env: &mut JNIEnv, error: String) {
    let _ = env.throw_new("java/lang/IllegalStateException", error);
}

unsafe fn path<'a>(handle: jlong) -> Result<&'a mut Path, String> {
    if handle == 0 {
        Err("Vulkan frame path is closed".into())
    } else {
        Ok(&mut *(handle as *mut Path))
    }
}

/// Runs `f` on the path, then delivers what it produced to Java in order.
unsafe fn with_path<T: Default>(
    env: &mut JNIEnv,
    handle: jlong,
    f: impl FnOnce(&mut Path, &mut JNIEnv) -> Result<T, String>,
) -> T {
    let p = match path(handle) {
        Ok(p) => p,
        Err(e) => {
            throw(env, e);
            return T::default();
        }
    };
    let result = f(p, env);
    let out = std::mem::take(&mut p.session.backend_mut().out);
    for item in out {
        if env.exception_check().unwrap_or(true) {
            break;
        }
        let cb = p.callback.as_obj();
        let _ = match item {
            Out::Release(id) => env.call_method(
                cb,
                "onNativeReleaseInput",
                "(J)V",
                &[JValue::Long(id as i64)],
            ),
            Out::Notice(Notice::OutputAvailable(pts)) => {
                env.call_method(cb, "onNativeOutputAvailable", "(J)V", &[JValue::Long(pts)])
            }
            Out::Notice(Notice::OutputSize(w, h)) => env.call_method(
                cb,
                "onNativeOutputSize",
                "(II)V",
                &[JValue::Int(w), JValue::Int(h)],
            ),
            Out::Notice(Notice::OutputFrameRate(fps)) => {
                env.call_method(cb, "onNativeOutputFrameRate", "(F)V", &[JValue::Float(fps)])
            }
            Out::Notice(Notice::Ended) => env.call_method(cb, "onNativeEnded", "()V", &[]),
            Out::Notice(Notice::Error { message, pts_us }) => {
                neural::log(&format!("Vulkan frame path error: {message}"));
                match env.new_string(message) {
                    Ok(s) => env.call_method(
                        cb,
                        "onNativeError",
                        "(Ljava/lang/String;J)V",
                        &[
                            JValue::Object(&s),
                            JValue::Long(pts_us.unwrap_or(TIME_UNSET)),
                        ],
                    ),
                    Err(e) => Err(e),
                }
            }
            Out::Notice(Notice::Status { text, bypassed }) => match env.new_string(text) {
                Ok(s) => env.call_method(
                    cb,
                    "onNativeStatus",
                    "(Ljava/lang/String;Z)V",
                    &[JValue::Object(&s), JValue::Bool(bypassed as u8)],
                ),
                Err(e) => Err(e),
            },
            Out::Notice(Notice::SourceRate(fps)) => {
                env.call_method(cb, "onNativeSourceRate", "(D)V", &[JValue::Double(fps)])
            }
            Out::Notice(Notice::OutputRate(fps)) => {
                env.call_method(cb, "onNativeOutputRate", "(D)V", &[JValue::Double(fps)])
            }
            Out::Notice(Notice::Backend(text)) => match env.new_string(text) {
                Ok(s) => env.call_method(
                    cb,
                    "onNativeBackend",
                    "(Ljava/lang/String;)V",
                    &[JValue::Object(&s)],
                ),
                Err(e) => Err(e),
            },
        };
    }
    match result {
        Ok(value) => value,
        Err(e) => {
            if !env.exception_check().unwrap_or(true) {
                throw(env, e);
            }
            T::default()
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_maxImages(
    _: JNIEnv,
    _: JClass,
) -> jint {
    MAX_IMAGES as jint
}

/// Creates the device and the session; throws when this device cannot run the path.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_create(
    mut env: JNIEnv,
    _: JClass,
    width: jint,
    height: jint,
    target_fps: jdouble,
    generated_level: jint,
    reduced_search: jboolean,
    ladder_rates: JDoubleArray,
    drops_counted: jboolean,
    backend: jint,
    runtime_directory: JString,
    model_directory: JString,
    hdr_transfer: jint,
    display_hdr_types: jint,
    hdr_static_info: JByteArray,
    start_cost: JDoubleArray,
    allow_motion_trials: jboolean,
    callback: JObject,
) -> jlong {
    let result = (|| -> Result<Path, String> {
        let backend = BackendPreference::from_id(backend)?;
        let runtime_directory: String = env
            .get_string(&runtime_directory)
            .map_err(|e| e.to_string())?
            .into();
        let model_directory: String = env
            .get_string(&model_directory)
            .map_err(|e| e.to_string())?
            .into();
        let n = env
            .get_array_length(&ladder_rates)
            .map_err(|e| e.to_string())?;
        let mut rates = vec![0.0; n as usize];
        env.get_double_array_region(&ladder_rates, 0, &mut rates)
            .map_err(|e| e.to_string())?;
        // `{first_us, extra_us}` of the performance test at 1920x1080, or empty.
        let mut prior_costs = [f64::NAN; 2];
        if !start_cost.is_null()
            && env
                .get_array_length(&start_cost)
                .map_err(|e| e.to_string())?
                == 2
        {
            env.get_double_array_region(&start_cost, 0, &mut prior_costs)
                .map_err(|e| e.to_string())?;
        }
        let prior = limit::Cost::new(prior_costs[0], prior_costs[1]);
        let callback = env.new_global_ref(callback).map_err(|e| e.to_string())?;
        let jni = Jni::load()?;
        let mut display = Display::with_motion_trials(
            width as usize,
            height as usize,
            SearchQuality::Standard,
            allow_motion_trials != 0,
        )?;
        // HDR output: first stream x display x switch; logged for HDR streams.
        let stream = smooth_timeline::hdr_tone::Transfer::from_media3(hdr_transfer);
        let screen =
            smooth_timeline::hdr_output::DisplayHdr::from_type_mask(display_hdr_types as u32);
        let requested = hdr_output_property();
        let mode = smooth_timeline::hdr_output::path_mode(requested, stream, screen);
        if let Some(transfer) = stream {
            let info = if hdr_static_info.is_null() {
                None
            } else {
                env.convert_byte_array(&hdr_static_info)
                    .ok()
                    .and_then(|b| smooth_timeline::hdr_output::parse_static_info(&b))
            };
            neural::log(&format!(
                "Vulkan frame path HDR output: stream {}, display HDR types mask 0x{display_hdr_types:x} ({screen:?}), debug.smooth.hdr_output {}, static info {}; decision {}",
                transfer.name(),
                if requested { "1" } else { "off" },
                info.map_or_else(|| "none".to_owned(), |i| format!("{i:?}")),
                match mode {
                    Ok(_) => "HDR output, interpolation bypassed (swapchain decided per surface)".to_owned(),
                    Err(reason) => format!("tone map to SDR as 0.293 ({reason})"),
                }
            ));
            if let Ok(t) = mode {
                display.set_hdr_output(Some((t, info)))?;
            }
        }
        let vk = VkBackend {
            engine: None,
            display,
            queued_ns: None,
            inputs: HashMap::new(),
            color: DecoderColor::media3(8),
            out: Vec::new(),
            backend,
            runtime_directory,
            model_directory,
            last_backend: None,
            outputs: 0,
            hint_paused: false,
            fixed: Default::default(),
            fixed_size: (0, 0),
            output_fps: target_fps,
            prior,
            plain_noted: false,
        };
        neural::log(&match prior {
            Some(c) => format!(
                "Vulkan frame path start prediction: performance test {:.1} ms first + {:.1} ms further outputs per pair at 1920x1080, x{:.2} playback over test ({})",
                c.first_us / 1000.0,
                c.extra_us / 1000.0,
                limit::PRIOR_PLAYBACK_FACTOR,
                if backend == BackendPreference::Npu { "not used: NPU backend" } else { "used while the engine has no measurement" }
            ),
            None => String::from("Vulkan frame path start prediction: none (no performance test result for this backend and search)"),
        });
        // HDR output runs the program's HDR bypass (FISP's, for HDR it does not tone-map).
        let config = Config {
            target_fps,
            hdr: mode.is_ok(),
            ladder_rates: rates,
            drops_counted: drops_counted != 0,
            generated_level,
            reduced_search: reduced_search != 0,
        };
        let mut session = Session::new(config, vk);
        session.set_hold(hold_property());
        Ok(Path {
            surface_size: (0, 0),
            pixel_ratio: 1.0,
            generated_level,
            session,
            callback,
            jni,
            stats: Stats::default(),
        })
    })();
    match result {
        Ok(p) => {
            neural::log(&format!(
                "Vulkan frame path created for {width}x{height}, target {target_fps:.3} fps"
            ));
            let handle = Box::into_raw(Box::new(p)) as jlong;
            // Deliver the program's first status.
            with_path(&mut env, handle, |_, _| Ok(()));
            handle
        }
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}

/// A new input stream; `luma_bits` (8 or 10) sets how its decoder buffers are converted,
/// `pixel_ratio` the shape the presenter fits (Media3's square-pixel stretch);
/// `hdr_transfer` the Media3 `C.COLOR_TRANSFER_*` of an HDR stream (6 PQ, 7 HLG;
/// 0 for SDR) and `full_range` its Y'CbCr range: tone-mapped to SDR in the decoder-input pass.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_registerStream(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    width: jint,
    height: jint,
    frame_rate: jfloat,
    luma_bits: jint,
    pixel_ratio: jfloat,
    hdr_transfer: jint,
    full_range: jboolean,
    drops: jlong,
) {
    with_path(&mut env, handle, |p, _| {
        // Java admits 8 and 10 only; a later stream's frames carry their own colour.
        let mut color = DecoderColor::media3(
            u8::try_from(luma_bits).map_err(|e| format!("luma bits {luma_bits}: {e}"))?,
        );
        if hdr_transfer != 0 {
            let transfer = smooth_timeline::hdr_tone::Transfer::from_media3(hdr_transfer)
                .ok_or_else(|| format!("HDR transfer {hdr_transfer} unsupported"))?;
            let output = p.session.backend_mut().display.hdr_output();
            if output.is_some_and(|t| t != transfer) {
                return Err(format!(
                    "HDR output path for {:?} cannot show a {} stream",
                    output,
                    transfer.name()
                ));
            }
            let hdr = crate::vulkan::HdrInput {
                transfer,
                full_range: full_range != 0,
                output: output.is_some(),
            };
            if hdr.output {
                neural::log(&format!(
                    "Vulkan frame path HDR input: transfer {}, primaries BT.2020, kept for HDR output (no tone map, RGBA16F signal), range {}, {luma_bits}-bit codes sampled raw as fp32",
                    transfer.name(),
                    if hdr.full_range { "full" } else { "limited" }
                ));
            } else {
                neural::log(&format!(
                "Vulkan frame path HDR input: transfer {}, primaries BT.2020, tone map {} to SDR BT.709 (gamma 2.2), range {}, {luma_bits}-bit codes sampled raw as fp32",
                transfer.name(),
                transfer.tone_map(),
                if hdr.full_range { "full" } else { "limited" }
            ));
            }
            color.hdr = Some(hdr);
        } else if p.session.backend_mut().display.hdr_output().is_some() {
            return Err("HDR output path cannot show an SDR stream".into());
        }
        p.session.backend_mut().color = color;
        p.pixel_ratio = pixel_ratio;
        p.session.backend_mut().display.set_pixel_ratio(pixel_ratio);
        if pixel_ratio != 1.0 {
            let (w, h) = smooth_timeline::geometry::square_pixel_size(
                width.max(0) as u32,
                height.max(0) as u32,
                pixel_ratio,
            );
            neural::log(&format!("Vulkan frame path: stream {width}x{height} pixel ratio {pixel_ratio}, shown as {w}x{h}"));
        }
        p.session.register_stream(width, height, frame_rate, drops);
        Ok(())
    })
}

/// The path's HDR output transfer: Media3 `C.COLOR_TRANSFER_ST2084` (6) or
/// `C.COLOR_TRANSFER_HLG` (7) when the first stream is shown as HDR, 0 otherwise.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_hdrOutputTransfer(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jint {
    use smooth_timeline::hdr_tone::Transfer;
    with_path(&mut env, handle, |p, _| {
        Ok(match p.session.backend_mut().display.hdr_output() {
            Some(Transfer::Pq) => 6,
            Some(Transfer::Hlg) => 7,
            None => 0,
        })
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_registerFrame(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jboolean {
    with_path(&mut env, handle, |p, _| {
        Ok(p.session.register_frame() as jboolean)
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_pendingFrames(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) -> jint {
    with_path(&mut env, handle, |p, _| Ok(p.session.pending_frames()))
}

/// A decoder frame: `buffer` is its `HardwareBuffer`, the crop its visible rectangle.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_input(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    id: jlong,
    pts_us: jlong,
    buffer: JObject,
    left: jint,
    top: jint,
    width: jint,
    height: jint,
    drops: jlong,
) {
    with_path(&mut env, handle, |p, env| {
        let ahb = (p.jni.from_hardware_buffer)(env.get_raw().cast(), buffer.as_raw().cast());
        if ahb.is_null() || left < 0 || top < 0 || width <= 0 || height <= 0 {
            return Err(format!(
                "input {id}: no hardware buffer or bad crop ({left},{top} {width}x{height})"
            ));
        }
        let crop = Crop {
            left: left as u32,
            top: top as u32,
            width: width as u32,
            height: height as u32,
        };
        let color = p.session.backend_mut().color;
        p.session
            .backend_mut()
            .inputs
            .insert(id as u64, (ahb, crop, color));
        let started = std::time::Instant::now();
        // Preserve the decoder crop and Media3's output-size notification.
        // The session uses the processing size for both its engine and image pool.
        let (w, h) = processing_size(
            (width, height),
            p.surface_size,
            p.generated_level,
            p.pixel_ratio,
            color,
            p.session.backend_mut().backend,
        );
        p.session.input(id as u64, pts_us, w, h, drops);
        p.stats.busy_us += started.elapsed().as_micros() as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_renderOutput(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    render_time_ns: jlong,
    drops: jlong,
) -> jboolean {
    with_path(&mut env, handle, |p, _| {
        p.session.backend_mut().queued_ns = None;
        let started = std::time::Instant::now();
        let available = p.session.render_output(render_time_ns, drops);
        let busy_us = started.elapsed().as_micros() as u64;
        let queued_ns = p.session.backend_mut().queued_ns.take();
        // Into the window this call may close, which also counts its fence waits.
        p.stats.busy_us += busy_us;
        p.stats
            .render_call(&mut p.session, render_time_ns, drops, available, queued_ns);
        Ok(available as jboolean)
    })
}

#[test]
fn queue_interval_excludes_work_after_present() {
    let mut stats = Stats::default();
    stats.record_queue(10_000_000, 41_000_000);
    stats.record_queue(43_333_000, 43_343_000);
    assert_eq!(stats.intervals_us, [33_333]);
    assert_eq!(stats.post_queue_us, [31_000, 10]);
    assert_eq!(stats.presented, 2);
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_endOfInput(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    drops: jlong,
) {
    with_path(&mut env, handle, |p, _| {
        p.session.end_of_input(drops);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_flush(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) {
    with_path(&mut env, handle, |p, _| {
        p.session.flush();
        Ok(())
    })
}

/// Presents to `surface` (null: stops using the current one) before returning.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_setSurface(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    surface: JObject,
    width: jint,
    height: jint,
    rotation: jint,
) -> jstring {
    let text = with_path(&mut env, handle, |p, env| {
        p.surface_size = (0, 0);
        // No surface: the hint session closes until a window is attached again.
        if surface.is_null() {
            p.session.backend_mut().pause_hint(true);
        }
        let display = &mut p.session.backend_mut().display;
        if surface.is_null() {
            display.detach_window();
            return Ok(String::new());
        }
        let window = (p.jni.from_surface)(env.get_raw().cast(), surface.as_raw().cast());
        if window.is_null() {
            // A released surface (screen off, activity stopping) is a normal state:
            // stop using the old window and draw nothing until the next attach.
            p.session.backend_mut().pause_hint(true);
            let display = &mut p.session.backend_mut().display;
            display.detach_window();
            let note = format!("no window for the surface ({width}x{height}): presenting stopped until the next surface");
            neural::log(&format!("Vulkan frame path: {note}"));
            return Ok(note);
        }
        let attached = display.attach_window(
            window,
            width.max(1) as u32,
            height.max(1) as u32,
            rotation.rem_euclid(360) as u32,
        );
        // The presenter holds its own reference.
        (p.jni.window_release)(window);
        if attached.is_ok() && rotation.rem_euclid(360) == 0 {
            p.surface_size = (width, height);
        }
        p.session.backend_mut().pause_hint(attached.is_err());
        attached
    });
    // Never call into JNI with a pending exception (the VM aborts); Java sees the exception.
    if env.exception_check().unwrap_or(true) {
        return std::ptr::null_mut();
    }
    env.new_string(text)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// Stops everything and frees the device; every held input is reported released.
#[no_mangle]
pub unsafe extern "system" fn Java_com_brouken_player_interpolation_VulkanFramePath_release(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    with_path(&mut env, handle, |p, _| {
        p.session.release();
        p.session.backend_mut().display.detach_window();
        p.session.backend_mut().display.forget_inputs();
        Ok(())
    });
    drop(Box::from_raw(handle as *mut Path));
}
