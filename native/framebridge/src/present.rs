//! Window presentation: an engine output image is drawn into an
//! `ANativeWindow` swapchain the way Media3's final GL draw
//! (`FinalShaderProgramWrapper`) draws it, so both paths show the same picture.
//!
//! * Geometry follows Media3 (`ScaleAndRotateTransformation`, then
//!   `Presentation.LAYOUT_SCALE_TO_FIT`). One compute pass maps each swapchain
//!   pixel through one affine map and samples bilinearly, like Media3's
//!   GL_LINEAR texture. Engine rows are in GL order, swapchain row 0 is the top.
//! * Swapchain: `R8G8B8A8_UNORM`, sRGB-nonlinear (the output is already
//!   display-encoded). Pre-rotation follows the surface's current transform
//!   when it is a plain rotation. The transform is read again after each
//!   creation because it can change while the swapchain is made.
//!   Diagnostic: [`PRETRANSFORM_ENV`] forces one.
//! * Synchronisation is blocking, as in the rest of the engine.
//! * Surface change: `OUT_OF_DATE` or `SUBOPTIMAL` recreates the swapchain;
//!   `SURFACE_LOST` drops the window until a new attach. [`Presenter::detach`]
//!   is synchronous, as Media3's `setOutputSurfaceInfo` contract needs.
//! * HDR output ([`Presenter::set_hdr_output`]): each swapchain creation
//!   chooses an HDR10 PQ or HLG swapchain when the surface offers one, else
//!   the SDR swapchain with a tone map in the pass, and logs the decision.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use std::{mem, ptr, slice};

/// Present waits (diagnostics only), process-wide: microseconds blocked in
/// `vkAcquireNextImageKHR` plus its fence, the slowest one, acquires, acquire failures (timeout
/// and others), and microseconds blocked on the present's own submit fence. Read as deltas by the
/// Vulkan frame path's window line.
pub static ACQUIRE_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub static ACQUIRE_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);
pub static ACQUIRES: AtomicU64 = AtomicU64::new(0);
pub static ACQUIRE_FAILURES: AtomicU64 = AtomicU64::new(0);
pub static PRESENT_FENCE_US: AtomicU64 = AtomicU64::new(0);

use ash::vk;
use smooth_timeline::hdr_output::{swapchain_mode, StaticInfo, SurfaceHdr, SwapchainMode};
use smooth_timeline::hdr_tone::Transfer;

use super::{color_range, vkerr, AhbApi, AhbRelease, Core, FENCE_TIMEOUT_NS, LOCAL};

const PRESENT_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present.spv"));
/// HDR output: copy into an HDR swapchain, and the tone-mapping fallback.
const PRESENT_HDR_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present_hdr.spv"));
const PRESENT_HDR_SDR_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/present_hdr_sdr.spv"));
const HDR_FORMAT: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;
/// [`Push`] plus `vec4 mode` (x: transfer selector of the tone map).
const HDR_PUSH_SIZE: u32 = 48;
/// Diagnostic, read at every swapchain creation: `0`, `90`, `180` or `270`
/// forces that pre-rotation (when the surface supports it) instead of the
/// surface's current transform.
const PRETRANSFORM_ENV: &str = "SMOOTH_PRESENT_PRETRANSFORM";
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// The image a present samples: an engine shared image (resting released to
/// the foreign queue family, layout GENERAL) of `width` x `height`.
#[derive(Clone, Copy)]
pub struct Source {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
}

/// What a present did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presented {
    /// Queued to the window (with the desired present time when display timing is on).
    Queued,
    /// No window attached, or its surface was lost: nothing was drawn.
    NoWindow,
    /// The window rejected the present as out of date (the frame may not be
    /// shown); the swapchain is recreated before the next present.
    OutOfDate,
}

/// Push constants: `vec2 kx, ky, offset; ivec2 size` (std430, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    kx: [f32; 2],
    ky: [f32; 2],
    offset: [f32; 2],
    size: [i32; 2],
}
const PUSH_SIZE: u32 = 32;
const _: () = assert!(mem::size_of::<Push>() == PUSH_SIZE as usize);

/// `x' = a x + b y + c, y' = d x + e y + f` as `[a, b, c, d, e, f]`.
type Affine = [f64; 6];

fn then(first: Affine, second: Affine) -> Affine {
    let [a, b, c, d, e, f] = first;
    let [p, q, r, s, t, u] = second;
    [
        p * a + q * d,
        p * b + q * e,
        p * c + q * f + r,
        s * a + t * d,
        s * b + t * e,
        s * c + t * f + u,
    ]
}

fn degrees(transform: vk::SurfaceTransformFlagsKHR) -> Option<u32> {
    match transform {
        vk::SurfaceTransformFlagsKHR::IDENTITY => Some(0),
        vk::SurfaceTransformFlagsKHR::ROTATE_90 => Some(90),
        vk::SurfaceTransformFlagsKHR::ROTATE_180 => Some(180),
        vk::SurfaceTransformFlagsKHR::ROTATE_270 => Some(270),
        _ => None,
    }
}

fn transform_of(degrees: u32) -> vk::SurfaceTransformFlagsKHR {
    match degrees {
        90 => vk::SurfaceTransformFlagsKHR::ROTATE_90,
        180 => vk::SurfaceTransformFlagsKHR::ROTATE_180,
        270 => vk::SurfaceTransformFlagsKHR::ROTATE_270,
        _ => vk::SurfaceTransformFlagsKHR::IDENTITY,
    }
}

/// Swapchain pixel centre -> source texture coordinate. `window` is the
/// logical (W, H) the output is fit into, `pre` the swapchain pre-rotation
/// (content rotated clockwise by it in the swapchain image), `rotation` the
/// Media3 output orientation (counter-clockwise), `source` the output size.
fn mapping(window: (u32, u32), pre: u32, rotation: u32, source: (u32, u32)) -> Affine {
    let (w, h) = (f64::from(window.0), f64::from(window.1));
    // Swapchain pixel -> logical window pixel (both y down).
    let to_window: Affine = match pre {
        90 => [0.0, 1.0, 0.0, -1.0, 0.0, h],
        180 => [-1.0, 0.0, w, 0.0, -1.0, h],
        270 => [0.0, -1.0, w, 1.0, 0.0, 0.0],
        _ => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    };
    // Window pixel -> GL normalised device coordinates (y up).
    let to_ndc: Affine = [2.0 / w, 0.0, -1.0, 0.0, -2.0 / h, 1.0];
    // Presentation.LAYOUT_SCALE_TO_FIT of the rotated frame, in f32 as Media3.
    let rotated = if rotation % 180 == 90 {
        (source.1, source.0)
    } else {
        source
    };
    let requested = window.0 as f32 / window.1 as f32;
    let input = rotated.0 as f32 / rotated.1 as f32;
    let (sx, sy) = if requested > input {
        (input / requested, 1.0f32)
    } else {
        (1.0f32, requested / input)
    };
    let unfit: Affine = [1.0 / f64::from(sx), 0.0, 0.0, 0.0, 1.0 / f64::from(sy), 0.0];
    // Inverse of the counter-clockwise output rotation.
    let unrotate: Affine = match rotation {
        90 => [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        180 => [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        270 => [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        _ => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    };
    let to_texture: Affine = [0.5, 0.0, 0.5, 0.0, 0.5, 0.5];
    [to_window, to_ndc, unfit, unrotate, to_texture]
        .into_iter()
        .reduce(then)
        .unwrap_or(to_texture)
}

/// The window presentation stage of one engine (see the module docs).
pub struct Presenter {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    acquire_fence: vk::Fence,
    rendered: vk::Semaphore,
    /// Own `ANativeWindow` reference while attached, and its release.
    window: *mut c_void,
    release: Option<AhbRelease>,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<(vk::Image, vk::ImageView)>,
    extent: vk::Extent2D,
    pre: u32,
    /// The surface's current transform read for the current swapchain (for the log).
    transform_at_create: vk::SurfaceTransformFlagsKHR,
    /// Logical window size and output orientation of the attach.
    size: (u32, u32),
    rotation: u32,
    /// Pixel aspect of the stream: the fit uses its square-pixel shape, as Media3.
    pixel_ratio: f32,
    /// Recreate the swapchain before the next present (suboptimal or out of date).
    stale: bool,
    /// The surface reported `SURFACE_LOST`: nothing is presented until a new attach.
    surface_lost: bool,
    present_id: u32,
    timing_logged: bool,
    trace_display: bool,
    /// HDR output: the stream's transfer and static info; None: SDR.
    hdr: Option<(Transfer, Option<StaticInfo>)>,
    /// The current swapchain's HDR decision (None without HDR output).
    mode: Option<SwapchainMode>,
    hdr_layout: vk::PipelineLayout,
    /// `present_hdr`, `present_hdr_sdr`, created on the first HDR swapchain decision.
    hdr_pipelines: [vk::Pipeline; 2],
    hdr_logged: Option<String>,
}

impl Presenter {
    pub fn new() -> Self {
        Presenter {
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            acquire_fence: vk::Fence::null(),
            rendered: vk::Semaphore::null(),
            window: ptr::null_mut(),
            release: None,
            surface: vk::SurfaceKHR::null(),
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            extent: vk::Extent2D::default(),
            pre: 0,
            transform_at_create: vk::SurfaceTransformFlagsKHR::IDENTITY,
            size: (0, 0),
            rotation: 0,
            pixel_ratio: 1.0,
            stale: false,
            surface_lost: false,
            present_id: 0,
            timing_logged: false,
            trace_display: super::tuning_option(
                "SMOOTH_DISPLAY_TRACE",
                c"debug.smooth.display_trace",
            ) == Some(b'1'),
            hdr: None,
            mode: None,
            hdr_layout: vk::PipelineLayout::null(),
            hdr_pipelines: [vk::Pipeline::null(); 2],
            hdr_logged: None,
        }
    }

    /// Sources from now on hold the stream's HDR signal (`Some`, RGBA16F) or SDR RGBA8 (`None`);
    /// the next present recreates the swapchain for it.
    pub fn set_hdr_output(&mut self, hdr: Option<(Transfer, Option<StaticInfo>)>) {
        if self.hdr != hdr {
            self.hdr = hdr;
            self.stale = true;
        }
    }

    pub fn hdr_decision(&self) -> Option<&str> {
        self.hdr_logged.as_deref()
    }

    /// The HDR pipelines, on the same descriptor set layout as the SDR pass.
    unsafe fn ensure_hdr_objects(&mut self, core: &Core) -> Result<(), String> {
        if self.hdr_layout != vk::PipelineLayout::null() {
            return Ok(());
        }
        let d = core.device()?;
        let layouts = [self.set_layout];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(HDR_PUSH_SIZE)];
        self.hdr_layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )
            .map_err(|e| vkerr("present HDR: vkCreatePipelineLayout", e))?;
        for (i, spirv) in [PRESENT_HDR_SPIRV, PRESENT_HDR_SDR_SPIRV]
            .into_iter()
            .enumerate()
        {
            // The copy pass writes rgb10_a2: only with shaderStorageImageExtendedFormats (else never chosen).
            if i == 0 && !core.extended_formats {
                continue;
            }
            let words = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
                .map_err(|e| format!("present HDR SPIR-V invalid: {e}"))?;
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| vkerr("present HDR: vkCreateShaderModule", e))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.hdr_layout);
            let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            d.destroy_shader_module(module, None);
            self.hdr_pipelines[i] =
                result.map_err(|(_, e)| vkerr("present HDR: vkCreateComputePipelines", e))?[0];
        }
        Ok(())
    }

    pub fn attached(&self) -> bool {
        !self.window.is_null()
    }

    /// Pixel aspect (pixel width / height) of the frames presented from now on.
    pub fn set_pixel_ratio(&mut self, ratio: f32) {
        self.pixel_ratio = ratio;
    }

    /// Pipeline, descriptor set, fence and semaphore, created on first attach.
    unsafe fn ensure_objects(&mut self, core: &Core) -> Result<(), String> {
        if self.pipeline != vk::Pipeline::null() {
            return Ok(());
        }
        let d = core.device()?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        self.set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|e| vkerr("present: vkCreateDescriptorSetLayout", e))?;
        let layouts = [self.set_layout];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(PUSH_SIZE)];
        self.pipeline_layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )
            .map_err(|e| vkerr("present: vkCreatePipelineLayout", e))?;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(PRESENT_SPIRV))
            .map_err(|e| format!("present SPIR-V invalid: {e}"))?;
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| vkerr("present: vkCreateShaderModule", e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipeline_layout);
        let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        d.destroy_shader_module(module, None);
        self.pipeline = match result {
            Ok(p) => p[0],
            Err((p, e)) => {
                for p in p {
                    d.destroy_pipeline(p, None);
                }
                return Err(vkerr("present: vkCreateComputePipelines", e));
            }
        };
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1),
        ];
        self.pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .map_err(|e| vkerr("present: vkCreateDescriptorPool", e))?;
        self.set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )
            .map_err(|e| vkerr("present: vkAllocateDescriptorSets", e))?[0];
        self.acquire_fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| vkerr("present: vkCreateFence", e))?;
        self.rendered = d
            .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            .map_err(|e| vkerr("present: vkCreateSemaphore", e))?;
        Ok(())
    }

    /// Starts presenting to `window` (an `ANativeWindow`, referenced until
    /// [`detach`](Self::detach)) as a `width` x `height` output surface with
    /// Media3 orientation `rotation` (0, 90, 180 or 270). The same window
    /// again only reconfigures the swapchain (size or rotation change); another
    /// window detaches the current one first. Returns what the surface
    /// supports and what was chosen.
    pub unsafe fn attach(
        &mut self,
        core: &Core,
        ahb: &AhbApi,
        window: *mut c_void,
        width: u32,
        height: u32,
        rotation: u32,
    ) -> Result<String, String> {
        core.require_alive()?;
        if window.is_null() || width == 0 || height == 0 || !matches!(rotation, 0 | 90 | 180 | 270)
        {
            return Err(format!(
                "attach_window: invalid window {window:?} {width}x{height} rotation {rotation}"
            ));
        }
        let (Some((surface_ext, android_ext)), Some(_)) = (&core.surface_ext, &core.swapchain_ext)
        else {
            return Err("attach_window: VK_KHR_surface / VK_KHR_android_surface / VK_KHR_swapchain not available".into());
        };
        let (Some(acquire), Some(release)) = (ahb.window_acquire, ahb.window_release) else {
            return Err("attach_window: libandroid lacks ANativeWindow_acquire/release".into());
        };
        self.ensure_objects(core)?;
        if window != self.window || self.surface_lost {
            self.detach(core);
            let info = vk::AndroidSurfaceCreateInfoKHR::default().window(window.cast());
            self.surface = android_ext
                .create_android_surface(&info, None)
                .map_err(|e| vkerr("attach_window: vkCreateAndroidSurfaceKHR", e))?;
            acquire(window);
            self.window = window;
            self.release = Some(release);
            let supported = surface_ext
                .get_physical_device_surface_support(core.physical, core.family, self.surface)
                .map_err(|e| vkerr("attach_window: vkGetPhysicalDeviceSurfaceSupportKHR", e));
            if supported != Ok(true) {
                self.detach(core);
                return Err(format!(
                    "attach_window: queue family {} cannot present to this surface ({supported:?})",
                    core.family
                ));
            }
        }
        self.size = (width, height);
        self.rotation = rotation;
        if let Err(e) = self.create_swapchain(core) {
            self.detach(core);
            return Err(e);
        }
        if core.display_timing.is_none() && !self.timing_logged {
            self.timing_logged = true;
            crate::neural::log("present: VK_GOOGLE_display_timing unavailable, frames are presented as soon as possible");
        }
        Ok(self.describe(core))
    }

    /// (Re)creates the swapchain for the attached surface and the stored size, pre-rotated by the
    /// surface's current transform. The transform is read again after the creation: during a
    /// rotation it can change while the swapchain is made, so a swapchain made from the old
    /// transform is made once more, and every (re)create follows the current surface.
    unsafe fn create_swapchain(&mut self, core: &Core) -> Result<(), String> {
        let before = (self.swapchain != vk::SwapchainKHR::null()).then_some(self.pre);
        let forced = self.create_swapchain_once(core)?;
        let used = self.transform_at_create;
        if !forced {
            if let Some((surface_ext, _)) = &core.surface_ext {
                let now = surface_ext
                    .get_physical_device_surface_capabilities(core.physical, self.surface)
                    .map_err(|e| {
                        vkerr(
                            "present: vkGetPhysicalDeviceSurfaceCapabilitiesKHR (after create)",
                            e,
                        )
                    })?
                    .current_transform;
                if now != used {
                    crate::neural::log(&format!(
                        "present: surface transform changed during the swapchain creation ({used:?} -> {now:?}), created again"
                    ));
                    self.create_swapchain_once(core)?;
                }
            }
        }
        if before.is_some_and(|pre| pre != self.pre) {
            crate::neural::log(&format!(
                "present: swapchain {}x{} pre_transform={} (was {}), surface transform at create {:?}",
                self.extent.width,
                self.extent.height,
                self.pre,
                before.unwrap_or(0),
                self.transform_at_create
            ));
        }
        Ok(())
    }

    /// One swapchain creation; returns whether [`PRETRANSFORM_ENV`] forced the pre-rotation.
    unsafe fn create_swapchain_once(&mut self, core: &Core) -> Result<bool, String> {
        let (Some((surface_ext, _)), Some(ext)) = (&core.surface_ext, &core.swapchain_ext) else {
            return Err("present: swapchain extension missing".into());
        };
        let d = core.device()?;
        let caps = surface_ext
            .get_physical_device_surface_capabilities(core.physical, self.surface)
            .map_err(|e| vkerr("present: vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))?;
        let formats = surface_ext
            .get_physical_device_surface_formats(core.physical, self.surface)
            .map_err(|e| vkerr("present: vkGetPhysicalDeviceSurfaceFormatsKHR", e))?;
        // HDR output: the swapchain's format and colour space by the decision.
        self.mode = None;
        let (format, color_space) = match self.hdr {
            None => (FORMAT, vk::ColorSpaceKHR::SRGB_NONLINEAR),
            Some((transfer, info)) => {
                let listed = |cs: vk::ColorSpaceKHR| {
                    formats
                        .iter()
                        .any(|f| f.format == HDR_FORMAT && f.color_space == cs)
                };
                let features = core
                    .instance
                    .get_physical_device_format_properties(core.physical, HDR_FORMAT)
                    .optimal_tiling_features;
                let surface = SurfaceHdr {
                    pq: listed(vk::ColorSpaceKHR::HDR10_ST2084_EXT),
                    hlg: listed(vk::ColorSpaceKHR::HDR10_HLG_EXT),
                    storage: caps
                        .supported_usage_flags
                        .contains(vk::ImageUsageFlags::STORAGE)
                        && features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
                    extended_formats: core.extended_formats,
                    metadata: core.hdr_metadata.is_some(),
                };
                let mode = swapchain_mode(transfer, surface, info.is_some());
                let offered: Vec<_> = formats
                    .iter()
                    .map(|f| format!("{:?}/{:?}", f.format, f.color_space))
                    .collect();
                let line = format!(
                    "Vulkan frame path HDR output swapchain: surface formats x colour spaces [{}] (VK_EXT_swapchain_colorspace {}), A2B10G10R10 storage {}, shaderStorageImageExtendedFormats {}, VK_EXT_hdr_metadata {}; stream {} static info {}; decision {}",
                    offered.join(", "),
                    core.colorspace_ext,
                    surface.storage,
                    surface.extended_formats,
                    surface.metadata,
                    transfer.name(),
                    info.map_or_else(|| "none".to_owned(), |i| format!("{i:?}")),
                    match mode {
                        SwapchainMode::Hdr { metadata, .. } => format!(
                            "HDR swapchain A2B10G10R10_UNORM_PACK32 / {}, metadata {}",
                            if transfer == Transfer::Pq { "HDR10_ST2084_EXT" } else { "HDR10_HLG_EXT" },
                            if metadata { "set" } else { "not set" }
                        ),
                        SwapchainMode::ToneMapped(reason) => format!("SDR swapchain, tone-mapped in the present pass ({reason})"),
                    }
                );
                if self.hdr_logged.as_deref() != Some(line.as_str()) {
                    crate::neural::log(&line);
                    self.hdr_logged = Some(line);
                }
                self.ensure_hdr_objects(core)?;
                self.mode = Some(mode);
                match mode {
                    SwapchainMode::Hdr {
                        transfer: Transfer::Pq,
                        ..
                    } => (HDR_FORMAT, vk::ColorSpaceKHR::HDR10_ST2084_EXT),
                    SwapchainMode::Hdr {
                        transfer: Transfer::Hlg,
                        ..
                    } => (HDR_FORMAT, vk::ColorSpaceKHR::HDR10_HLG_EXT),
                    SwapchainMode::ToneMapped(_) => (FORMAT, vk::ColorSpaceKHR::SRGB_NONLINEAR),
                }
            }
        };
        if !formats
            .iter()
            .any(|f| f.format == format && f.color_space == color_space)
        {
            let offered: Vec<_> = formats.iter().map(|f| (f.format, f.color_space)).collect();
            return Err(format!(
                "present: surface lacks {format:?} / {color_space:?} (offers {offered:?})"
            ));
        }
        if !caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::STORAGE)
        {
            return Err(format!(
                "present: swapchain images cannot be storage images (usage {:?})",
                caps.supported_usage_flags
            ));
        }
        let forced = std::env::var(PRETRANSFORM_ENV)
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(transform_of);
        let wanted = forced.unwrap_or(caps.current_transform);
        let transform = if degrees(wanted).is_some() && caps.supported_transforms.contains(wanted) {
            wanted
        } else {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        };
        if !caps.supported_transforms.contains(transform) {
            return Err(format!(
                "present: no plain-rotation transform supported ({:?})",
                caps.supported_transforms
            ));
        }
        let pre = degrees(transform).unwrap_or(0);
        let extent = if pre % 180 == 90 {
            vk::Extent2D {
                width: self.size.1,
                height: self.size.0,
            }
        } else {
            vk::Extent2D {
                width: self.size.0,
                height: self.size.1,
            }
        };
        let (lo, hi) = (caps.min_image_extent, caps.max_image_extent);
        if extent.width < lo.width
            || extent.height < lo.height
            || extent.width > hi.width
            || extent.height > hi.height
        {
            return Err(format!(
                "present: extent {extent:?} outside the surface range {lo:?}..{hi:?}"
            ));
        }
        let mut count = caps.min_image_count.max(3);
        if caps.max_image_count > 0 {
            count = count.min(caps.max_image_count);
        }
        let alpha = [
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::OPAQUE,
        ]
        .into_iter()
        .find(|a| caps.supported_composite_alpha.contains(*a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::from_raw(
            caps.supported_composite_alpha.as_raw()
                & caps.supported_composite_alpha.as_raw().wrapping_neg(),
        ));
        let old = self.swapchain;
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(format)
            .image_color_space(color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::STORAGE)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(alpha)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true)
            .old_swapchain(old);
        let created = ext.create_swapchain(&info, None);
        // The old swapchain is retired either way; its images may still be presenting.
        self.destroy_swapchain(core);
        self.swapchain = created.map_err(|e| {
            vkerr(
                &format!("present: vkCreateSwapchainKHR {extent:?} {transform:?}"),
                e,
            )
        })?;
        self.extent = extent;
        self.pre = pre;
        self.transform_at_create = caps.current_transform;
        self.stale = false;
        if let (
            Some(SwapchainMode::Hdr { metadata: true, .. }),
            Some((_, Some(info))),
            Some(meta),
        ) = (self.mode, self.hdr, &core.hdr_metadata)
        {
            let xy = |v: [f32; 2]| vk::XYColorEXT { x: v[0], y: v[1] };
            let metadata = vk::HdrMetadataEXT::default()
                .display_primary_red(xy(info.primaries[0]))
                .display_primary_green(xy(info.primaries[1]))
                .display_primary_blue(xy(info.primaries[2]))
                .white_point(xy(info.white))
                .max_luminance(info.max_luminance)
                .min_luminance(info.min_luminance)
                .max_content_light_level(info.max_cll)
                .max_frame_average_light_level(info.max_fall);
            meta.set_hdr_metadata(&[self.swapchain], &[metadata]);
        }
        let images = ext
            .get_swapchain_images(self.swapchain)
            .map_err(|e| vkerr("present: vkGetSwapchainImagesKHR", e))?;
        for image in images {
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(color_range()),
                    None,
                )
                .map_err(|e| vkerr("present: vkCreateImageView (swapchain)", e))?;
            self.images.push((image, view));
        }
        Ok(forced.is_some())
    }

    /// Waits for the queue (presents included) and destroys the swapchain.
    unsafe fn destroy_swapchain(&mut self, core: &Core) {
        let (Some(d), Some(ext)) = (&core.device, &core.swapchain_ext) else {
            return;
        };
        if !core.lost.get() {
            let _ = d.queue_wait_idle(core.queue);
        }
        for (_, view) in self.images.drain(..) {
            d.destroy_image_view(view, None);
        }
        if self.swapchain != vk::SwapchainKHR::null() {
            ext.destroy_swapchain(self.swapchain, None);
            self.swapchain = vk::SwapchainKHR::null();
        }
    }

    unsafe fn describe(&self, core: &Core) -> String {
        let Some((surface_ext, _)) = &core.surface_ext else {
            return String::new();
        };
        let caps = surface_ext
            .get_physical_device_surface_capabilities(core.physical, self.surface)
            .unwrap_or_default();
        let formats: Vec<_> = surface_ext
            .get_physical_device_surface_formats(core.physical, self.surface)
            .unwrap_or_default()
            .iter()
            .map(|f| format!("{:?}/{:?}", f.format, f.color_space))
            .collect();
        let modes = surface_ext
            .get_physical_device_surface_present_modes(core.physical, self.surface)
            .unwrap_or_default();
        let refresh = match &core.display_timing {
            Some(t) => match t.get_refresh_cycle_duration(self.swapchain) {
                Ok(r) => format!("{} ns", r.refresh_duration),
                Err(e) => format!("error {e:?}"),
            },
            None => "n/a".into(),
        };
        format!(
            "swapchain {}x{} images={} pre_transform={} (surface transform at create {:?}) rotation={} window={}x{} display_timing={} refresh={refresh} | surface current_extent={}x{} min={}x{} max={}x{} image_count={}..{} current_transform={:?} supported_transforms={:?} composite_alpha={:?} usage={:?} present_modes={modes:?} formats=[{}]",
            self.extent.width,
            self.extent.height,
            self.images.len(),
            self.pre,
            self.transform_at_create,
            self.rotation,
            self.size.0,
            self.size.1,
            core.display_timing.is_some(),
            caps.current_extent.width,
            caps.current_extent.height,
            caps.min_image_extent.width,
            caps.min_image_extent.height,
            caps.max_image_extent.width,
            caps.max_image_extent.height,
            caps.min_image_count,
            caps.max_image_count,
            caps.current_transform,
            caps.supported_transforms,
            caps.supported_composite_alpha,
            caps.supported_usage_flags,
            formats.join(", ")
        )
    }

    /// Drops the surface after `SURFACE_LOST`; the window reference stays
    /// until [`detach`](Self::detach) or the next attach.
    unsafe fn lose_surface(&mut self, core: &Core) {
        self.surface_lost = true;
        self.destroy_swapchain(core);
        if let Some((surface_ext, _)) = &core.surface_ext {
            surface_ext.destroy_surface(self.surface, None);
        }
        self.surface = vk::SurfaceKHR::null();
    }

    /// Stops using the window: waits for the queue, destroys the swapchain
    /// and the surface and releases the window reference. Synchronous.
    pub unsafe fn detach(&mut self, core: &Core) {
        self.destroy_swapchain(core);
        if self.surface != vk::SurfaceKHR::null() {
            if let Some((surface_ext, _)) = &core.surface_ext {
                surface_ext.destroy_surface(self.surface, None);
            }
            self.surface = vk::SurfaceKHR::null();
        }
        if !self.window.is_null() {
            if let Some(release) = self.release {
                release(self.window);
            }
            self.window = ptr::null_mut();
        }
        self.surface_lost = false;
        self.stale = false;
    }

    /// Draws `source` into the next swapchain image and queues it, with
    /// `desired_present_ns` (CLOCK_MONOTONIC; 0: as soon as possible) when
    /// display timing is available. The second value is this call's image
    /// acquisition time in us, excluding swapchain recovery from any discount.
    pub unsafe fn present(
        &mut self,
        core: &Core,
        source: Source,
        desired_present_ns: i64,
    ) -> Result<(Presented, u64), String> {
        if self.window.is_null() || self.surface_lost {
            return Ok((Presented::NoWindow, 0));
        }
        core.require_alive()?;
        let Some(ext) = &core.swapchain_ext else {
            return Err("present: swapchain extension missing".into());
        };
        let d = core.device()?;
        if self.stale || self.swapchain == vk::SwapchainKHR::null() {
            self.create_swapchain(core)?;
        }
        if self.trace_display && self.present_id != 0 && self.present_id.is_multiple_of(8) {
            if let Some(timing) = &core.display_timing {
                // One bounded query on the swapchain owner. Never wait for missing records.
                let mut records = [vk::PastPresentationTimingGOOGLE::default(); 16];
                let mut count = records.len() as u32;
                let result = (timing.fp().get_past_presentation_timing_google)(
                    timing.device(),
                    self.swapchain,
                    &mut count,
                    records.as_mut_ptr(),
                );
                if matches!(result, vk::Result::SUCCESS | vk::Result::INCOMPLETE) {
                    use std::fmt::Write;
                    let mut line = format!("Display timing next={} result={result:?} id/desired_ns/actual_ns/margin_ns", self.present_id);
                    for r in records.iter().take(count as usize) {
                        let _ = write!(
                            line,
                            " {}/{}/{}/{}",
                            r.present_id,
                            r.desired_present_time,
                            r.actual_present_time,
                            r.present_margin
                        );
                    }
                    crate::neural::log(&line);
                } else {
                    self.trace_display = false;
                    crate::neural::log(&format!(
                        "Display timing disabled next={} result={result:?}",
                        self.present_id
                    ));
                }
            }
        }
        let mut retried = false;
        let acquire_start = Instant::now();
        let index = loop {
            match ext.acquire_next_image(
                self.swapchain,
                FENCE_TIMEOUT_NS,
                vk::Semaphore::null(),
                self.acquire_fence,
            ) {
                Ok((index, suboptimal)) => {
                    self.stale |= suboptimal;
                    break index;
                }
                Err(e) if e != vk::Result::ERROR_OUT_OF_DATE_KHR || retried => {
                    ACQUIRE_FAILURES.fetch_add(1, Relaxed);
                    if e == vk::Result::ERROR_SURFACE_LOST_KHR {
                        self.lose_surface(core);
                        return Ok((Presented::NoWindow, 0));
                    }
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        core.lost.set(true);
                    }
                    return Err(vkerr("present: vkAcquireNextImageKHR", e));
                }
                Err(_) => {
                    // ERROR_OUT_OF_DATE_KHR, first time.
                    retried = true;
                    self.create_swapchain(core)?;
                }
            }
        };
        if let Err(e) = d.wait_for_fences(&[self.acquire_fence], true, FENCE_TIMEOUT_NS) {
            ACQUIRE_FAILURES.fetch_add(1, Relaxed);
            core.lost.set(true);
            return Err(vkerr("present: acquire fence wait", e));
        }
        let waited = acquire_start.elapsed().as_micros() as u64;
        ACQUIRE_WAIT_US.fetch_add(waited, Relaxed);
        ACQUIRE_WAIT_MAX_US.fetch_max(waited, Relaxed);
        ACQUIRES.fetch_add(1, Relaxed);
        d.reset_fences(&[self.acquire_fence]).map_err(|e| {
            core.lost.set(true);
            vkerr("present: vkResetFences (acquire)", e)
        })?;
        // From here an image is acquired: any failure below retires the swapchain.
        let (image, view) = self.images[index as usize];
        let recorded = self
            .record(core, source, image, view)
            .and_then(|()| self.submit(core));
        if let Err(e) = recorded {
            self.stale = true;
            return Err(e);
        }
        let ids = [self.present_id];
        self.present_id = self.present_id.wrapping_add(1);
        let times = [vk::PresentTimeGOOGLE {
            present_id: ids[0],
            desired_present_time: desired_present_ns.max(0) as u64,
        }];
        let mut timing = vk::PresentTimesInfoGOOGLE::default().times(&times);
        let waits = [self.rendered];
        let swapchains = [self.swapchain];
        let indices = [index];
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if core.display_timing.is_some() {
            info = info.push_next(&mut timing);
        }
        match ext.queue_present(core.queue, &info) {
            Ok(suboptimal) => {
                self.stale |= suboptimal;
                Ok((Presented::Queued, if retried { 0 } else { waited }))
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.stale = true;
                Ok((Presented::OutOfDate, 0))
            }
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                self.lose_surface(core);
                Ok((Presented::NoWindow, 0))
            }
            Err(e) => {
                if e == vk::Result::ERROR_DEVICE_LOST {
                    core.lost.set(true);
                }
                self.stale = true;
                Err(vkerr("present: vkQueuePresentKHR", e))
            }
        }
    }

    unsafe fn record(
        &self,
        core: &Core,
        source: Source,
        image: vk::Image,
        view: vk::ImageView,
    ) -> Result<(), String> {
        let d = core.device()?;
        core.begin("present")?;
        core.ownership(&[source.image], true);
        let to_general = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
            .image(image)
            .subresource_range(color_range());
        d.cmd_pipeline_barrier(
            core.command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_general],
        );
        let src = [vk::DescriptorImageInfo::default()
            .sampler(core.linear)
            .image_view(source.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let dst = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&src),
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&dst),
        ];
        d.update_descriptor_sets(&writes, &[]);
        // Only the shape: the pass samples normalised texture coordinates of the stored frame.
        let shape = smooth_timeline::geometry::square_pixel_size(
            source.width,
            source.height,
            self.pixel_ratio,
        );
        let m = mapping(self.size, self.pre, self.rotation, shape);
        let push = Push {
            kx: [m[0] as f32, m[1] as f32],
            ky: [m[3] as f32, m[4] as f32],
            offset: [m[2] as f32, m[5] as f32],
            size: [self.extent.width as i32, self.extent.height as i32],
        };
        // SAFETY: repr(C) plain data without padding (checked size 32).
        let mut bytes =
            slice::from_raw_parts((&push as *const Push).cast::<u8>(), mem::size_of::<Push>())
                .to_vec();
        // HDR output: the HDR pipeline and `mode` after the SDR push constants.
        let (pipeline, layout) = match (self.mode, self.hdr) {
            (Some(mode), Some((transfer, _))) => {
                for v in [transfer.shader_index(), 0.0, 0.0, 0.0] {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                let i = if matches!(mode, SwapchainMode::Hdr { .. }) {
                    0
                } else {
                    1
                };
                (self.hdr_pipelines[i], self.hdr_layout)
            }
            _ => (self.pipeline, self.pipeline_layout),
        };
        d.cmd_bind_pipeline(core.command, vk::PipelineBindPoint::COMPUTE, pipeline);
        d.cmd_bind_descriptor_sets(
            core.command,
            vk::PipelineBindPoint::COMPUTE,
            layout,
            0,
            &[self.set],
            &[],
        );
        d.cmd_push_constants(
            core.command,
            layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &bytes,
        );
        d.cmd_dispatch(
            core.command,
            (self.extent.width as usize).div_ceil(LOCAL) as u32,
            (self.extent.height as usize).div_ceil(LOCAL) as u32,
            1,
        );
        let to_present = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .image(image)
            .subresource_range(color_range());
        d.cmd_pipeline_barrier(
            core.command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_present],
        );
        core.ownership(&[source.image], false);
        Ok(())
    }

    /// [`Core::submit_wait`] that also signals the semaphore the present waits on.
    unsafe fn submit(&self, core: &Core) -> Result<(), String> {
        let d = core.device()?;
        // Diagnostic pass timing only; the commands are unchanged when it is off.
        if let Some(t) = &core.timing {
            t.mark(
                d,
                core.command,
                &format!(
                    "present rotate {}x{}",
                    self.extent.width, self.extent.height
                ),
            );
        }
        d.end_command_buffer(core.command)
            .map_err(|e| vkerr("present: vkEndCommandBuffer", e))?;
        let commands = [core.command];
        let signals = [self.rendered];
        let submits = [vk::SubmitInfo::default()
            .command_buffers(&commands)
            .signal_semaphores(&signals)];
        if let Err(e) = d.queue_submit(core.queue, &submits, core.fence) {
            if e == vk::Result::ERROR_DEVICE_LOST {
                core.lost.set(true);
            }
            return Err(vkerr("present: vkQueueSubmit", e));
        }
        let fence_start = Instant::now();
        if let Err(e) = d.wait_for_fences(&[core.fence], true, FENCE_TIMEOUT_NS) {
            core.lost.set(true);
            return Err(vkerr(
                &format!(
                    "present: vkWaitForFences ({} ms bound)",
                    FENCE_TIMEOUT_NS / 1_000_000
                ),
                e,
            ));
        }
        PRESENT_FENCE_US.fetch_add(fence_start.elapsed().as_micros() as u64, Relaxed);
        d.reset_fences(&[core.fence]).map_err(|e| {
            core.lost.set(true);
            vkerr("present: vkResetFences", e)
        })?;
        if let Some(t) = &core.timing {
            t.collect(d, "present");
        }
        Ok(())
    }

    /// Detaches and destroys every object. The device is idle or lost.
    pub unsafe fn destroy(&mut self, core: &Core) {
        self.detach(core);
        let Some(d) = &core.device else { return };
        d.destroy_semaphore(self.rendered, None);
        d.destroy_fence(self.acquire_fence, None);
        d.destroy_descriptor_pool(self.pool, None);
        for p in self.hdr_pipelines {
            d.destroy_pipeline(p, None);
        }
        d.destroy_pipeline_layout(self.hdr_layout, None);
        d.destroy_pipeline(self.pipeline, None);
        d.destroy_pipeline_layout(self.pipeline_layout, None);
        d.destroy_descriptor_set_layout(self.set_layout, None);
        *self = Presenter::new();
    }
}
