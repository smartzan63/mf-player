//! Vulkan compute backend for the first-party motion interpolator.
//!
//! Same public contract and algorithm as [`crate::motion::MotionEngine`]; the
//! shader bodies in `shaders.rs` are compiled by `build.rs`. All analysis and
//! the warp run in Vulkan. GLES only moves pixels between the caller's
//! textures and shared AHardwareBuffers.
//!
//! Every shared image rests released to `QUEUE_FAMILY_FOREIGN_EXT` in layout
//! `GENERAL`; each submission acquires and releases the ones it uses.
//!
//! Synchronisation is explicit and blocking: `glFinish` runs before the next
//! Vulkan submission after any GLES command on a shared buffer, and each
//! submission ends in one bounded fence wait. A timeout or device loss marks
//! the engine lost, because resources may still be in use.
//!
//! All GL state is restored by [`StateGuard`]. Rows stay in raw order and no
//! sRGB formats are used, so no API flips or re-encodes pixels.
//!
//! The temporal logic mirrors `motion.rs` line for line; keep them in step.
//!
//! Learned synthesis ([`VulkanEngine::enable_npu`]) is off by default and
//! creates nothing until enabled. The model runs on its own thread
//! ([`neural::Worker`]) and the GL thread queues jobs for the current and next
//! pair, so it waits only when a needed result is not ready. Identical sources
//! and model failures fall back to the Vulkan passes; a model failure also
//! disables the session for good.

use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{mem, ptr, slice};

use ash::{vk, Entry};

use crate::gpu::{gl, StateGuard};

#[path = "ycbcr.rs"]
mod ycbcr;
pub use ycbcr::{Crop, DecoderColor, HdrInput};
#[path = "present.rs"]
mod present;
pub use present::Presented;
pub(crate) use present::{
    ACQUIRES, ACQUIRE_FAILURES, ACQUIRE_WAIT_MAX_US, ACQUIRE_WAIT_US, PRESENT_FENCE_US,
};
#[path = "display.rs"]
mod display;
use crate::motion::{
    check, check_pending, get_int, gles_major_version, glx, new_texture, prepare_pack,
    prepare_unpack, require_complete,
};
use crate::neural;
use crate::rpcmem;
use crate::SearchQuality;
pub use display::Display;

/// Bounded source ring.
const RING: usize = 16;
/// Analysis pyramid levels: 1/4, 1/8, 1/16.
const LEVELS: usize = 3;
const MAX_DIMENSION: usize = 16384;
/// Outputs closer than this (in source frames) to a source time are copies (one value with the
/// performance limit's [`generated_per_pair`]).
const EXACT_EPSILON: f64 = smooth_timeline::limit::EXACT_EPSILON;
/// Upper bound for one fence wait.
const FENCE_TIMEOUT_NS: u64 = 2_000_000_000;
/// Upper bound for one wait on an NPU worker result.
const NPU_RESULT_TIMEOUT_NS: u64 = 2_000_000_000;
/// Compute local size (must match `build.rs`).
const LOCAL: usize = 8;
/// Descriptor sets per command buffer (an interpolation uses at most 15).
const MAX_SETS: u32 = 32;
/// Combined-sampler bindings 0..SAMPLERS of the one descriptor layout; the
/// storage output follows (must match `build.rs`). Motion shaders declare at
/// most 4 samplers; unused bindings get the dummy image.
const SAMPLERS: usize = 8;
const OUTPUT_BINDING: usize = SAMPLERS;

const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const INTERNAL_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::STORAGE.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);
const SHARED_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::STORAGE.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

// android/hardware_buffer.h
const AHB_FORMAT_R8G8B8A8_UNORM: u32 = 1;
/// `AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT` and its Vulkan format: HDR output display images.
const AHB_FORMAT_R16G16B16A16_FLOAT: u32 = 0x16;
const WIDE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const AHB_USAGE_GPU_SAMPLED_IMAGE: u64 = 0x100;
const AHB_USAGE_GPU_COLOR_OUTPUT: u64 = 0x200;

const EGL_SUCCESS: i32 = 0x3000;
const EGL_NATIVE_BUFFER_ANDROID: u32 = 0x3140;
const EGL_IMAGE_PRESERVED_KHR: i32 = 0x30D2;
const EGL_TRUE: i32 = 1;
const EGL_NONE: i32 = 0x3038;
const RTLD_NOW: i32 = 2;

const LUMA: usize = 0;
const DOWN: usize = 1;
const COARSE: usize = 2;
const FINE: usize = 3;
const CUT: usize = 4;
const MID: usize = 5;
const WARP: usize = 6;
const MEDIAN: usize = 7;
const PIPELINES: usize = 8;

const SPIRV: [(&str, &[u8]); PIPELINES] = [
    (
        "luma",
        include_bytes!(concat!(env!("OUT_DIR"), "/luma.spv")) as &[u8],
    ),
    (
        "down",
        include_bytes!(concat!(env!("OUT_DIR"), "/down.spv")) as &[u8],
    ),
    (
        "coarse",
        include_bytes!(concat!(env!("OUT_DIR"), "/coarse.spv")) as &[u8],
    ),
    (
        "fine",
        include_bytes!(concat!(env!("OUT_DIR"), "/fine.spv")) as &[u8],
    ),
    (
        "cut",
        include_bytes!(concat!(env!("OUT_DIR"), "/cut.spv")) as &[u8],
    ),
    (
        "mid",
        include_bytes!(concat!(env!("OUT_DIR"), "/mid.spv")) as &[u8],
    ),
    (
        "warp",
        include_bytes!(concat!(env!("OUT_DIR"), "/warp.spv")) as &[u8],
    ),
    (
        "flow_median",
        include_bytes!(concat!(env!("OUT_DIR"), "/flow_median.spv")) as &[u8],
    ),
];
/// Different compilers favour different ways to index the fine search.
/// Keep the generic shader on GPUs without a measured specialization.
fn fine_variant(device: &str) -> Option<(&'static str, &'static [u8])> {
    match device {
        "Mali-G76" => Some((
            "fine_g76",
            include_bytes!(concat!(env!("OUT_DIR"), "/fine_g76.spv")),
        )),
        "Adreno (TM) 840" => Some((
            "fine_840",
            include_bytes!(concat!(env!("OUT_DIR"), "/fine_840.spv")),
        )),
        _ => None,
    }
}

/// Reduced motion search ([`VulkanEngine::enable_low_search`]):
/// the warp reading a 1/8-resolution mid field (`build.rs` makes it from
/// `WARP_SHADER`); created on the first switch only.
const WARP_EIGHTH_SPIRV: (&str, &[u8]) = (
    "warp_eighth",
    include_bytes!(concat!(env!("OUT_DIR"), "/warp_eighth.spv")) as &[u8],
);
/// Probe/diagnostic only (the app sets no variables): `1` starts every
/// GPU-only engine in the reduced motion search.
const LOW_SEARCH_ENV: &str = "SMOOTH_FORCE_LOWSEARCH";
/// Share of the normal search's analysis cost (first output minus a further
/// output) predicted for the reduced search before it has its own
/// measurement. The 1/4 flow levels dominate the analysis at 1080p, and one
/// octave lower costs roughly a quarter of them. Rounded up, so the switch is
/// made only with margin; the reduced search's own measurement replaces it
/// after [`COST_WARMUP_OUTPUTS`] + [`COST_MIN_SAMPLES`] outputs.
const LOW_SEARCH_ANALYSIS_SHARE: f64 = 0.35;
/// Further-output cost as a share of the first output, used for the reduced
/// search's prediction only when further outputs were never measured (a
/// degraded GPU-only governor generates one per pair). Mid field plus warp
/// are a small part of a first output.
const LOW_SEARCH_EXTRA_SHARE: f64 = 0.1;
/// Wide coarse variant; replaces `SPIRV[COARSE]` at pipeline creation for
/// [`SearchQuality::Wide`]. Only the selected coarse pipeline is created.
const COARSE_WIDE_SPIRV: (&str, &[u8]) = (
    "coarse_wide",
    include_bytes!(concat!(env!("OUT_DIR"), "/coarse_wide.spv")) as &[u8],
);
/// Optional learned mode only; pipelines are created by `enable_npu`.
const NPU_RESIZE_SPIRV: (&str, &[u8]) = (
    "npu_resize",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_resize.spv")) as &[u8],
);
/// Experimental midpoint mix (one extra execute per pair at t = 0.5). Off:
/// learned outputs use only the phase-specific fields; the
/// warp shader does not read the midpoint image.
const MIDPOINT_MIX: bool = false;
const NPU_WARP_SPIRV: (&str, &[u8]) = (
    "npu_warp",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_warp.spv")) as &[u8],
);
/// Hybrid mode of the learned engine, read once by `enable_npu`: on by default,
/// every output is rendered with the Vulkan passes, the pair flows seeded by one
/// learned t = 0.5 job per pair. `0` selects the phase-specific learned warp.
const NPU_HYBRID_ENV: &str = "SMOOTH_NPU_HYBRID";
/// Confidence blend of the hybrid mode, read once by `enable_npu`: on by
/// default in hybrid mode. A pair whose Vulkan flows are forward/backward
/// inconsistent (`NPU_BLEND_DEFINES`) also runs the learned job of each
/// output phase, mixed in where the flows disagree. `0`: plain hybrid mode
/// without the blend. No effect with [`NPU_HYBRID_ENV`] `0`.
const NPU_BLEND_ENV: &str = "SMOOTH_NPU_BLEND";
/// Diagnostic, blend mode only: `1` stores the blend weight in the output alpha.
const NPU_BLEND_DEBUG_ENV: &str = "SMOOTH_NPU_BLEND_DEBUG";
/// Blend mode only: the mask is also read at the learned B source by
/// default; `0` drops that sample.
const NPU_BLEND_B_ENV: &str = "SMOOTH_NPU_BLEND_B";
/// Learned selector of the blend mode, read once by `enable_npu`: on by
/// default (not with [`NPU_BLEND_DEBUG_ENV`]). A flagged pair whose unsure
/// block count reaches [`LEARNED_ON`] (or [`LEARNED_OFF`] when the pair right
/// before it was selected) takes the plain learned warp of every phase
/// instead of the blend. `0`: blend mode without the selector.
const NPU_SELECT_ENV: &str = "SMOOTH_NPU_SELECT";
/// Selector thresholds in unsure level-0 blocks of a 1080p field (480 x 270
/// blocks), scaled by the actual level-0 size.
const LEARNED_ON: f64 = 2000.0;
const LEARNED_OFF: f64 = 1000.0;
/// The blend flag threshold of `NPU_BLEND_DEFINES` (`BLEND_FLAG_MIN`), in
/// unsure level-0 blocks.
const BLEND_FLAG_MIN: f64 = 200.0;
/// Factor between the blend flag thresholds of generated levels 1, 2 and 3.
const BLEND_LEVEL_STEP: f64 = 2.0;
/// Experimental seed check of the blend mode, read once by `enable_npu`: off
/// by default. `1`: a level-0 block is also unsure where the Vulkan forward
/// flow leaves the hybrid seed on textured content (`NPU_SEEDCHK_DEFINES`),
/// so the flag, the blend weight and the selector count those blocks too.
/// Off: the confidence pass ignores the seed.
const NPU_SEEDCHK_ENV: &str = "SMOOTH_NPU_SEEDCHK";
/// Diagnostic, blend mode only: a directory. Every seeded pair (a, b) writes
/// `pair-<a>-<b>.flow` there: its level-0 forward flow, backward flow and
/// seed, each `encodeFlow` RGBA8 rows of the level-0 size, in that order.
const NPU_FLOW_DUMP_ENV: &str = "SMOOTH_NPU_FLOW_DUMP";
const NPU_BLEND_SPIRV: (&str, &[u8]) = (
    "npu_blend",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_blend.spv")) as &[u8],
);
const NPU_BLEND_DEBUG_SPIRV: (&str, &[u8]) = (
    "npu_blend_debug",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_blend_debug.spv")) as &[u8],
);
const NPU_BLEND_B_SPIRV: (&str, &[u8]) = (
    "npu_blend_b",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_blend_b.spv")) as &[u8],
);
const NPU_BLEND_B_DEBUG_SPIRV: (&str, &[u8]) = (
    "npu_blend_b_debug",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_blend_b_debug.spv")) as &[u8],
);
const NPU_FB_CONF_SPIRV: (&str, &[u8]) = (
    "npu_fb_conf",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_fb_conf.spv")) as &[u8],
);
const NPU_FB_CONF_SEEDCHK_SPIRV: (&str, &[u8]) = (
    "npu_fb_conf_seedchk",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_fb_conf_seedchk.spv")) as &[u8],
);
const NPU_FLAG_TILE_SPIRV: (&str, &[u8]) = (
    "npu_flag_tile",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_flag_tile.spv")) as &[u8],
);
const NPU_FLAG_SUM_SPIRV: (&str, &[u8]) = (
    "npu_flag_sum",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_flag_sum.spv")) as &[u8],
);
const NPU_REGION_SPIRV: (&str, &[u8]) = (
    "npu_region",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_region.spv")) as &[u8],
);
/// Mid-field blocks per side of one `npu_flag_tile` texel.
const FLAG_TILE: usize = 8;
/// Diagnostic only: `1` makes the engine also log the per-stage wall-time
/// totals once at teardown (logcat and stderr). The per-second stage times in
/// the governor line are always measured.
const STAGE_PROFILE_ENV: &str = "SMOOTH_PLAYER_STAGE_PROFILE";
/// Cost governor, see [`Governor`]. Lateness debt: each pair
/// adds its wall time (first output to the next pair's first output, so the
/// caller's own GL work counts too) minus the source frame interval, floored
/// at zero. While the engine is ahead the caller paces it and the debt stays
/// near zero. Above `GOVERNOR_ENTER` x interval, new pairs whose flag comes
/// out true stay plain hybrid (no phase jobs, no blend, no selector) until
/// the debt is back at zero, or until it is calm (below). 1.5 intervals
/// because Media3's output queue absorbs a smaller constant lag without drops,
/// and a lower threshold lets a single slow pair degrade.
const GOVERNOR_ENTER: f64 = 1.5;
/// Calm: a source-paced engine cannot
/// pay a debt back (each pair takes exactly one interval), so jitter would
/// ratchet the debt up. The debt growing by at most `GOVERNOR_CALM_GROWTH` x
/// interval over `GOVERNOR_CALM_PAIRS` pairs restarts it from zero (the
/// constant lag becomes the new reference); degraded, it also leaves when
/// the cost EWMA is at most `GOVERNOR_LEAVE` x interval.
const GOVERNOR_CALM_PAIRS: u32 = 24;
const GOVERNOR_CALM_GROWTH: f64 = 0.25;
const GOVERNOR_LEAVE: f64 = 0.95;
/// A wall gap above this many intervals is a pause, stall or start: the
/// debt restarts from zero.
const GOVERNOR_GAP: f64 = 4.0;
/// EWMA weight of the newest pair cost (engine time, logged only).
const GOVERNOR_ALPHA: f64 = 0.125;
/// Generated-frame levels (the quality preference; set by
/// [`VulkanEngine::set_generated_level`]): of the `m` interpolated outputs of
/// a source pair, level 0 generates all, 1 the `ceil(3m/4)`, 2 the `ceil(m/2)`
/// and 3 one, those with the phase nearest 0.5 first (ties: the earlier
/// output). Every other output shows its nearest source frame.
pub const GENERATED_LEVELS: u8 = 4;
/// Diagnostic, read once at construction: `0` keeps the governor measuring
/// and logging but never degrading, so outputs are those of an ungoverned engine;
/// `force` degrades every pair (test of the degraded path).
const GOVERNOR_ENV: &str = "SMOOTH_NPU_GOVERNOR";
/// Hybrid mode only; pipelines are created by `enable_npu`.
const NPU_SEED_SPIRV: (&str, &[u8]) = (
    "npu_seed",
    include_bytes!(concat!(env!("OUT_DIR"), "/npu_seed.spv")) as &[u8],
);
const COARSE_NPU_SPIRV: (&str, &[u8]) = (
    "coarse_npu",
    include_bytes!(concat!(env!("OUT_DIR"), "/coarse_npu.spv")) as &[u8],
);
const COARSE_WIDE_NPU_SPIRV: (&str, &[u8]) = (
    "coarse_wide_npu",
    include_bytes!(concat!(env!("OUT_DIR"), "/coarse_wide_npu.spv")) as &[u8],
);
const FINE_NPU_SPIRV: (&str, &[u8]) = (
    "fine_npu",
    include_bytes!(concat!(env!("OUT_DIR"), "/fine_npu.spv")) as &[u8],
);
/// Level-0 forward flow of the hybrid analysis at the scene-cut test's
/// sample texels only (`CUT_POINTS_DEFINE`); dispatched as 64 x 68.
const FINE_CUT_POINTS_SPIRV: (&str, &[u8]) = (
    "fine_cut_points",
    include_bytes!(concat!(env!("OUT_DIR"), "/fine_cut_points.spv")) as &[u8],
);
const CUT_POINTS_DISPATCH: (usize, usize) = (64, 68);
/// GPU pack of the learned mode (see [`Packing`]): read once by
/// `enable_npu`, on by default for an FP16 NCHW signature. `0` keeps the CPU
/// pack and unpack (readback, cached copies, upload copies).
const NPU_GPU_PACK_ENV: &str = "SMOOTH_NPU_GPU_PACK";
/// Zero copy (on top of the GPU pack): the `frames` and output
/// slot buffers are rpcmem shared memory imported into Vulkan, and QNN binds
/// registered handles instead of copying RAW client buffers. Read when the
/// device is created (the dma_buf import extensions are enabled only then)
/// and by `enable_npu`; `0` keeps plain mapped Vulkan buffers.
const NPU_ZERO_COPY_ENV: &str = "SMOOTH_NPU_ZERO_COPY";
const NPU_PACK_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/npu_pack.spv"));
const NPU_UNPACK_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/npu_unpack.spv"));
/// Keep both endpoints of the current pair plus the whole decoder lead.
/// A shorter ring can overwrite a prepared input when an older pair misses.
const PACK_POSITIONS: usize = smooth_timeline::rate::MAX_FRAMES_AHEAD + 2;
/// Local size of the pack shaders and their push block (8 words).
const PACK_LOCAL: usize = 64;
const PACK_PUSH: u32 = 32;
/// Network-sized resize targets are also copied to a host buffer.
const NPU_RESIZE_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    INTERNAL_USAGE.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw(),
);

/// Push constants, std430 as generated by `build.rs`:
/// `vec2 v0..v3` at offsets 0, 8, 16, 24 and `float f0` at 32 (36 bytes).
/// Each shader's vec2 uniforms map to v0.. in declaration order, `u_t` to f0.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    v: [[f32; 2]; 4],
    f: f32,
}
const PUSH_SIZE: u32 = 36;
const _: () = assert!(mem::size_of::<Push>() == PUSH_SIZE as usize);

impl Push {
    fn new(values: &[[f32; 2]], f: f32) -> Self {
        let mut push = Push {
            f,
            ..Push::default()
        };
        push.v[..values.len()].copy_from_slice(values);
        push
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: repr(C) plain f32 data without padding (checked size 36).
        unsafe { slice::from_raw_parts((self as *const Self).cast(), mem::size_of::<Self>()) }
    }
}

fn dims(size: (usize, usize)) -> [f32; 2] {
    [size.0 as f32, size.1 as f32]
}

/// A level padded by one texel per side (the flow median field).
fn padded(size: (usize, usize)) -> (usize, usize) {
    (size.0 + 2, size.1 + 2)
}

fn inv(size: (usize, usize)) -> [f32; 2] {
    [1.0 / size.0 as f32, 1.0 / size.1 as f32]
}

fn vkerr(stage: &str, result: vk::Result) -> String {
    format!("{stage}: {result:?} ({})", result.as_raw())
}

// ---------------------------------------------------------------------------
// Platform entry points

#[cfg_attr(target_os = "android", link(name = "dl"))]
extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlerror() -> *const c_char;
    #[link_name = "dup"]
    fn libc_dup(fd: i32) -> i32;
    #[link_name = "close"]
    fn libc_close(fd: i32) -> i32;
}

#[link(name = "EGL")]
extern "C" {
    fn eglGetCurrentDisplay() -> *mut c_void;
    fn eglGetCurrentContext() -> *mut c_void;
    fn eglGetProcAddress(name: *const c_char) -> *const c_void;
    fn eglGetError() -> i32;
}

#[link(name = "GLESv2")]
extern "C" {
    fn glFinish();
}

/// `AHardwareBuffer_Desc` (android/hardware_buffer.h).
#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct AhbDesc {
    width: u32,
    height: u32,
    layers: u32,
    format: u32,
    usage: u64,
    stride: u32,
    rfu0: u32,
    rfu1: u64,
}

type AhbAllocate = unsafe extern "C" fn(*const AhbDesc, *mut *mut c_void) -> i32;
type AhbDescribe = unsafe extern "C" fn(*const c_void, *mut AhbDesc);
type AhbRelease = unsafe extern "C" fn(*mut c_void);
type AhbAcquire = unsafe extern "C" fn(*mut c_void);
type AhbIsSupported = unsafe extern "C" fn(*const AhbDesc) -> i32;

/// libandroid AHardwareBuffer entry points, resolved at runtime (no link
/// dependency; `isSupported` is API 29 and optional).
struct AhbApi {
    lib: *mut c_void,
    allocate: AhbAllocate,
    describe: AhbDescribe,
    release: AhbRelease,
    acquire: AhbAcquire,
    is_supported: Option<AhbIsSupported>,
    /// `ANativeWindow_acquire` / `ANativeWindow_release` (window presentation, [`present`]).
    window_acquire: Option<AhbAcquire>,
    window_release: Option<AhbRelease>,
}

unsafe fn dl_symbol<T: Copy>(lib: *mut c_void, name: &CStr) -> Option<T> {
    let address = dlsym(lib, name.as_ptr());
    if address.is_null() || mem::size_of::<T>() != mem::size_of::<*mut c_void>() {
        return None;
    }
    Some(mem::transmute_copy(&address))
}

impl AhbApi {
    fn load() -> Result<Self, String> {
        // SAFETY: plain dynamic loading; symbol signatures follow the NDK header.
        unsafe {
            let lib = dlopen(c"libandroid.so".as_ptr(), RTLD_NOW);
            if lib.is_null() {
                let reason = dlerror();
                let reason = if reason.is_null() {
                    "unknown".into()
                } else {
                    CStr::from_ptr(reason).to_string_lossy().into_owned()
                };
                return Err(format!("dlopen libandroid.so failed: {reason}"));
            }
            let api = (|| {
                Some(AhbApi {
                    lib,
                    allocate: dl_symbol(lib, c"AHardwareBuffer_allocate")?,
                    describe: dl_symbol(lib, c"AHardwareBuffer_describe")?,
                    release: dl_symbol(lib, c"AHardwareBuffer_release")?,
                    acquire: dl_symbol(lib, c"AHardwareBuffer_acquire")?,
                    is_supported: dl_symbol(lib, c"AHardwareBuffer_isSupported"),
                    window_acquire: dl_symbol(lib, c"ANativeWindow_acquire"),
                    window_release: dl_symbol(lib, c"ANativeWindow_release"),
                })
            })();
            match api {
                Some(api) => Ok(api),
                None => {
                    dlclose(lib);
                    Err("libandroid lacks AHardwareBuffer_allocate/describe/release/acquire".into())
                }
            }
        }
    }
}

impl Drop for AhbApi {
    fn drop(&mut self) {
        // SAFETY: own dlopen reference; every AHB was released before.
        if !self.lib.is_null() {
            unsafe { dlclose(self.lib) };
        }
    }
}

type GetNativeClientBuffer = unsafe extern "C" fn(*const c_void) -> *mut c_void;
type CreateImage =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, *const i32) -> *mut c_void;
type DestroyImage = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
type ImageTargetTexture = unsafe extern "C" fn(u32, *mut c_void);

/// EGL/GLES extension entry points on the owning display.
struct EglApi {
    display: *mut c_void,
    native_client: GetNativeClientBuffer,
    create: CreateImage,
    destroy: DestroyImage,
    target: ImageTargetTexture,
}

unsafe fn egl_proc<T: Copy>(name: &CStr) -> Result<T, String> {
    let address = eglGetProcAddress(name.as_ptr());
    if address.is_null() || mem::size_of::<T>() != mem::size_of::<*const c_void>() {
        return Err(format!(
            "eglGetProcAddress({}) returned null",
            name.to_string_lossy()
        ));
    }
    Ok(mem::transmute_copy(&address))
}

impl EglApi {
    fn load(display: *mut c_void) -> Result<Self, String> {
        // SAFETY: signatures follow EGL_ANDROID_get_native_client_buffer,
        // EGL_KHR_image_base and GL_OES_EGL_image.
        unsafe {
            Ok(EglApi {
                display,
                native_client: egl_proc(c"eglGetNativeClientBufferANDROID")?,
                create: egl_proc(c"eglCreateImageKHR")?,
                destroy: egl_proc(c"eglDestroyImageKHR")?,
                target: egl_proc(c"glEGLImageTargetTexture2DOES")?,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Images

/// Device-local internal image (always in `GENERAL` after initialisation).
#[derive(Clone, Copy, Default)]
struct Img {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
}

impl Img {
    /// # Safety
    /// Not in use by the device; null handles are ignored.
    unsafe fn destroy(&mut self, device: &ash::Device) {
        device.destroy_image_view(self.view, None);
        device.destroy_image(self.image, None);
        device.free_memory(self.memory, None);
        *self = Img::default();
    }
}

/// Persistently mapped host-visible staging buffer.
struct HostBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: usize,
    coherent: bool,
    /// Property flags of the chosen memory type (logged).
    flags: vk::MemoryPropertyFlags,
    /// The rpcmem block the memory was imported from (NPU zero copy, see
    /// [`Core::create_rpc_buffer`]); `ptr` is then its CPU mapping and the
    /// block is freed after the Vulkan memory.
    rpc: Option<rpcmem::Block>,
}

impl HostBuf {
    fn null() -> Self {
        HostBuf {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            ptr: ptr::null_mut(),
            size: 0,
            coherent: true,
            flags: vk::MemoryPropertyFlags::empty(),
            rpc: None,
        }
    }

    /// # Safety
    /// No submission writing the range is pending.
    unsafe fn bytes(&self, offset: usize, len: usize) -> Result<&[u8], String> {
        if self.ptr.is_null() || offset.checked_add(len).is_none_or(|end| end > self.size) {
            return Err(format!(
                "staging range {offset}+{len} outside mapped {} bytes",
                self.size
            ));
        }
        Ok(slice::from_raw_parts(self.ptr.add(offset), len))
    }

    /// # Safety
    /// No submission using the buffer is pending; nothing borrows `ptr`.
    unsafe fn bytes_mut(&mut self, offset: usize, len: usize) -> Result<&mut [u8], String> {
        if self.ptr.is_null() || offset.checked_add(len).is_none_or(|end| end > self.size) {
            return Err(format!(
                "staging range {offset}+{len} outside mapped {} bytes",
                self.size
            ));
        }
        Ok(slice::from_raw_parts_mut(self.ptr.add(offset), len))
    }

    /// Makes device writes visible to the host (non-coherent memory only).
    unsafe fn invalidate(&self, device: &ash::Device) -> Result<(), String> {
        if self.coherent {
            return Ok(());
        }
        let range = vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        device
            .invalidate_mapped_memory_ranges(&[range])
            .map_err(|e| vkerr("vkInvalidateMappedMemoryRanges", e))
    }

    /// Makes host writes available to the device (non-coherent memory only).
    unsafe fn flush(&self, device: &ash::Device) -> Result<(), String> {
        if self.coherent {
            return Ok(());
        }
        let range = vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        device
            .flush_mapped_memory_ranges(&[range])
            .map_err(|e| vkerr("vkFlushMappedMemoryRanges", e))
    }

    /// # Safety
    /// Not in use by the device; null handles are ignored.
    unsafe fn destroy(&mut self, device: &ash::Device) {
        if !self.ptr.is_null() && self.rpc.is_none() {
            device.unmap_memory(self.memory);
        }
        device.destroy_buffer(self.buffer, None);
        device.free_memory(self.memory, None);
        // Dropping the old value frees the rpcmem block last.
        *self = HostBuf::null();
    }

    /// The rpcmem block for QNN registration: its fd and whole size.
    fn shared(&self) -> Option<neural::SharedBuffer> {
        self.rpc.as_ref().map(|b| neural::SharedBuffer {
            fd: b.fd(),
            total: b.size(),
        })
    }
}

/// One AHardwareBuffer seen by both APIs. Destruction order: GL texture,
/// EGLImage, Vulkan view/image/memory, then the own AHB reference.
struct Shared {
    ahb: *mut c_void,
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    egl_image: *mut c_void,
    texture: u32,
    /// The GL texture name belongs to the caller (an adopted output): never deleted here.
    borrowed: bool,
}

/// The Vulkan side of the image a render writes: an adopted output or the shared output.
#[derive(Clone, Copy)]
struct Out {
    image: vk::Image,
    view: vk::ImageView,
    texture: u32,
}

impl Shared {
    fn null() -> Self {
        Shared {
            ahb: ptr::null_mut(),
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            memory: vk::DeviceMemory::null(),
            egl_image: ptr::null_mut(),
            texture: 0,
            borrowed: false,
        }
    }

    /// # Safety
    /// Not in use by either API (device idle, GL finished or still ordered
    /// by the driver). `gl_current`: the owning context is current, so the
    /// texture name can be deleted; otherwise it is left to the context.
    unsafe fn destroy(
        &mut self,
        device: Option<&ash::Device>,
        egl: Option<&EglApi>,
        ahb: &AhbApi,
        gl_current: bool,
    ) {
        if gl_current && self.texture != 0 && !self.borrowed {
            gl::glDeleteTextures(1, &self.texture);
        }
        self.texture = 0;
        if let (false, Some(egl)) = (self.egl_image.is_null(), egl) {
            (egl.destroy)(egl.display, self.egl_image);
            self.egl_image = ptr::null_mut();
        }
        if let Some(device) = device {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
        self.view = vk::ImageView::null();
        self.image = vk::Image::null();
        self.memory = vk::DeviceMemory::null();
        if !self.ahb.is_null() {
            (ahb.release)(self.ahb);
            self.ahb = ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy)]
struct Input {
    view: vk::ImageView,
    linear: bool,
}

fn linear(img: vk::ImageView) -> Input {
    Input {
        view: img,
        linear: true,
    }
}

fn nearest(img: vk::ImageView) -> Input {
    Input {
        view: img,
        linear: false,
    }
}

// ---------------------------------------------------------------------------
// Vulkan core

struct Core {
    instance: ash::Instance,
    device: Option<ash::Device>,
    ahb_ext: Option<ash::android::external_memory_android_hardware_buffer::Device>,
    physical: vk::PhysicalDevice,
    family: u32,
    queue: vk::Queue,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Driver-reported AHB usage for `SHARED_USAGE` plus GPU sampled/colour
    /// output for the GLES side. All returned bits are kept (vendor bits too).
    ahb_usage: u64,
    linear: vk::Sampler,
    nearest: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; PIPELINES],
    descriptor_pool: vk::DescriptorPool,
    command_pool: vk::CommandPool,
    command: vk::CommandBuffer,
    /// `samplerYcbcrConversion` enabled (decoder input, [`ycbcr`]).
    ycbcr: bool,
    /// Window presentation ([`present`]), each enabled only when
    /// offered: `VK_KHR_surface` + `VK_KHR_android_surface` (instance),
    /// `VK_KHR_swapchain` and `VK_GOOGLE_display_timing` (device).
    surface_ext: Option<(
        ash::khr::surface::Instance,
        ash::khr::android_surface::Instance,
    )>,
    swapchain_ext: Option<ash::khr::swapchain::Device>,
    display_timing: Option<ash::google::display_timing::Device>,
    /// HDR output, each enabled only when offered and changing no other work:
    /// `VK_EXT_swapchain_colorspace` (instance; HDR colour spaces listed and accepted),
    /// `VK_EXT_hdr_metadata` (device) and `shaderStorageImageExtendedFormats` (the
    /// present pass's `rgb10_a2` writes).
    colorspace_ext: bool,
    hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    extended_formats: bool,
    /// dma_buf import for the NPU zero copy ([`NPU_ZERO_COPY_ENV`]):
    /// `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`,
    /// enabled only when both are offered and the switch is not `0`.
    fd_ext: Option<ash::khr::external_memory_fd::Device>,
    fence: vk::Fence,
    /// Fence timeout or device loss: resources may still be in use.
    lost: Cell<bool>,
    /// Diagnostic GPU pass timing ([`PASS_TIMING_ENV`]); `None` by default.
    timing: Option<PassTiming>,
    /// The coarse search is [`SearchQuality::Wide`] (cost memory key).
    wide: bool,
    neon_threads: usize,
    prepack: bool,
    ahead: PrepareAhead,
    // Last: the loader library outlives the instance destroyed in drop.
    _entry: Option<Entry>,
}

/// Diagnostic, read once at construction: `1` times every pass on the GPU and
/// prints the totals when the engine is dropped. Unset, the recorded command
/// buffers are unchanged.
const PASS_TIMING_ENV: &str = "SMOOTH_VK_PASS_TIMING";
/// The same switch for the app: an Android system property,
/// `adb shell setprop debug.smooth.pass_timing 1`, read once per core.
const PASS_TIMING_PROPERTY: &std::ffi::CStr = c"debug.smooth.pass_timing";
const PASS_QUERIES: u32 = 128;
struct PassTiming {
    pool: vk::QueryPool,
    period_ns: f64,
    labels: std::cell::RefCell<Vec<String>>,
    totals: std::cell::RefCell<std::collections::BTreeMap<String, (f64, u64)>>,
    /// Since the last [`window_line`](Self::window_line).
    window: std::cell::RefCell<std::collections::BTreeMap<String, (f64, u64)>>,
    /// Since the last [`hold_lines`](Self::hold_lines) (debug rung hold).
    hold: std::cell::RefCell<std::collections::BTreeMap<String, (f64, u64)>>,
}

#[cfg(target_os = "android")]
extern "C" {
    fn __system_property_get(
        name: *const std::ffi::c_char,
        value: *mut std::ffi::c_char,
    ) -> std::ffi::c_int;
}

fn tuning_option(env: &str, property: &std::ffi::CStr) -> Option<u8> {
    if let Ok(value) = std::env::var(env) {
        return value
            .as_bytes()
            .first()
            .copied()
            .filter(|_| value.len() == 1);
    }
    #[cfg(target_os = "android")]
    {
        let mut value = [0 as std::ffi::c_char; 92];
        // SAFETY: NUL terminated property name and PROP_VALUE_MAX bytes.
        if unsafe { __system_property_get(property.as_ptr(), value.as_mut_ptr()) } == 1 {
            return Some(value[0].to_ne_bytes()[0]);
        }
    }
    let _ = property;
    None
}

/// [`PASS_TIMING_PROPERTY`] is `1` (Android only).
fn pass_timing_property() -> bool {
    #[cfg(target_os = "android")]
    {
        // PROP_VALUE_MAX is 92 bytes including the NUL.
        let mut value = [0 as std::ffi::c_char; 92];
        // SAFETY: NUL-terminated name, buffer of PROP_VALUE_MAX bytes.
        let n = unsafe { __system_property_get(PASS_TIMING_PROPERTY.as_ptr(), value.as_mut_ptr()) };
        n == 1 && value[0] == b'1' as std::ffi::c_char
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = PASS_TIMING_PROPERTY;
        false
    }
}

impl PassTiming {
    unsafe fn new(core: &Core) -> Option<Self> {
        let property = pass_timing_property();
        if std::env::var(PASS_TIMING_ENV).as_deref() != Ok("1") && !property {
            return None;
        }
        if property {
            neural::log("pass_timing on (debug.smooth.pass_timing=1): per-pass GPU time per governor second");
        }
        let d = core.device.as_ref()?;
        let props = core.instance.get_physical_device_properties(core.physical);
        let bits = core
            .instance
            .get_physical_device_queue_family_properties(core.physical)[core.family as usize]
            .timestamp_valid_bits;
        if bits == 0 {
            eprintln!(
                "pass_timing unavailable: queue family {} has no timestamp bits",
                core.family
            );
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(PASS_QUERIES);
        let pool = d.create_query_pool(&info, None).ok()?;
        eprintln!(
            "pass_timing on: period_ns={} valid_bits={bits}",
            props.limits.timestamp_period
        );
        Some(PassTiming {
            pool,
            period_ns: f64::from(props.limits.timestamp_period),
            labels: Default::default(),
            totals: Default::default(),
            window: Default::default(),
            hold: Default::default(),
        })
    }
    unsafe fn start(&self, d: &ash::Device, command: vk::CommandBuffer) {
        d.cmd_reset_query_pool(command, self.pool, 0, PASS_QUERIES);
        d.cmd_write_timestamp(
            command,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            self.pool,
            0,
        );
        self.labels.borrow_mut().clear();
    }
    unsafe fn mark(&self, d: &ash::Device, command: vk::CommandBuffer, label: &str) {
        let mut labels = self.labels.borrow_mut();
        if (labels.len() as u32) + 1 < PASS_QUERIES {
            d.cmd_write_timestamp(
                command,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                labels.len() as u32 + 1,
            );
            labels.push(label.to_string());
        }
    }
    unsafe fn collect(&self, d: &ash::Device, submission: &str) {
        let labels = self.labels.borrow();
        let mut data = vec![0u64; labels.len() + 1];
        if d.get_query_pool_results(
            self.pool,
            0,
            &mut data,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )
        .is_err()
        {
            return;
        }
        let mut totals = self.totals.borrow_mut();
        let mut window = self.window.borrow_mut();
        let mut hold = self.hold.borrow_mut();
        let mut add = |key: String, ns: f64| {
            for map in [&mut *totals, &mut *window, &mut *hold] {
                let e = map.entry(key.clone()).or_insert((0.0, 0));
                e.0 += ns;
                e.1 += 1;
            }
        };
        for (i, label) in labels.iter().enumerate() {
            let ns = data[i + 1].wrapping_sub(data[i]) as f64 * self.period_ns;
            add(format!("{submission} | {label}"), ns);
        }
        let ns = data[labels.len()].wrapping_sub(data[0]) as f64 * self.period_ns;
        add(format!("{submission} | (submission total)"), ns);
    }
    /// Every pass timed since the last call; clears it. Split into lines of at
    /// most about 3000 bytes because logcat keeps about 4 KB per line.
    fn window_lines(&self, second: u64) -> Vec<String> {
        Self::drain_lines(
            &mut self.window.borrow_mut(),
            &format!("pass_timing window second={second}"),
        )
    }
    /// The same for one ladder window of the debug rung hold: `pass_timing hold
    /// hold_t=S gpu_ms=G | ...`, every pass timed since the previous hold window.
    fn hold_lines(&self, label: &str) -> Vec<String> {
        Self::drain_lines(
            &mut self.hold.borrow_mut(),
            &format!("pass_timing hold {label}"),
        )
    }
    fn drain_lines(
        window: &mut std::collections::BTreeMap<String, (f64, u64)>,
        head: &str,
    ) -> Vec<String> {
        const MAX_LINE: usize = 3000;
        let gpu_ns: f64 = window
            .iter()
            .filter(|(k, _)| k.ends_with("(submission total)"))
            .map(|(_, v)| v.0)
            .sum();
        let mut lines = vec![format!("{head} gpu_ms={:.1}", gpu_ns / 1e6)];
        for (key, (ns, n)) in window.iter() {
            let item = format!(" | {key} mean_us={:.1} n={n}", ns / 1e3 / *n as f64);
            if lines
                .last()
                .is_some_and(|l| l.len() + item.len() > MAX_LINE)
            {
                lines.push(format!("{head} (continued)"));
            }
            if let Some(line) = lines.last_mut() {
                line.push_str(&item);
            }
        }
        window.clear();
        lines
    }
    fn report(&self) {
        for (key, (ns, n)) in self.totals.borrow().iter() {
            eprintln!(
                "pass_timing {key} | total_ms={:.3} count={n} mean_us={:.1}",
                ns / 1e6,
                ns / 1e3 / *n as f64
            );
        }
    }
}

impl Core {
    fn new(width: usize, height: usize, quality: SearchQuality) -> Result<Self, String> {
        // SAFETY: standard Vulkan bring-up; every created object is owned by
        // `core` and destroyed by its Drop on any later error.
        unsafe {
            let entry = Entry::load().map_err(|e| format!("Vulkan loader unavailable: {e}"))?;
            let version = entry
                .try_enumerate_instance_version()
                .map_err(|e| vkerr("vkEnumerateInstanceVersion", e))?
                .unwrap_or(vk::API_VERSION_1_0);
            if version < vk::API_VERSION_1_1 {
                return Err(format!(
                    "Vulkan loader {}.{} below 1.1",
                    vk::api_version_major(version),
                    vk::api_version_minor(version)
                ));
            }
            let app = vk::ApplicationInfo::default()
                .application_name(c"smoothframes motion")
                .api_version(vk::API_VERSION_1_1);
            // Presentation is optional: the surface extensions are enabled only
            // when the loader offers both; compute work does not depend on them.
            let offered = entry
                .enumerate_instance_extension_properties(None)
                .unwrap_or_default();
            let surface_names = [ash::khr::surface::NAME, ash::khr::android_surface::NAME];
            let surface = surface_names.iter().all(|n| {
                offered
                    .iter()
                    .any(|x| CStr::from_ptr(x.extension_name.as_ptr()) == *n)
            });
            let mut names: Vec<*const c_char> = if surface {
                surface_names.iter().map(|n| n.as_ptr()).collect()
            } else {
                Vec::new()
            };
            // HDR colour spaces: optional, presentation only.
            let colorspace_ext = surface
                && offered.iter().any(|x| {
                    CStr::from_ptr(x.extension_name.as_ptr())
                        == ash::ext::swapchain_colorspace::NAME
                });
            if colorspace_ext {
                names.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
            }
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&app)
                        .enabled_extension_names(&names),
                    None,
                )
                .map_err(|e| vkerr("vkCreateInstance", e))?;
            let surface_ext = surface.then(|| {
                (
                    ash::khr::surface::Instance::new(&entry, &instance),
                    ash::khr::android_surface::Instance::new(&entry, &instance),
                )
            });
            let mut core = Core {
                instance,
                device: None,
                ahb_ext: None,
                physical: vk::PhysicalDevice::null(),
                family: 0,
                queue: vk::Queue::null(),
                memory: vk::PhysicalDeviceMemoryProperties::default(),
                ahb_usage: 0,
                linear: vk::Sampler::null(),
                nearest: vk::Sampler::null(),
                set_layout: vk::DescriptorSetLayout::null(),
                pipeline_layout: vk::PipelineLayout::null(),
                pipelines: [vk::Pipeline::null(); PIPELINES],
                descriptor_pool: vk::DescriptorPool::null(),
                command_pool: vk::CommandPool::null(),
                command: vk::CommandBuffer::null(),
                ycbcr: false,
                surface_ext,
                swapchain_ext: None,
                display_timing: None,
                colorspace_ext,
                hdr_metadata: None,
                extended_formats: false,
                fd_ext: None,
                fence: vk::Fence::null(),
                lost: Cell::new(false),
                timing: None,
                wide: quality == SearchQuality::Wide,
                neon_threads: 0,
                prepack: false,
                ahead: PrepareAhead::Off,
                _entry: Some(entry),
            };
            core.init(width, height, quality)?;
            core.timing = PassTiming::new(&core);
            Ok(core)
        }
    }

    unsafe fn init(
        &mut self,
        width: usize,
        height: usize,
        quality: SearchQuality,
    ) -> Result<(), String> {
        let required = [
            ash::android::external_memory_android_hardware_buffer::NAME,
            ash::ext::queue_family_foreign::NAME,
        ];
        let physicals = self
            .instance
            .enumerate_physical_devices()
            .map_err(|e| vkerr("vkEnumeratePhysicalDevices", e))?;
        let mut chosen = None;
        let mut rejected = Vec::new();
        for physical in physicals {
            let props = self.instance.get_physical_device_properties(physical);
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            if props.api_version < vk::API_VERSION_1_1 {
                rejected.push(format!("{name}: API below 1.1"));
                continue;
            }
            let extensions = self
                .instance
                .enumerate_device_extension_properties(physical)
                .map_err(|e| vkerr("vkEnumerateDeviceExtensionProperties", e))?;
            if let Some(missing) = required.iter().find(|n| {
                !extensions
                    .iter()
                    .any(|x| CStr::from_ptr(x.extension_name.as_ptr()) == *n)
            }) {
                rejected.push(format!("{name}: missing {}", missing.to_string_lossy()));
                continue;
            }
            let families = self
                .instance
                .get_physical_device_queue_family_properties(physical);
            let Some(family) = families
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                rejected.push(format!("{name}: no compute queue"));
                continue;
            };
            chosen = Some((physical, props, family as u32, name));
            break;
        }
        let (physical, props, family, name) =
            chosen.ok_or_else(|| format!("no suitable Vulkan device ({})", rejected.join("; ")))?;
        self.physical = physical;
        self.neon_threads = if !self.wide {
            match tuning_option("SMOOTH_NEON", c"debug.smooth.neon") {
                Some(b'1') => 1,
                Some(b'2') => 2,
                None => usize::MAX,
                _ => 0,
            }
        } else {
            0
        };
        self.ahead = match tuning_option("SMOOTH_AHEAD", c"debug.smooth.ahead") {
            None => PrepareAhead::FullHd,
            Some(b'1') => PrepareAhead::Future,
            Some(b'2') => PrepareAhead::Current,
            _ => PrepareAhead::Off,
        };
        self.prepack = name == "Adreno (TM) 840"
            && tuning_option("SMOOTH_PREPACK", c"debug.smooth.prepack") != Some(b'0');
        self.family = family;

        let limits = props.limits;
        let largest = width.max(height);
        if largest > limits.max_image_dimension2_d as usize {
            return Err(format!(
                "{width}x{height} exceeds {name} maxImageDimension2D {}",
                limits.max_image_dimension2_d
            ));
        }
        if width.div_ceil(LOCAL) > limits.max_compute_work_group_count[0] as usize
            || height.div_ceil(LOCAL) > limits.max_compute_work_group_count[1] as usize
        {
            return Err(format!(
                "{width}x{height} exceeds maxComputeWorkGroupCount {:?}",
                limits.max_compute_work_group_count
            ));
        }
        if limits.max_push_constants_size < PUSH_SIZE {
            return Err(format!(
                "maxPushConstantsSize {} < {PUSH_SIZE}",
                limits.max_push_constants_size
            ));
        }

        // Internal images: optimal-tiling RGBA8 must be sampled (linear),
        // storage and clear-able.
        let features = self
            .instance
            .get_physical_device_format_properties(physical, FORMAT)
            .optimal_tiling_features;
        let need = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_DST;
        if !features.contains(need) {
            return Err(format!(
                "R8G8B8A8_UNORM optimal features {features:?} lack {need:?}"
            ));
        }
        let internal = self
            .instance
            .get_physical_device_image_format_properties(
                physical,
                FORMAT,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                INTERNAL_USAGE,
                vk::ImageCreateFlags::empty(),
            )
            .map_err(|e| {
                vkerr(
                    &format!("internal image format usage {INTERNAL_USAGE:?}"),
                    e,
                )
            })?;
        if (internal.max_extent.width as usize) < width
            || (internal.max_extent.height as usize) < height
        {
            return Err(format!(
                "internal image max extent {:?} below {width}x{height}",
                internal.max_extent
            ));
        }

        // Shared images: ask the driver which AHB usage this Vulkan usage
        // needs BEFORE any allocation, and keep every returned bit.
        let mut external_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(FORMAT)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(SHARED_USAGE)
            .push_next(&mut external_info);
        let mut external_props = vk::ExternalImageFormatProperties::default();
        let mut ahb_usage = vk::AndroidHardwareBufferUsageANDROID::default();
        let mut image_props = vk::ImageFormatProperties2::default()
            .push_next(&mut external_props)
            .push_next(&mut ahb_usage);
        self.instance
            .get_physical_device_image_format_properties2(physical, &info, &mut image_props)
            .map_err(|e| vkerr(&format!("AHB image format usage {SHARED_USAGE:?}"), e))?;
        let shared_limits = image_props.image_format_properties;
        let memory_features = external_props
            .external_memory_properties
            .external_memory_features;
        let compatible = external_props
            .external_memory_properties
            .compatible_handle_types;
        let queried = ahb_usage.android_hardware_buffer_usage;
        if !memory_features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
            return Err(format!(
                "AHB RGBA8 usage {SHARED_USAGE:?} not importable (features {memory_features:?})"
            ));
        }
        if !compatible.contains(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID)
        {
            return Err(format!("AHB handle type incompatible ({compatible:?})"));
        }
        if (shared_limits.max_extent.width as usize) < width
            || (shared_limits.max_extent.height as usize) < height
        {
            return Err(format!(
                "AHB image max extent {:?} below {width}x{height}",
                shared_limits.max_extent
            ));
        }
        self.ahb_usage = queried | AHB_USAGE_GPU_SAMPLED_IMAGE | AHB_USAGE_GPU_COLOR_OUTPUT;
        self.memory = self
            .instance
            .get_physical_device_memory_properties(physical);

        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let mut names: Vec<*const c_char> = required.iter().map(|n| n.as_ptr()).collect();
        // Presentation (optional): the swapchain extension needs the surface
        // instance extensions; display timing is optional on top.
        let device_extensions = self
            .instance
            .enumerate_device_extension_properties(physical)
            .map_err(|e| vkerr("vkEnumerateDeviceExtensionProperties", e))?;
        let has = |name: &CStr| {
            device_extensions
                .iter()
                .any(|x| CStr::from_ptr(x.extension_name.as_ptr()) == name)
        };
        let swapchain = self.surface_ext.is_some() && has(ash::khr::swapchain::NAME);
        let timing = swapchain && has(ash::google::display_timing::NAME);
        if swapchain {
            names.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if timing {
            names.push(ash::google::display_timing::NAME.as_ptr());
        }
        // HDR output metadata: optional on top of the swapchain.
        let hdr_metadata = swapchain && has(ash::ext::hdr_metadata::NAME);
        if hdr_metadata {
            names.push(ash::ext::hdr_metadata::NAME.as_ptr());
        }
        let dma_buf = std::env::var(NPU_ZERO_COPY_ENV).as_deref() != Ok("0")
            && has(ash::khr::external_memory_fd::NAME)
            && has(ash::ext::external_memory_dma_buf::NAME);
        if dma_buf {
            names.push(ash::khr::external_memory_fd::NAME.as_ptr());
            names.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }
        // Decoder input needs Y'CbCr conversion; enabling it changes no other work.
        let mut supported = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default();
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported);
        self.instance
            .get_physical_device_features2(physical, &mut all);
        // The HDR present pass writes rgb10_a2; enabling it changes no other work.
        self.extended_formats =
            swapchain && all.features.shader_storage_image_extended_formats == vk::TRUE;
        self.ycbcr = supported.sampler_ycbcr_conversion == vk::TRUE;
        let mut ycbcr = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()
            .sampler_ycbcr_conversion(self.ycbcr);
        let features = vk::PhysicalDeviceFeatures::default()
            .shader_storage_image_extended_formats(self.extended_formats);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names)
            .push_next(&mut ycbcr);
        if self.extended_formats {
            info = info.enabled_features(&features);
        }
        let device = self
            .instance
            .create_device(physical, &info, None)
            .map_err(|e| vkerr("vkCreateDevice", e))?;
        self.queue = device.get_device_queue(family, 0);
        self.ahb_ext = Some(
            ash::android::external_memory_android_hardware_buffer::Device::new(
                &self.instance,
                &device,
            ),
        );
        if swapchain {
            self.swapchain_ext = Some(ash::khr::swapchain::Device::new(&self.instance, &device));
        }
        if timing {
            self.display_timing = Some(ash::google::display_timing::Device::new(
                &self.instance,
                &device,
            ));
        }
        if hdr_metadata {
            self.hdr_metadata = Some(ash::ext::hdr_metadata::Device::new(&self.instance, &device));
        }
        if dma_buf {
            self.fd_ext = Some(ash::khr::external_memory_fd::Device::new(
                &self.instance,
                &device,
            ));
        }
        self.device = Some(device.clone());
        let d = &device;

        for (filter, slot) in [
            (vk::Filter::LINEAR, &mut self.linear),
            (vk::Filter::NEAREST, &mut self.nearest),
        ] {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .min_lod(0.0)
                .max_lod(0.0);
            *slot = d
                .create_sampler(&info, None)
                .map_err(|e| vkerr("vkCreateSampler", e))?;
        }

        // Fixed layout: bindings 0..7 combined samplers, 8 rgba8 storage output.
        let bindings: [vk::DescriptorSetLayoutBinding; SAMPLERS + 1] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(if i < OUTPUT_BINDING {
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                } else {
                    vk::DescriptorType::STORAGE_IMAGE
                })
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        self.set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|e| vkerr("vkCreateDescriptorSetLayout", e))?;
        let set_layouts = [self.set_layout];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(PUSH_SIZE)];
        self.pipeline_layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&ranges),
                None,
            )
            .map_err(|e| vkerr("vkCreatePipelineLayout", e))?;

        for (index, &(label, spirv)) in SPIRV.iter().enumerate() {
            if index == FINE {
                if let Some((variant, bytes)) = fine_variant(&name) {
                    match self.create_pipeline(variant, bytes) {
                        Ok(pipeline) => {
                            self.pipelines[index] = pipeline;
                            neural::log(&format!("Vulkan fine search: {variant} on {name}"));
                            continue;
                        }
                        Err(error) => neural::log(&format!(
                            "Vulkan fine search: {variant} failed on {name}: {error}. Using {label}"
                        )),
                    }
                }
            }
            let (label, spirv) = match (index, quality) {
                (COARSE, SearchQuality::Wide) => COARSE_WIDE_SPIRV,
                _ => (label, spirv),
            };
            self.pipelines[index] = self.create_pipeline(label, spirv)?;
        }

        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_SETS * SAMPLERS as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(MAX_SETS),
        ];
        self.descriptor_pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_SETS)
                    .pool_sizes(&sizes),
                None,
            )
            .map_err(|e| vkerr("vkCreateDescriptorPool", e))?;
        self.command_pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .map_err(|e| vkerr("vkCreateCommandPool", e))?;
        self.command = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(|e| vkerr("vkAllocateCommandBuffers", e))?[0];
        self.fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| vkerr("vkCreateFence", e))?;
        Ok(())
    }

    fn device(&self) -> Result<&ash::Device, String> {
        self.device
            .as_ref()
            .ok_or_else(|| "Vulkan device not created".to_owned())
    }

    /// The caller owns the result.
    unsafe fn create_pipeline(&self, label: &str, spirv: &[u8]) -> Result<vk::Pipeline, String> {
        self.create_pipeline_on(self.pipeline_layout, label, spirv)
    }

    unsafe fn create_pipeline_on(
        &self,
        layout: vk::PipelineLayout,
        label: &str,
        spirv: &[u8],
    ) -> Result<vk::Pipeline, String> {
        let d = self.device()?;
        // read_spv copies into u32 words, so include_bytes! alignment is irrelevant.
        let words = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
            .map_err(|e| format!("{label} SPIR-V invalid: {e}"))?;
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| vkerr(&format!("{label}: vkCreateShaderModule"), e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        d.destroy_shader_module(module, None);
        match result {
            Ok(pipelines) => Ok(pipelines[0]),
            Err((pipelines, e)) => {
                for pipeline in pipelines {
                    d.destroy_pipeline(pipeline, None);
                }
                Err(vkerr(&format!("{label}: vkCreateComputePipelines"), e))
            }
        }
    }

    unsafe fn create_host_buffer(
        &self,
        size: usize,
        usage: vk::BufferUsageFlags,
        stage: &str,
    ) -> Result<HostBuf, String> {
        self.create_host_buffer_with(size, usage, false, stage)
    }

    /// [`Core::create_host_buffer`]; `cached` first tries a HOST_CACHED type
    /// (coherent, then not), for memory the host reads.
    unsafe fn create_host_buffer_with(
        &self,
        size: usize,
        usage: vk::BufferUsageFlags,
        cached: bool,
        stage: &str,
    ) -> Result<HostBuf, String> {
        let d = self.device()?;
        let mut buf = HostBuf::null();
        let result = (|| -> Result<(), String> {
            buf.buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size as u64)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(|e| vkerr(&format!("{stage} {size} bytes: vkCreateBuffer"), e))?;
            let req = d.get_buffer_memory_requirements(buf.buffer);
            let count = self.memory.memory_type_count.min(32);
            let find = |want: vk::MemoryPropertyFlags| {
                (0..count).find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && self.memory.memory_types[i as usize]
                            .property_flags
                            .contains(want)
                })
            };
            let coherent =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let host_cached =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED;
            let cached_type = if cached {
                find(host_cached | vk::MemoryPropertyFlags::HOST_COHERENT)
                    .map(|ty| (ty, true))
                    .or_else(|| find(host_cached).map(|ty| (ty, false)))
            } else {
                None
            };
            let (ty, is_coherent) =
                match cached_type.or_else(|| find(coherent).map(|ty| (ty, true))) {
                    Some(found) => found,
                    None => (
                        find(vk::MemoryPropertyFlags::HOST_VISIBLE).ok_or_else(|| {
                            format!(
                                "{stage}: no host-visible memory type in 0x{:x}",
                                req.memory_type_bits
                            )
                        })?,
                        false,
                    ),
                };
            buf.coherent = is_coherent;
            buf.flags = self.memory.memory_types[ty as usize].property_flags;
            buf.memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .map_err(|e| vkerr(&format!("{stage} {size} bytes: vkAllocateMemory"), e))?;
            d.bind_buffer_memory(buf.buffer, buf.memory, 0)
                .map_err(|e| vkerr(&format!("{stage}: vkBindBufferMemory"), e))?;
            buf.ptr = d
                .map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(|e| vkerr(&format!("{stage}: vkMapMemory"), e))?
                .cast();
            buf.size = size;
            Ok(())
        })();
        if let Err(e) = result {
            buf.destroy(d);
            return Err(e);
        }
        Ok(buf)
    }

    /// NPU zero copy ([`NPU_ZERO_COPY_ENV`]): imports an rpcmem block so the HTP
    /// can use the same memory once QNN registered it. The CPU uses the block's
    /// own mapping.
    unsafe fn create_rpc_buffer(
        &self,
        size: usize,
        usage: vk::BufferUsageFlags,
        stage: &str,
    ) -> Result<HostBuf, String> {
        const DMA_BUF: vk::ExternalMemoryHandleTypeFlags =
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let d = self.device()?;
        let fd_ext = self
            .fd_ext
            .as_ref()
            .ok_or("dma_buf import extensions not enabled")?;
        let mut props = vk::ExternalBufferProperties::default();
        self.instance
            .get_physical_device_external_buffer_properties(
                self.physical,
                &vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(usage)
                    .handle_type(DMA_BUF),
                &mut props,
            );
        let features = props.external_memory_properties.external_memory_features;
        if !features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
            return Err(format!(
                "{stage}: dma_buf buffers not importable (features {features:?})"
            ));
        }
        let mut buf = HostBuf::null();
        let result = (|| -> Result<(), String> {
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(DMA_BUF);
            buf.buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size as u64)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .push_next(&mut external),
                    None,
                )
                .map_err(|e| {
                    vkerr(
                        &format!("{stage} {size} bytes: vkCreateBuffer (dma_buf)"),
                        e,
                    )
                })?;
            let req = d.get_buffer_memory_requirements(buf.buffer);
            let block = rpcmem::Block::alloc((req.size as usize).max(size), stage)?;
            let fd = block.fd();
            let (ptr, total) = (block.ptr(), block.size());
            buf.rpc = Some(block);
            let mut fd_props = vk::MemoryFdPropertiesKHR::default();
            fd_ext
                .get_memory_fd_properties(DMA_BUF, fd, &mut fd_props)
                .map_err(|e| vkerr(&format!("{stage}: vkGetMemoryFdPropertiesKHR"), e))?;
            let bits = req.memory_type_bits & fd_props.memory_type_bits;
            let count = self.memory.memory_type_count.min(32);
            let find = |want: vk::MemoryPropertyFlags| {
                (0..count).find(|&i| {
                    bits & (1 << i) != 0
                        && self.memory.memory_types[i as usize]
                            .property_flags
                            .contains(want)
                })
            };
            let visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
            let (ty, coherent) = match find(visible | vk::MemoryPropertyFlags::HOST_COHERENT) {
                Some(ty) => (ty, true),
                None => (
                    find(visible).ok_or_else(|| {
                        format!(
                            "{stage}: no host-visible type in buffer 0x{:x} & dma_buf 0x{:x}",
                            req.memory_type_bits, fd_props.memory_type_bits
                        )
                    })?,
                    false,
                ),
            };
            buf.coherent = coherent;
            buf.flags = self.memory.memory_types[ty as usize].property_flags;
            // The import owns the duplicate; the block keeps its own fd.
            let import_fd = libc_dup(fd);
            if import_fd < 0 {
                return Err(format!(
                    "{stage}: dup of the rpcmem fd failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(DMA_BUF)
                .fd(import_fd);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buf.buffer);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty)
                .push_next(&mut import);
            if features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY) {
                info = info.push_next(&mut dedicated);
            }
            buf.memory = match d.allocate_memory(&info, None) {
                Ok(memory) => memory,
                Err(e) => {
                    // A failed import does not take the fd.
                    libc_close(import_fd);
                    return Err(vkerr(
                        &format!("{stage} {total} bytes: vkAllocateMemory (dma_buf import)"),
                        e,
                    ));
                }
            };
            d.bind_buffer_memory(buf.buffer, buf.memory, 0)
                .map_err(|e| vkerr(&format!("{stage}: vkBindBufferMemory (dma_buf)"), e))?;
            buf.ptr = ptr;
            buf.size = size;
            Ok(())
        })();
        if let Err(e) = result {
            buf.destroy(d);
            return Err(e);
        }
        Ok(buf)
    }

    fn ahb_ext(
        &self,
    ) -> Result<&ash::android::external_memory_android_hardware_buffer::Device, String> {
        self.ahb_ext
            .as_ref()
            .ok_or_else(|| "AHB extension not loaded".to_owned())
    }

    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        let count = self.memory.memory_type_count.min(32);
        let allowed = |i: u32| bits & (1 << i) != 0;
        (0..count)
            .find(|&i| {
                allowed(i)
                    && self.memory.memory_types[i as usize]
                        .property_flags
                        .contains(want)
            })
            .or_else(|| (0..count).find(|&i| allowed(i)))
    }

    unsafe fn create_view(&self, image: vk::Image, stage: &str) -> Result<vk::ImageView, String> {
        self.create_view_format(image, FORMAT, stage)
    }

    unsafe fn create_view_format(
        &self,
        image: vk::Image,
        format: vk::Format,
        stage: &str,
    ) -> Result<vk::ImageView, String> {
        let range = color_range();
        self.device()?
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range),
                None,
            )
            .map_err(|e| vkerr(&format!("{stage}: vkCreateImageView"), e))
    }

    /// Device-local RGBA8 image (layout UNDEFINED until [`Core::init_images`]).
    unsafe fn create_image(&self, size: (usize, usize), stage: &str) -> Result<Img, String> {
        self.create_image_with(size, INTERNAL_USAGE, stage)
    }

    unsafe fn create_image_with(
        &self,
        size: (usize, usize),
        usage: vk::ImageUsageFlags,
        stage: &str,
    ) -> Result<Img, String> {
        let d = self.device()?;
        let mut img = Img::default();
        let result = (|| -> Result<(), String> {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(FORMAT)
                .extent(vk::Extent3D {
                    width: size.0 as u32,
                    height: size.1 as u32,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            img.image = d
                .create_image(&info, None)
                .map_err(|e| vkerr(&format!("{stage} {}x{}: vkCreateImage", size.0, size.1), e))?;
            let req = d.get_image_memory_requirements(img.image);
            let ty = self
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .ok_or_else(|| {
                    format!("{stage}: no memory type in 0x{:x}", req.memory_type_bits)
                })?;
            img.memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .map_err(|e| {
                    vkerr(
                        &format!("{stage} {}x{}: vkAllocateMemory", size.0, size.1),
                        e,
                    )
                })?;
            d.bind_image_memory(img.image, img.memory, 0)
                .map_err(|e| vkerr(&format!("{stage}: vkBindImageMemory"), e))?;
            img.view = self.create_view(img.image, stage)?;
            Ok(())
        })();
        if let Err(e) = result {
            img.destroy(d);
            return Err(e);
        }
        Ok(img)
    }

    fn require_alive(&self) -> Result<(), String> {
        if self.lost.get() {
            return Err(
                "Vulkan engine lost after a fence timeout or device loss; recreate it".into(),
            );
        }
        Ok(())
    }

    /// Starts recording. The fence is unsignalled and no submission is
    /// pending (every submission was waited for), so the pool and command
    /// buffer can be reset.
    unsafe fn begin(&self, stage: &str) -> Result<(), String> {
        self.require_alive()?;
        let d = self.device()?;
        d.reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty())
            .map_err(|e| vkerr(&format!("{stage}: vkResetDescriptorPool"), e))?;
        d.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())
            .map_err(|e| vkerr(&format!("{stage}: vkResetCommandBuffer"), e))?;
        d.begin_command_buffer(
            self.command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(|e| vkerr(&format!("{stage}: vkBeginCommandBuffer"), e))?;
        if let Some(t) = &self.timing {
            t.start(d, self.command);
        }
        // Earlier submissions' device writes (fence-waited) become visible here.
        self.memory_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_WRITE,
        );
        Ok(())
    }

    unsafe fn memory_barrier(
        &self,
        src_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_stage: vk::PipelineStageFlags,
        dst_access: vk::AccessFlags,
    ) {
        if let Some(d) = &self.device {
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)];
            d.cmd_pipeline_barrier(
                self.command,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Shared images move between Vulkan and the foreign queue family in layout
    /// GENERAL on both sides, the protocol every shared image uses.
    unsafe fn ownership(&self, images: &[vk::Image], acquire: bool) {
        let Some(d) = &self.device else { return };
        let barriers: Vec<_> = images
            .iter()
            .map(|&image| {
                let barrier = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image)
                    .subresource_range(color_range());
                if acquire {
                    barrier
                        .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .dst_queue_family_index(self.family)
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        )
                } else {
                    barrier
                        .src_queue_family_index(self.family)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::empty())
                }
            })
            .collect();
        let (src, dst) = if acquire {
            (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            )
        } else {
            (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            )
        };
        d.cmd_pipeline_barrier(
            self.command,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
    }

    /// NPU zero-copy buffers change queue family like shared images, because the
    /// HTP reads and writes them between submissions.
    unsafe fn buffer_ownership(
        &self,
        buffers: &[vk::Buffer],
        acquire: bool,
        access: vk::AccessFlags,
    ) {
        let Some(d) = &self.device else { return };
        if buffers.is_empty() {
            return;
        }
        let barriers: Vec<_> = buffers
            .iter()
            .map(|&buffer| {
                let barrier = vk::BufferMemoryBarrier::default()
                    .buffer(buffer)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                if acquire {
                    barrier
                        .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .dst_queue_family_index(self.family)
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(access)
                } else {
                    barrier
                        .src_queue_family_index(self.family)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .src_access_mask(access)
                        .dst_access_mask(vk::AccessFlags::empty())
                }
            })
            .collect();
        let (src, dst) = if acquire {
            (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            )
        } else {
            (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            )
        };
        d.cmd_pipeline_barrier(
            self.command,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[],
            &barriers,
            &[],
        );
    }

    /// Copies one shared image into another in one waited submission (Vulkan-only
    /// output); both rest released to FOREIGN afterwards.
    unsafe fn copy_shared(
        &self,
        src: vk::Image,
        dst: vk::Image,
        width: u32,
        height: u32,
        stage: &str,
    ) -> Result<(), String> {
        self.begin(stage)?;
        let d = self.device()?;
        let barrier = |image, from, to, src_access, dst_access| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(color_range())
                .src_queue_family_index(from)
                .dst_queue_family_index(to)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
        };
        let (foreign, own, none) = (
            vk::QUEUE_FAMILY_FOREIGN_EXT,
            self.family,
            vk::AccessFlags::empty(),
        );
        let acquire = [
            barrier(src, foreign, own, none, vk::AccessFlags::TRANSFER_READ),
            barrier(dst, foreign, own, none, vk::AccessFlags::TRANSFER_WRITE),
        ];
        d.cmd_pipeline_barrier(
            self.command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &acquire,
        );
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let region = vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(layers)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        d.cmd_copy_image(
            self.command,
            src,
            vk::ImageLayout::GENERAL,
            dst,
            vk::ImageLayout::GENERAL,
            &[region],
        );
        let release = [
            barrier(src, own, foreign, none, none),
            barrier(dst, own, foreign, vk::AccessFlags::TRANSFER_WRITE, none),
        ];
        d.cmd_pipeline_barrier(
            self.command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &release,
        );
        self.submit_wait(stage)
    }

    /// First use: internal images UNDEFINED -> GENERAL and cleared to zero;
    /// shared images UNDEFINED -> GENERAL, then released to FOREIGN (their
    /// resting state). Must be recorded between [`begin`] and [`submit_wait`].
    unsafe fn init_images(&self, internal: &[vk::Image], shared: &[vk::Image]) {
        let Some(d) = &self.device else { return };
        let transition = |image: vk::Image, dst_access: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(dst_access)
                .image(image)
                .subresource_range(color_range())
        };
        let mut barriers: Vec<_> = internal
            .iter()
            .map(|&image| transition(image, vk::AccessFlags::TRANSFER_WRITE))
            .collect();
        barriers.extend(
            shared
                .iter()
                .map(|&image| transition(image, vk::AccessFlags::empty())),
        );
        d.cmd_pipeline_barrier(
            self.command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
        let zero = vk::ClearColorValue { float32: [0.0; 4] };
        for &image in internal {
            d.cmd_clear_color_image(
                self.command,
                image,
                vk::ImageLayout::GENERAL,
                &zero,
                &[color_range()],
            );
        }
        self.memory_barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        );
        if !shared.is_empty() {
            let release: Vec<_> = shared
                .iter()
                .map(|&image| {
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(self.family)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::empty())
                        .image(image)
                        .subresource_range(color_range())
                })
                .collect();
            d.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &release,
            );
        }
    }

    /// Every pass ends in a global barrier, so passes need no finer tracking.
    /// Unused sampler bindings get the 1x1 `dummy` image.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch(
        &self,
        pipeline: usize,
        inputs: &[Input],
        dummy: vk::ImageView,
        output: vk::ImageView,
        size: (usize, usize),
        push: &Push,
        stage: &str,
    ) -> Result<(), String> {
        if inputs.len() > 4 || pipeline >= PIPELINES {
            return Err(format!("{stage}: internal pass binding mismatch"));
        }
        self.dispatch_pipeline(
            self.pipelines[pipeline],
            inputs,
            dummy,
            output,
            size,
            push,
            stage,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch_pipeline(
        &self,
        pipeline: vk::Pipeline,
        inputs: &[Input],
        dummy: vk::ImageView,
        output: vk::ImageView,
        size: (usize, usize),
        push: &Push,
        stage: &str,
    ) -> Result<(), String> {
        if inputs.len() > SAMPLERS || pipeline == vk::Pipeline::null() {
            return Err(format!("{stage}: internal pass binding mismatch"));
        }
        let d = self.device()?;
        let layouts = [self.set_layout];
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&layouts),
            )
            .map_err(|e| vkerr(&format!("{stage}: vkAllocateDescriptorSets"), e))?[0];
        let infos: [vk::DescriptorImageInfo; SAMPLERS + 1] = std::array::from_fn(|i| {
            if i < OUTPUT_BINDING {
                let input = inputs.get(i).copied().unwrap_or(Input {
                    view: dummy,
                    linear: false,
                });
                vk::DescriptorImageInfo::default()
                    .sampler(if input.linear {
                        self.linear
                    } else {
                        self.nearest
                    })
                    .image_view(input.view)
                    .image_layout(vk::ImageLayout::GENERAL)
            } else {
                vk::DescriptorImageInfo::default()
                    .image_view(output)
                    .image_layout(vk::ImageLayout::GENERAL)
            }
        });
        let writes: [vk::WriteDescriptorSet; SAMPLERS + 1] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(if i < OUTPUT_BINDING {
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                } else {
                    vk::DescriptorType::STORAGE_IMAGE
                })
                .image_info(slice::from_ref(&infos[i]))
        });
        d.update_descriptor_sets(&writes, &[]);
        d.cmd_bind_pipeline(self.command, vk::PipelineBindPoint::COMPUTE, pipeline);
        d.cmd_bind_descriptor_sets(
            self.command,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline_layout,
            0,
            &[set],
            &[],
        );
        d.cmd_push_constants(
            self.command,
            self.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            push.bytes(),
        );
        d.cmd_dispatch(
            self.command,
            size.0.div_ceil(LOCAL) as u32,
            size.1.div_ceil(LOCAL) as u32,
            1,
        );
        self.memory_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        );
        if let Some(t) = &self.timing {
            t.mark(d, self.command, &format!("{stage} {}x{}", size.0, size.1));
        }
        Ok(())
    }

    unsafe fn submit_wait(&self, stage: &str) -> Result<(), String> {
        let d = self.device()?;
        if let Some(t) = &self.timing {
            t.mark(d, self.command, "(after last dispatch: copies, ownership)");
        }
        d.end_command_buffer(self.command)
            .map_err(|e| vkerr(&format!("{stage}: vkEndCommandBuffer"), e))?;
        let commands = [self.command];
        let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
        if let Err(e) = d.queue_submit(self.queue, &submits, self.fence) {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.lost.set(true);
            }
            return Err(vkerr(&format!("{stage}: vkQueueSubmit"), e));
        }
        let fence_start = Instant::now();
        if let Err(e) = d.wait_for_fences(&[self.fence], true, FENCE_TIMEOUT_NS) {
            // The work may still be running: nothing may be reused or reset.
            self.lost.set(true);
            return Err(vkerr(
                &format!(
                    "{stage}: vkWaitForFences ({} ms bound)",
                    FENCE_TIMEOUT_NS / 1_000_000
                ),
                e,
            ));
        }
        let waited = fence_start.elapsed().as_micros() as u64;
        ENGINE_FENCE_US.fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
        ENGINE_FENCE_MAX_US.fetch_max(waited, std::sync::atomic::Ordering::Relaxed);
        ENGINE_FENCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Err(e) = d.reset_fences(&[self.fence]) {
            self.lost.set(true);
            return Err(vkerr(&format!("{stage}: vkResetFences"), e));
        }
        if let Some(t) = &self.timing {
            t.collect(d, stage);
        }
        Ok(())
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        // A timed-out submission may still reference every resource and the
        // loader. Quarantine until process exit instead of an unbounded wait
        // or freeing memory still used by the GPU.
        if self.lost.get() {
            if let Some(entry) = self._entry.take() {
                mem::forget(entry);
            }
            return;
        }
        // SAFETY: own objects; the device is idled first (images were
        // destroyed by the engine before this runs). Null handles are ignored.
        unsafe {
            if let Some(d) = self.device.take() {
                let _ = d.device_wait_idle();
                if let Some(t) = self.timing.take() {
                    t.report();
                    d.destroy_query_pool(t.pool, None);
                }
                d.destroy_fence(self.fence, None);
                d.destroy_command_pool(self.command_pool, None);
                d.destroy_descriptor_pool(self.descriptor_pool, None);
                for &pipeline in &self.pipelines {
                    d.destroy_pipeline(pipeline, None);
                }
                d.destroy_pipeline_layout(self.pipeline_layout, None);
                d.destroy_descriptor_set_layout(self.set_layout, None);
                d.destroy_sampler(self.linear, None);
                d.destroy_sampler(self.nearest, None);
                d.destroy_device(None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

/// Allocates an AHB with the queried usage, imports it into Vulkan (dedicated
/// memory) and GLES (EGLImage texture, NEAREST/CLAMP). Must run inside a
/// [`StateGuard`] on the owning context. Cleans up on every error.
unsafe fn create_shared(
    core: &Core,
    ahb: &AhbApi,
    egl: Option<&EglApi>,
    width: usize,
    height: usize,
    stage: &str,
    adopt: Option<u32>,
) -> Result<Shared, String> {
    create_shared_format(core, ahb, egl, width, height, stage, adopt, false)
}

/// [`create_shared`]; `wide` (HDR output display images, Vulkan only) makes it
/// R16G16B16A16_SFLOAT instead of R8G8B8A8_UNORM.
#[allow(clippy::too_many_arguments)]
unsafe fn create_shared_format(
    core: &Core,
    ahb: &AhbApi,
    egl: Option<&EglApi>,
    width: usize,
    height: usize,
    stage: &str,
    adopt: Option<u32>,
    wide: bool,
) -> Result<Shared, String> {
    let d = core.device()?;
    let mut s = Shared::null();
    let (ahb_format, format) = if wide {
        (AHB_FORMAT_R16G16B16A16_FLOAT, WIDE_FORMAT)
    } else {
        (AHB_FORMAT_R8G8B8A8_UNORM, FORMAT)
    };
    let result = (|| -> Result<(), String> {
        let (w, h) = (width as u32, height as u32);
        let desc = AhbDesc {
            width: w,
            height: h,
            layers: 1,
            format: ahb_format,
            usage: core.ahb_usage,
            ..AhbDesc::default()
        };
        if let Some(is_supported) = ahb.is_supported {
            if is_supported(&desc) != 1 {
                return Err(format!(
                    "{stage}: AHardwareBuffer_isSupported rejected {desc:?}"
                ));
            }
        }
        let mut raw = ptr::null_mut();
        let rc = (ahb.allocate)(&desc, &mut raw);
        if rc != 0 || raw.is_null() {
            return Err(format!(
                "{stage}: AHardwareBuffer_allocate({desc:?}) = {rc}"
            ));
        }
        s.ahb = raw;
        let mut observed = AhbDesc::default();
        (ahb.describe)(raw, &mut observed);
        if observed.width != w
            || observed.height != h
            || observed.layers != 1
            || observed.format != ahb_format
            || observed.usage & core.ahb_usage != core.ahb_usage
        {
            return Err(format!(
                "{stage}: AHB described as {observed:?}, requested {desc:?}"
            ));
        }

        let mut format_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut props =
            vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut format_props);
        core.ahb_ext()?
            .get_android_hardware_buffer_properties(raw, &mut props)
            .map_err(|e| {
                vkerr(
                    &format!("{stage}: vkGetAndroidHardwareBufferPropertiesANDROID"),
                    e,
                )
            })?;
        let (allocation_size, memory_bits) = (props.allocation_size, props.memory_type_bits);
        if format_props.format != format {
            return Err(format!(
                "{stage}: AHB Vulkan format {:?}, need {format:?}",
                format_props.format
            ));
        }
        let need = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | vk::FormatFeatureFlags::STORAGE_IMAGE;
        if !format_props.format_features.contains(need) {
            return Err(format!(
                "{stage}: AHB format features {:?} lack {need:?}",
                format_props.format_features
            ));
        }
        if allocation_size == 0 || memory_bits == 0 {
            return Err(format!("{stage}: AHB memory properties empty (size {allocation_size}, bits 0x{memory_bits:x})"));
        }

        let mut external = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(SHARED_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external);
        s.image = d
            .create_image(&info, None)
            .map_err(|e| vkerr(&format!("{stage} {width}x{height}: vkCreateImage (AHB)"), e))?;
        let ty = core
            .memory_type(memory_bits, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| format!("{stage}: no memory type in AHB bits 0x{memory_bits:x}"))?;
        let mut import = vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(raw);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(s.image);
        s.memory = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(allocation_size)
                    .memory_type_index(ty)
                    .push_next(&mut import)
                    .push_next(&mut dedicated),
                None,
            )
            .map_err(|e| {
                vkerr(
                    &format!("{stage}: vkAllocateMemory (AHB import, {allocation_size} bytes)"),
                    e,
                )
            })?;
        d.bind_image_memory(s.image, s.memory, 0)
            .map_err(|e| vkerr(&format!("{stage}: vkBindImageMemory (AHB)"), e))?;
        s.view = core.create_view_format(s.image, format, stage)?;

        // Vulkan-only engine (no GL context): no EGLImage, no texture.
        let Some(egl) = egl else { return Ok(()) };
        if wide {
            return Err(format!("{stage}: RGBA16F shared images are Vulkan only"));
        }
        let client = (egl.native_client)(raw);
        if client.is_null() {
            return Err(format!(
                "{stage}: eglGetNativeClientBufferANDROID null (EGL 0x{:04X})",
                eglGetError()
            ));
        }
        let attributes = [EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE];
        s.egl_image = (egl.create)(
            egl.display,
            ptr::null_mut(),
            EGL_NATIVE_BUFFER_ANDROID,
            client,
            attributes.as_ptr(),
        );
        if s.egl_image.is_null() {
            return Err(format!(
                "{stage}: eglCreateImageKHR failed (EGL 0x{:04X})",
                eglGetError()
            ));
        }
        let error = eglGetError();
        if error != EGL_SUCCESS {
            return Err(format!(
                "{stage}: eglCreateImageKHR EGL error 0x{error:04X}"
            ));
        }
        gl::glActiveTexture(gl::TEXTURE0);
        if let Some(texture) = adopt {
            // The caller's texture keeps its name and sampling parameters; only
            // its storage becomes the AHB.
            s.texture = texture;
            s.borrowed = true;
            gl::glBindTexture(gl::TEXTURE_2D, texture);
            (egl.target)(gl::TEXTURE_2D, s.egl_image);
            return check(&format!("{stage}: bind AHB EGLImage to texture {texture}"));
        }
        gl::glGenTextures(1, &mut s.texture);
        gl::glBindTexture(gl::TEXTURE_2D, s.texture);
        (egl.target)(gl::TEXTURE_2D, s.egl_image);
        gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST);
        gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST);
        gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE);
        gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE);
        check(&format!("{stage}: bind AHB EGLImage texture"))
    })();
    if let Err(e) = result {
        s.destroy(Some(d), egl, ahb, true);
        return Err(e);
    }
    Ok(s)
}

// ---------------------------------------------------------------------------
// Engine

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrepareAhead {
    FullHd,
    Off,
    Future,
    Current,
}

impl PrepareAhead {
    // Use the visible decoder crop. UHD can share a 1080p processing target.
    fn for_source(self, width: u32, height: u32) -> Self {
        match (self, width, height) {
            (Self::FullHd, 1920, 1080) | (Self::FullHd, 1080, 1920) => Self::Current,
            (Self::FullHd, _, _) => Self::Off,
            _ => self,
        }
    }

    fn pyramid(self, lead: Option<u64>, needs_b: impl FnOnce() -> bool) -> bool {
        match (self, lead) {
            (Self::Future, Some(1..)) => true,
            (Self::Current, Some(0)) => needs_b(),
            _ => false,
        }
    }
}

// Before committing input B, B-1 is the pair it makes available.
// Never wait for another input to fill a batch.
fn input_lead(next_pair: u64, incoming: u64) -> Option<u64> {
    incoming.checked_sub(1)?.checked_sub(next_pair)
}

fn compare_motion(cpu: &[u8], gpu: &[u8]) -> (bool, bool) {
    (
        cpu == gpu,
        gpu.as_chunks::<4>()
            .0
            .iter()
            .any(|&p| p != [128, 0, 128, 0]),
    )
}

fn luma_usage(neon: bool, level: usize) -> vk::ImageUsageFlags {
    if neon && level + 1 == LEVELS {
        INTERNAL_USAGE | vk::ImageUsageFlags::TRANSFER_SRC
    } else {
        INTERNAL_USAGE
    }
}

struct Slot {
    // A queued Vulkan display output may still be reading this source.
    src: Rc<Shared>,
    luma: [Img; LEVELS],
    frame: Option<u64>,
    pyramid: bool,
}

/// Render stages timed by [`StageProfile`]. Stages nest (`Synthesize` holds
/// the others), so totals are not additive.
#[derive(Clone, Copy)]
enum Stage {
    Synthesize,
    NpuResize,
    Analysis,
    AnalysisCopyOut,
    Schedule,
    TakeHybrid,
    TakeLearned,
    HybridUpload,
    HybridSeeded,
    HybridOutput,
    LearnedWarp,
    VulkanPair,
    VulkanBwd,
    VulkanOutput,
    TakeBlend,
    BlendSubmit,
}
const STAGES: usize = 16;
const STAGE_NAMES: [&str; STAGES] = [
    "synthesize",
    "npu_resize_submit",
    "npu_analysis_submit",
    "npu_analysis_copy_out",
    "schedule_npu",
    "take_hybrid",
    "take_learned",
    "hybrid_upload_copy",
    "hybrid_seeded_submit",
    "hybrid_output_only",
    "learned_warp_submit",
    "vulkan_pair_submit",
    "vulkan_bwd_submit",
    "vulkan_output_submit",
    "take_blend",
    "blend_submit",
];

/// Per-stage wall-time totals: per second in the governor line, at teardown
/// with [`STAGE_PROFILE_ENV`].
struct StageProfile {
    on: bool,
    us: [Cell<u64>; STAGES],
    count: [Cell<u64>; STAGES],
    /// `us` at the start of the current governor window.
    window_start: [u64; STAGES],
}

impl StageProfile {
    fn from_env() -> Self {
        let on = std::env::var(STAGE_PROFILE_ENV).as_deref() == Ok("1");
        StageProfile {
            on,
            us: Default::default(),
            count: Default::default(),
            window_start: [0; STAGES],
        }
    }

    #[inline]
    fn start(&self) -> Option<Instant> {
        Some(Instant::now())
    }

    /// Milliseconds per stage since the last call (stages with time only),
    /// and the `synthesize` share of them. Starts the next window.
    fn window(&mut self) -> (String, f64) {
        let mut line = String::new();
        let mut synthesize_ms = 0.0;
        for (i, name) in STAGE_NAMES.iter().enumerate() {
            let us = self.us[i].get();
            let ms = us.saturating_sub(self.window_start[i]) as f64 / 1000.0;
            self.window_start[i] = us;
            if ms >= 0.05 {
                line.push_str(&format!(" {}={:.1}", name, ms));
            }
            if i == Stage::Synthesize as usize {
                synthesize_ms = ms;
            }
        }
        (line, synthesize_ms)
    }

    #[inline]
    fn end(&self, stage: Stage, start: Option<Instant>) {
        if let Some(start) = start {
            let i = stage as usize;
            self.us[i].set(self.us[i].get() + start.elapsed().as_micros() as u64);
            self.count[i].set(self.count[i].get() + 1);
        }
    }

    fn report(&self) -> Option<String> {
        if !self.on {
            return None;
        }
        let mut line = String::from("stage_profile");
        for (i, name) in STAGE_NAMES.iter().enumerate() {
            let (us, n) = (self.us[i].get(), self.count[i].get());
            line.push_str(&format!(" {}={}us/{}", name, us, n));
        }
        Some(line)
    }
}

/// Per-pair cost governor and its once-per-media-second log line.
/// Cost of a pair is the wall time of its outputs from `synthesize` to the end
/// of the copy out. A pair finishes when another pair's first output starts, so
/// a flag decision sees the debt up to the previous pair. Known limit: the budget
/// is the source interval at 1x speed, so faster playback is not governed.
struct Governor {
    /// [`GOVERNOR_ENV`] is not `0`: the state may degrade.
    on: bool,
    /// [`GOVERNOR_ENV`] is `force`: every pair is degraded.
    force: bool,
    /// Start of the current pair's first output, and the lateness debt.
    pair_started: Option<Instant>,
    debt_us: f64,
    /// Degraded: pairs since the calm reference, and the debt at it.
    calm: (u32, f64),
    /// Source frame interval in microseconds.
    budget_us: f64,
    /// Lower source frame of the pair being produced and its summed cost.
    pair: Option<u64>,
    pair_us: u64,
    /// `None` until the first pair finished.
    ewma_us: Option<f64>,
    /// Blend-mode pairs are demoted to plain hybrid while set.
    degraded: bool,
    /// Outputs of the current log window shown as a source by the generated
    /// level.
    window_repeats: u64,
    /// Finished pairs of the current log window (one media second of the
    /// source frame clock) and their largest cost.
    window_pairs: u64,
    window_max_us: u64,
    /// Summed cost of the window's finished pairs.
    window_us: u64,
    /// Counter snapshots at the window start: flagged, selected and
    /// governed pairs, worker executions.
    window_start: [u64; 4],
    /// Outputs of the current log window shown as a source because the
    /// governor is degraded without the NPU.
    window_governed_repeats: u64,
    /// Cost model ([`CostModel`]): generated outputs of the
    /// current pair so far, and the measured costs.
    pair_generated: u32,
    cost: CostModel,
    /// Generated outputs this engine has seen (the first few are warm-up).
    generated_seen: u32,
}

/// Generated outputs at engine start that the cost model ignores (pipeline
/// and allocation warm-up make the first pair much slower).
const COST_WARMUP_OUTPUTS: u32 = 4;
/// Generated outputs measured before a prediction is made.
const COST_MIN_SAMPLES: u32 = 8;
/// A lower-bound prediction is returned only above this share of the source
/// interval, the timeline's `LADDER_COST_MARGIN`: then it already rejects.
const COST_LOWER_BOUND_SHARE: f64 = 0.85;

/// Measured GPU-only synthesis cost: `first_us` is the cost of
/// the first generated output of a pair (the pair's analysis plus one warp),
/// `extra_us` of each further generated output of the same pair (a warp).
/// EWMAs with [`GOVERNOR_ALPHA`]. Kept per size and search in a process-wide
/// memory, so seeks, segment restarts and new streams start from what was
/// learned instead of from zero.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CostModel {
    first_us: Option<f64>,
    extra_us: Option<f64>,
    samples: u32,
}

impl CostModel {
    fn add(&mut self, first: bool, us: f64) {
        let slot = if first {
            &mut self.first_us
        } else {
            &mut self.extra_us
        };
        *slot = Some(match *slot {
            Some(e) => e + GOVERNOR_ALPHA * (us - e),
            None => us,
        });
        self.samples = self.samples.saturating_add(1);
    }
}

/// (width, height, wide search, analysis scale).
type CostKey = (usize, usize, bool, u8);

/// Process-wide cost memory, keyed by [`CostKey`].
static COST_MEMORY: std::sync::Mutex<Vec<(CostKey, CostModel)>> = std::sync::Mutex::new(Vec::new());

fn cost_memory_get(key: (usize, usize, bool, u8)) -> CostModel {
    COST_MEMORY
        .lock()
        .ok()
        .and_then(|m| m.iter().find(|e| e.0 == key).map(|e| e.1))
        .unwrap_or_default()
}

fn cost_memory_put(key: (usize, usize, bool, u8), model: CostModel) {
    if let Ok(mut m) = COST_MEMORY.lock() {
        match m.iter_mut().find(|e| e.0 == key) {
            Some(e) => e.1 = model,
            None => m.push((key, model)),
        }
    }
}

/// In the timeline crate, so the performance limit uses the same copy.
use smooth_timeline::limit::generated_per_pair;

/// Player GPU time of every engine in this process, in microseconds, and the
/// number of outputs. Read by the FPS overlay where the system GPU load is
/// unreadable. Relaxed counters: no lock in the render path.
/// Engine fence waits (diagnostics only), process-wide: microseconds blocked in
/// `Core::submit_wait` (synthesis, input conversion, copies; not the present), the slowest one, and
/// the waits. Read as deltas by the Vulkan frame path's window line.
pub static ENGINE_FENCE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ENGINE_FENCE_MAX_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ENGINE_FENCES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static PLAYER_GPU_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLAYER_GPU_OUTPUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn player_gpu_add(time: Duration, outputs: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    PLAYER_GPU_US.fetch_add(time.as_micros() as u64, Relaxed);
    PLAYER_GPU_OUTPUTS.fetch_add(outputs, Relaxed);
}

/// `(microseconds, outputs)` of [`PLAYER_GPU_US`] and [`PLAYER_GPU_OUTPUTS`].
pub fn player_gpu_totals() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        PLAYER_GPU_US.load(Relaxed),
        PLAYER_GPU_OUTPUTS.load(Relaxed),
    )
}

impl Governor {
    fn new(source_fps: f64) -> Self {
        let env = std::env::var(GOVERNOR_ENV);
        Governor {
            on: env.as_deref() != Ok("0"),
            force: env.as_deref() == Ok("force"),
            pair_started: None,
            debt_us: 0.0,
            calm: (0, 0.0),
            budget_us: 1_000_000.0 / source_fps,
            pair: None,
            pair_us: 0,
            ewma_us: None,
            degraded: false,
            window_repeats: 0,
            window_pairs: 0,
            window_max_us: 0,
            window_us: 0,
            window_start: [0; 4],
            window_governed_repeats: 0,
            pair_generated: 0,
            cost: CostModel::default(),
            generated_seen: 0,
        }
    }

    /// Returns the finished pair's media second when that pair closes the log window.
    fn begin_output(&mut self, pair: u64) -> Option<u64> {
        if self.pair == Some(pair) {
            return None;
        }
        let now = Instant::now();
        if let Some(started) = self.pair_started.replace(now) {
            let wall = now.duration_since(started).as_micros() as f64;
            self.debt_us = if wall > GOVERNOR_GAP * self.budget_us {
                0.0
            } else {
                (self.debt_us + wall - self.budget_us).max(0.0)
            };
        }
        if self.force {
            self.degraded = true;
        } else if self.on {
            if self.debt_us > self.calm.1 + GOVERNOR_CALM_GROWTH * self.budget_us {
                self.calm = (0, self.debt_us);
            } else {
                self.calm.0 += 1;
            }
            let calm = self.calm.0 >= GOVERNOR_CALM_PAIRS;
            let cheap = self
                .ewma_us
                .is_some_and(|e| e <= GOVERNOR_LEAVE * self.budget_us);
            if !self.degraded && self.debt_us > GOVERNOR_ENTER * self.budget_us {
                self.degraded = true;
                self.calm = (0, self.debt_us);
            } else if (!self.degraded && calm)
                || (self.degraded && (self.debt_us <= 0.0 || (calm && cheap)))
            {
                self.degraded = false;
                self.debt_us = 0.0;
                self.calm = (0, 0.0);
            }
        }
        self.pair_generated = 0;
        let prev = self.pair.replace(pair)?;
        let us = mem::take(&mut self.pair_us);
        let ewma = match self.ewma_us {
            Some(e) => e + GOVERNOR_ALPHA * (us as f64 - e),
            None => us as f64,
        };
        self.ewma_us = Some(ewma);
        self.window_pairs += 1;
        self.window_max_us = self.window_max_us.max(us);
        self.window_us += us;
        let second = (prev as f64 * self.budget_us / 1_000_000.0) as u64;
        let pair_second = (pair as f64 * self.budget_us / 1_000_000.0) as u64;
        (pair_second != second).then_some(second)
    }

    /// Only `generated` outputs feed the cost model, and only after the warm-up.
    /// Returns whether the model changed.
    fn add(&mut self, cost: Duration, generated: bool) -> bool {
        self.pair_us += cost.as_micros() as u64;
        if !generated {
            return false;
        }
        let first = self.pair_generated == 0;
        self.pair_generated += 1;
        self.generated_seen = self.generated_seen.saturating_add(1);
        if self.generated_seen <= COST_WARMUP_OUTPUTS {
            return false;
        }
        self.cost.add(first, cost.as_micros() as f64);
        true
    }

    fn state(&self) -> &'static str {
        match (self.on, self.degraded) {
            (false, _) => "off",
            (true, false) => "normal",
            (true, true) => "degraded",
        }
    }

    /// The window line. Starts the next window.
    fn window_line(
        &mut self,
        second: u64,
        counts: [u64; 4],
        level: u8,
        target_fps: f64,
        stages: (String, f64),
    ) -> String {
        let d = |i: usize| counts[i].saturating_sub(self.window_start[i]);
        let line = format!(
            "governor second={second} pairs={} flagged={} selected={} governed={} ewma_ms={:.1} max_pair_ms={:.1} \
             npu_executions={} state={} debt_ms={:.1} budget_ms={:.1} enter_ms={:.1} level={} target_fps={:.3} repeated={} governed_repeats={} \
             pairs_ms={:.1} outside_synthesize_ms={:.1} stage_ms:{}",
            self.window_pairs,
            d(0),
            d(1),
            d(2),
            self.ewma_us.unwrap_or(0.0) / 1000.0,
            self.window_max_us as f64 / 1000.0,
            d(3),
            self.state(),
            self.debt_us / 1000.0,
            self.budget_us / 1000.0,
            GOVERNOR_ENTER * self.budget_us / 1000.0,
            level,
            target_fps,
            self.window_repeats,
            self.window_governed_repeats,
            self.window_us as f64 / 1000.0,
            (self.window_us as f64 / 1000.0 - stages.1).max(0.0),
            stages.0
        );
        self.window_repeats = 0;
        self.window_governed_repeats = 0;
        self.window_pairs = 0;
        self.window_max_us = 0;
        self.window_us = 0;
        self.window_start = counts;
        line
    }
}

/// Vulkan objects of the optional learned mode, created by `enable_npu`.
/// Internal images only (no AHB/EGL); all stay in `GENERAL`.
struct NpuGpu {
    resize_pipeline: vk::Pipeline,
    warp_pipeline: vk::Pipeline,
    /// Network-sized resize targets (content texels at the top-left): pair
    /// A, pair B and the lookahead source.
    resize: [Img; 3],
    /// 1x1 copy of the cut flag, read back after each NPU analysis.
    cut_copy: Img,
    /// Network-sized FP16-pair textures: A flow, B flow, A weight.
    flow_a: Img,
    flow_b: Img,
    mask: Img,
    /// Midpoint fields side by side, three network widths: A flow, B flow, mask.
    mid: Img,
    /// Three content-sized RGBA8 regions of resized sources, then the cut
    /// flag texel.
    readback: HostBuf,
    /// Six network-sized RGBA8 regions: phase A flow, B flow, mask, then the
    /// same three at the midpoint.
    upload: HostBuf,
    /// Hybrid mode only (null otherwise): seed pass, seeded flow variants
    /// (coarse of the engine quality, fine) and the level-0-sized forward
    /// seed field.
    seed_pipeline: vk::Pipeline,
    coarse_npu_pipeline: vk::Pipeline,
    fine_npu_pipeline: vk::Pipeline,
    /// The analysis's sparse level-0 forward flow (`FINE_CUT_POINTS_SPIRV`).
    cut_points_pipeline: vk::Pipeline,
    seed: Img,
    /// Blend mode only (null otherwise): the `npu_blend` warp and the
    /// full-resolution Vulkan output it mixes with the learned pixel.
    blend_pipeline: vk::Pipeline,
    blend_out: Img,
    /// Blend mode only: the pair flag passes, their tile counts and the 1x1
    /// flag (copied to the readback buffer like the cut flag).
    flag_tile_pipeline: vk::Pipeline,
    flag_sum_pipeline: vk::Pipeline,
    flag_tiles: Img,
    flag: Img,
    /// Blend mode only: the level-0 confidence field of the pair (blend
    /// weight, mask, inconsistency; `NPU_FB_CONF_SHADER`) and its pass.
    fb_conf_pipeline: vk::Pipeline,
    conf: Img,
    /// [`NPU_FLOW_DUMP_ENV`] only: copies of the dumped level-0 fields and
    /// their host buffer.
    flow_dump: [Img; 3],
    flow_dump_buf: HostBuf,
    /// Blend mode only: the confidence field with dense unsure regions filled
    /// (`NPU_REGION_SHADER`); the blend reads this one.
    region_pipeline: vk::Pipeline,
    region: Img,
    /// GPU pack only (null otherwise, see [`Packing`]): the pack and unpack
    /// passes on their own layout (storage buffers 0-4: `rgba`, `frames`,
    /// `lut`, `outputs`, `upload`), with one descriptor set written once.
    pack_set_layout: vk::DescriptorSetLayout,
    pack_layout: vk::PipelineLayout,
    pack_pool: vk::DescriptorPool,
    pack_set: vk::DescriptorSet,
    pack_pipeline: vk::Pipeline,
    unpack_pipeline: vk::Pipeline,
    /// Resized content texels per position (tight rows, as in `readback`).
    rgba: HostBuf,
    /// The model's `frames` planes per position, then a copy of position 0,
    /// so the tensor of every consecutive pair is contiguous.
    frames: HostBuf,
    /// [`neural::byte_f16_table`], two halves per word.
    lut: HostBuf,
    /// The model's output slots ([`neural::STAGING_SLOTS`]).
    outputs: HostBuf,
}

impl NpuGpu {
    fn null() -> Self {
        NpuGpu {
            resize_pipeline: vk::Pipeline::null(),
            warp_pipeline: vk::Pipeline::null(),
            resize: [Img::default(); 3],
            cut_copy: Img::default(),
            flow_a: Img::default(),
            flow_b: Img::default(),
            mask: Img::default(),
            mid: Img::default(),
            readback: HostBuf::null(),
            upload: HostBuf::null(),
            seed_pipeline: vk::Pipeline::null(),
            coarse_npu_pipeline: vk::Pipeline::null(),
            fine_npu_pipeline: vk::Pipeline::null(),
            cut_points_pipeline: vk::Pipeline::null(),
            seed: Img::default(),
            blend_pipeline: vk::Pipeline::null(),
            blend_out: Img::default(),
            flag_tile_pipeline: vk::Pipeline::null(),
            flag_sum_pipeline: vk::Pipeline::null(),
            flag_tiles: Img::default(),
            flag: Img::default(),
            fb_conf_pipeline: vk::Pipeline::null(),
            conf: Img::default(),
            flow_dump: [Img::default(); 3],
            flow_dump_buf: HostBuf::null(),
            region_pipeline: vk::Pipeline::null(),
            region: Img::default(),
            pack_set_layout: vk::DescriptorSetLayout::null(),
            pack_layout: vk::PipelineLayout::null(),
            pack_pool: vk::DescriptorPool::null(),
            pack_set: vk::DescriptorSet::null(),
            pack_pipeline: vk::Pipeline::null(),
            unpack_pipeline: vk::Pipeline::null(),
            rgba: HostBuf::null(),
            frames: HostBuf::null(),
            lut: HostBuf::null(),
            outputs: HostBuf::null(),
        }
    }

    /// # Safety
    /// Not in use by the device (idle or never submitted); null handles are ignored.
    unsafe fn destroy(&mut self, device: &ash::Device) {
        for pipeline in [
            &mut self.resize_pipeline,
            &mut self.warp_pipeline,
            &mut self.seed_pipeline,
            &mut self.coarse_npu_pipeline,
            &mut self.fine_npu_pipeline,
            &mut self.cut_points_pipeline,
            &mut self.blend_pipeline,
            &mut self.flag_tile_pipeline,
            &mut self.flag_sum_pipeline,
            &mut self.fb_conf_pipeline,
            &mut self.region_pipeline,
            &mut self.pack_pipeline,
            &mut self.unpack_pipeline,
        ] {
            device.destroy_pipeline(*pipeline, None);
            *pipeline = vk::Pipeline::null();
        }
        for img in self
            .resize
            .iter_mut()
            .chain(self.flow_dump.iter_mut())
            .chain([
                &mut self.cut_copy,
                &mut self.flow_a,
                &mut self.flow_b,
                &mut self.mask,
                &mut self.mid,
                &mut self.seed,
                &mut self.blend_out,
                &mut self.flag_tiles,
                &mut self.flag,
                &mut self.conf,
                &mut self.region,
            ])
        {
            img.destroy(device);
        }
        self.readback.destroy(device);
        self.flow_dump_buf.destroy(device);
        self.upload.destroy(device);
        for buf in [
            &mut self.rgba,
            &mut self.frames,
            &mut self.lut,
            &mut self.outputs,
        ] {
            buf.destroy(device);
        }
        // The set goes with its pool.
        device.destroy_descriptor_pool(self.pack_pool, None);
        device.destroy_pipeline_layout(self.pack_layout, None);
        device.destroy_descriptor_set_layout(self.pack_set_layout, None);
        self.pack_pool = vk::DescriptorPool::null();
        self.pack_set = vk::DescriptorSet::null();
        self.pack_layout = vk::PipelineLayout::null();
        self.pack_set_layout = vk::DescriptorSetLayout::null();
    }

    unsafe fn dispatch_pack(
        &self,
        core: &Core,
        pipeline: vk::Pipeline,
        push: [u32; 8],
        invocations: usize,
        stage: &str,
    ) -> Result<(), String> {
        let d = core.device()?;
        let bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
        d.cmd_bind_pipeline(core.command, vk::PipelineBindPoint::COMPUTE, pipeline);
        d.cmd_bind_descriptor_sets(
            core.command,
            vk::PipelineBindPoint::COMPUTE,
            self.pack_layout,
            0,
            &[self.pack_set],
            &[],
        );
        d.cmd_push_constants(
            core.command,
            self.pack_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &bytes,
        );
        d.cmd_dispatch(core.command, invocations.div_ceil(PACK_LOCAL) as u32, 1, 1);
        core.memory_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        );
        if let Some(t) = &core.timing {
            t.mark(d, core.command, &format!("{stage} {invocations}"));
        }
        Ok(())
    }

    /// Records the copies out of `resize[r]` for `plan[r]` (see
    /// [`Npu::plan_resized`]). The caller records the resize passes before and the
    /// transfer -> host barrier after.
    unsafe fn record_copy_out(
        &self,
        core: &Core,
        plan: &[Option<usize>],
        content: (usize, usize),
        layout: Option<&neural::StagingLayout>,
    ) -> Result<(), String> {
        let d = core.device()?;
        let region = content.0 * content.1 * 4;
        for (r, at) in plan.iter().enumerate() {
            let (buffer, offset) = match at {
                Some(p) => (self.rgba.buffer, p * region),
                None => (self.readback.buffer, r * region),
            };
            d.cmd_copy_image_to_buffer(
                core.command,
                self.resize[r].image,
                vk::ImageLayout::GENERAL,
                buffer,
                &[buffer_image_copy(offset as u64, content)],
            );
        }
        let (Some(layout), true) = (layout, plan.iter().any(Option::is_some)) else {
            return Ok(());
        };
        core.memory_barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ,
        );
        let (nw, nh) = layout.net;
        let words = layout.source_bytes / 4;
        // Zero copy: the HTP reads `frames` outside Vulkan.
        let foreign: &[vk::Buffer] = if self.frames.rpc.is_some() {
            slice::from_ref(&self.frames.buffer)
        } else {
            &[]
        };
        core.buffer_ownership(foreign, true, vk::AccessFlags::SHADER_WRITE);
        for &p in plan.iter().flatten() {
            let copies: &[usize] = if p == 0 { &[0, PACK_POSITIONS] } else { &[p] };
            for &q in copies {
                let push = [
                    (p * region / 4) as u32,
                    (q * words) as u32,
                    words as u32,
                    nw as u32,
                    (nw * nh) as u32,
                    content.0 as u32,
                    content.1 as u32,
                    0,
                ];
                self.dispatch_pack(core, self.pack_pipeline, push, words, "NPU GPU pack")?;
            }
        }
        // The worker's QNN execute reads the planes on the host (RAW), or
        // the HTP reads them directly (zero copy).
        core.memory_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_READ,
        );
        core.buffer_ownership(foreign, false, vk::AccessFlags::SHADER_WRITE);
        Ok(())
    }

    /// (Re)creates the `frames` and `outputs` staging buffers for `layout`. On
    /// error neither is left.
    /// # Safety
    /// No submission uses the old buffers and no worker holds them.
    unsafe fn create_staging(
        &mut self,
        core: &Core,
        layout: &neural::StagingLayout,
        rpc: bool,
    ) -> Result<(), String> {
        let d = core.device()?;
        self.frames.destroy(d);
        self.outputs.destroy(d);
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let sizes = [
            (
                (PACK_POSITIONS + 1) * layout.source_bytes,
                "NPU packed frames",
            ),
            (
                neural::STAGING_SLOTS * layout.slot_bytes,
                "NPU output slots",
            ),
        ];
        let result = (|| -> Result<(), String> {
            for (buf, (size, stage)) in [&mut self.frames, &mut self.outputs].into_iter().zip(sizes)
            {
                *buf = if rpc {
                    core.create_rpc_buffer(size, storage, stage)?
                } else {
                    core.create_host_buffer_with(size, storage, true, stage)?
                };
            }
            Ok(())
        })();
        if result.is_err() {
            self.frames.destroy(d);
            self.outputs.destroy(d);
        }
        result
    }

    /// # Safety
    /// The set is not in use by a pending submission.
    unsafe fn write_pack_set(&self, d: &ash::Device) {
        let buffers = [
            self.rgba.buffer,
            self.frames.buffer,
            self.lut.buffer,
            self.outputs.buffer,
            self.upload.buffer,
        ];
        let infos = buffers.map(|buffer| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)
        });
        let writes: [vk::WriteDescriptorSet; 5] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.pack_set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(slice::from_ref(&infos[i]))
        });
        d.update_descriptor_sets(&writes, &[]);
    }

    unsafe fn record_unpack(
        &self,
        core: &Core,
        layout: &neural::StagingLayout,
        unpack: Unpack,
    ) -> Result<(), String> {
        let n = layout.net.0 * layout.net.1;
        let push = [
            (unpack.slot * layout.slot_bytes / 4) as u32,
            (unpack.offset / 4) as u32,
            n as u32,
            unpack.planes as u32,
            0,
            0,
            0,
            0,
        ];
        self.dispatch_pack(core, self.unpack_pipeline, push, n, "NPU GPU unpack")?;
        core.memory_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        );
        Ok(())
    }
}

/// A mapped output slot to shuffle into `upload` at byte `offset`: the
/// first `planes` fields (A flow, B flow, mask).
#[derive(Clone, Copy)]
struct Unpack {
    slot: usize,
    offset: usize,
    planes: usize,
}

/// Resized pixels of one source frame.
enum Resized {
    /// Content RGBA8 rows (the CPU path), shared with queued worker jobs.
    Bytes(Arc<Vec<u8>>),
    /// In `gpu.rgba` and packed in `gpu.frames` at position frame % PACK_POSITIONS,
    /// while [`Packing::held`] names the frame there.
    Packed,
}

/// GPU pack state ([`NPU_GPU_PACK_ENV`]): packing and unpacking run on the GPU
/// to avoid CPU copies. A position is rewritten only while no job holds its
/// token; otherwise that source takes the CPU path.
struct Packing {
    layout: neural::StagingLayout,
    /// Frame whose pixels each position holds (None while being rewritten).
    held: [Option<u64>; PACK_POSITIONS],
    tokens: [Arc<()>; PACK_POSITIONS],
    /// Resizes that found their position held by a job (CPU path taken).
    busy: u64,
}

/// Active learned mode: the model worker plus its Vulkan objects.
struct Npu {
    worker: neural::Worker,
    bounded_wait: bool,
    deadline: Option<Instant>,
    gpu_pair: Option<u64>,
    misses: u64,
    bypassed: u64,
    gpu: NpuGpu,
    /// Network (width, height) from the model metadata.
    net: (usize, usize),
    /// Source content size inside the network image.
    content: (usize, usize),
    /// Resized pixels per ring slot, keyed by source frame. Shared with
    /// queued worker jobs, which never see a later frame.
    cache: Vec<Option<(u64, Resized)>>,
    /// GPU pack; None for the CPU path ([`NPU_GPU_PACK_ENV`], or not an FP16 NCHW signature).
    packing: Option<Packing>,
    /// Cut flag of the pair (A, B) whose NPU analysis ran last, read back
    /// from the GPU after that waited submission.
    cut: Option<((u64, u64), bool)>,
    /// Diagnostic: fail deliberately once this many neural outputs succeeded.
    fail_after: Option<u64>,
    neural_outputs: u64,
    static_outputs: u64,
    /// Learned outputs of cut pairs (no model results needed).
    cut_outputs: u64,
    /// Source frames (A, B) whose midpoint fields are in `gpu.mid`. Set only
    /// after the submission uploading them succeeded.
    fields: Option<(u64, u64)>,
    /// Midpoint executions for source pairs (the warm-up is not counted).
    pair_inferences: u64,
    /// Hybrid mode ([`NPU_HYBRID_ENV`]): outputs come from the Vulkan passes
    /// with seeded pair flows; no per-phase jobs, no learned warp.
    hybrid: bool,
    /// Source frames (A, B) whose seeded flows are in `fwd` / `bwd`. Set
    /// only after the seeded submission succeeded; cleared whenever the
    /// analysis recomputes the pair's forward flow unseeded.
    seeded: Option<(u64, u64)>,
    /// Hybrid outputs (cut pairs included) and pairs whose flows were seeded.
    hybrid_outputs: u64,
    seeded_pairs: u64,
    /// Blend mode ([`NPU_BLEND_ENV`], hybrid on): every non-cut, non-static
    /// output also takes its phase job and mixes it in (`npu_blend`).
    blend: bool,
    /// Blend mode: the t = 0.5 fields of the pair last seeded, taken once
    /// and kept for a later output of exactly that phase.
    blend_mid: Option<((u64, u64), neural::Fields)>,
    /// Blend mode: the pair whose region-filled confidence field
    /// `gpu.region` holds. Only the blend pass reads it, so the fill runs in
    /// the first blend submission of a pair, not in every seeded one.
    region: Option<(u64, u64)>,
    /// Blend outputs (also counted in `hybrid_outputs`).
    blend_outputs: u64,
    /// Blend mode: "GPU unsure" flag of the pair last seeded, read back from
    /// the seeded submission. Only a flagged pair gets phase jobs and blends.
    blend_flag: Option<((u64, u64), bool)>,
    /// [`NPU_BLEND_DEBUG_ENV`]: every pair is treated as flagged.
    blend_debug: bool,
    /// Blend mode: pairs whose flag was computed, and the flagged ones
    /// (those that blended or took the selector; governed ones excluded).
    flag_pairs: u64,
    flagged_pairs: u64,
    /// Blend mode: pairs whose flag came out true but that the cost
    /// governor kept plain hybrid ([`Governor`]).
    governed_pairs: u64,
    /// Worker pack, infer and unpack totals at the governor window start.
    phase_mark: [u64; 3],
    /// [`NPU_SELECT_ENV`]: the learned selector is on.
    select: bool,
    /// [`NPU_SEEDCHK_ENV`]: the confidence pass also reads the A luma and
    /// the seed (`npu_fb_conf_seedchk`).
    seedchk: bool,
    /// [`NPU_FLOW_DUMP_ENV`]: the directory the seeded pairs' fields go to.
    flow_dump: Option<String>,
    /// Selector: the pair whose outputs use the plain learned warp, and the
    /// last pair whose flag was computed (its B frame) with its selection.
    learned: Option<(u64, u64)>,
    learned_prev: Option<(u64, bool)>,
    /// Selector outputs (also counted in `hybrid_outputs`) and selected pairs.
    learned_outputs: u64,
    learned_pairs: u64,
}

/// Caches a copy of `bytes` as the resized pixels of `slot` for `frame`.
/// The slot's old buffer is overwritten in place when no queued or running
/// job holds it any more (`Arc::get_mut`); otherwise a new one is allocated.
fn cache_resized(cache: &mut Vec<Option<(u64, Resized)>>, slot: usize, frame: u64, bytes: &[u8]) {
    if cache.len() <= slot {
        cache.resize_with(slot + 1, || None);
    }
    if let Some((cached, Resized::Bytes(pixels))) = &mut cache[slot] {
        if let Some(pixels) = Arc::get_mut(pixels) {
            pixels.clear();
            pixels.extend_from_slice(bytes);
            *cached = frame;
            return;
        }
    }
    cache[slot] = Some((frame, Resized::Bytes(Arc::new(bytes.to_vec()))));
}

/// Tight copy of the top-left `size` texels at buffer `offset`.
fn buffer_image_copy(offset: u64, size: (usize, usize)) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D::default())
        .image_extent(vk::Extent3D {
            width: size.0 as u32,
            height: size.1 as u32,
            depth: 1,
        })
}

impl Npu {
    fn hybrid_fields(&self, key: neural::JobKey) -> Result<neural::Fields, NpuError> {
        if let Some(deadline) = self.deadline {
            self.worker
                .take_until(key, deadline)
                .map_err(NpuError::Model)?
                .ok_or(NpuError::Late(key))
        } else {
            self.worker
                .take(key, Duration::from_nanos(NPU_RESULT_TIMEOUT_NS))
                .map_err(NpuError::Model)
        }
    }

    fn counts(&self) -> String {
        let hybrid = if self.blend {
            format!(
                ", hybrid: {} outputs, {} seeded pairs, {} blend outputs, {}/{} pairs flagged, {} selector outputs, {} pairs selected, {} pairs governed",
                self.hybrid_outputs,
                self.seeded_pairs,
                self.blend_outputs,
                self.flagged_pairs,
                self.flag_pairs,
                self.learned_outputs,
                self.learned_pairs,
                self.governed_pairs
            )
        } else if self.hybrid {
            format!(
                ", hybrid: {} outputs, {} seeded pairs",
                self.hybrid_outputs, self.seeded_pairs
            )
        } else {
            String::new()
        };
        let packing = match &self.packing {
            Some(p) => {
                let [frames, outputs, registered] = self.worker.mapped();
                format!(
                    ", GPU pack: {frames} executions on GPU-packed frames, {outputs} into mapped output slots, \
                     {registered} zero-copy (registered), {} resizes on the CPU path (position busy)",
                    p.busy
                )
            }
            None => ", GPU pack off".to_string(),
        };
        format!(
            "{} learned outputs ({} on scene cuts without inference), {} midpoint pair inferences (warm-up excluded), \
             {} static-Vulkan outputs, {} worker executions{hybrid}{packing}, bounded_wait={} missed={} GPU bypass outputs={}",
            self.neural_outputs,
            self.cut_outputs,
            self.pair_inferences,
            self.static_outputs,
            self.worker.executes(), self.bounded_wait, self.misses, self.bypassed
        )
    }

    fn forget(&mut self, slot: usize) {
        if let Some(entry) = self.cache.get_mut(slot) {
            *entry = None;
        }
    }

    /// Packed position of the source in ring `slot` if it is `frame`.
    fn position(&self, slot: usize, frame: u64) -> Option<usize> {
        let p = (frame % PACK_POSITIONS as u64) as usize;
        match (self.cache.get(slot), &self.packing) {
            (Some(Some((f, Resized::Packed))), Some(packing))
                if *f == frame && packing.held[p] == Some(frame) =>
            {
                Some(p)
            }
            _ => None,
        }
    }

    /// Resized content texels of the source in ring `slot` if it is `frame`
    /// (cached bytes, or the mapped `gpu.rgba` position; no submission is pending).
    fn resized(&self, slot: usize, frame: u64) -> Option<&[u8]> {
        match self.cache.get(slot) {
            Some(Some((f, Resized::Bytes(bytes)))) if *f == frame => Some(bytes),
            Some(Some((_, Resized::Packed))) => {
                let p = self.position(slot, frame)?;
                let region = self.content.0 * self.content.1 * 4;
                // SAFETY: every submission writing `rgba` was waited for.
                unsafe { self.gpu.rgba.bytes(p * region, region) }.ok()
            }
            _ => None,
        }
    }

    /// Where the resize submission puts each of `misses`: its packed
    /// position when the GPU pack is on and no job holds that position (it
    /// is marked unheld until [`store_resized`](Self::store_resized)), else
    /// None for the CPU path through `readback`.
    fn plan_resized(&mut self, misses: &[(usize, u64)]) -> Vec<Option<usize>> {
        let Some(packing) = &mut self.packing else {
            return vec![None; misses.len()];
        };
        let mut plan: Vec<Option<usize>> = Vec::with_capacity(misses.len());
        for &(_, frame) in misses {
            let p = (frame % PACK_POSITIONS as u64) as usize;
            if Arc::strong_count(&packing.tokens[p]) == 1 && !plan.contains(&Some(p)) {
                packing.held[p] = None;
                plan.push(Some(p));
            } else {
                packing.busy += 1;
                plan.push(None);
            }
        }
        plan
    }

    /// After the waited resize submission: caches the CPU-path misses from
    /// `readback` and marks the packed ones held.
    fn store_resized(
        &mut self,
        misses: &[(usize, u64)],
        plan: &[Option<usize>],
    ) -> Result<(), String> {
        let region = self.content.0 * self.content.1 * 4;
        for (r, (&(slot, frame), at)) in misses.iter().zip(plan).enumerate() {
            match (at, &mut self.packing) {
                (Some(p), Some(packing)) => {
                    packing.held[*p] = Some(frame);
                    if self.cache.len() <= slot {
                        self.cache.resize_with(slot + 1, || None);
                    }
                    self.cache[slot] = Some((frame, Resized::Packed));
                }
                _ => {
                    // SAFETY: no submission is pending; the slice is copied out at once.
                    let bytes = unsafe { self.gpu.readback.bytes_mut(r * region, region) }?;
                    cache_resized(&mut self.cache, slot, frame, bytes);
                }
            }
        }
        Ok(())
    }

    /// Queues `key` for the sources (ring slot, frame) `a` and `b`: on their
    /// packed `frames` tensor when both are packed, else on CPU bytes (a
    /// packed one copied out of `gpu.rgba`). False as [`neural::Worker::submit`].
    fn submit(&self, key: neural::JobKey, a: (usize, u64), b: (usize, u64)) -> bool {
        if let (Some(packing), Some(pa), Some(pb)) = (
            &self.packing,
            self.position(a.0, a.1),
            self.position(b.0, b.1),
        ) {
            if pb == (pa + 1) % PACK_POSITIONS {
                return self.worker.submit_mapped(
                    key,
                    pa * packing.layout.source_bytes,
                    [&packing.tokens[pa], &packing.tokens[pb]],
                );
            }
        }
        let bytes = |(slot, frame): (usize, u64)| match self.cache.get(slot) {
            Some(Some((_, Resized::Bytes(bytes)))) => Some(Arc::clone(bytes)),
            _ => self.resized(slot, frame).map(|b| Arc::new(b.to_vec())),
        };
        match (bytes(a), bytes(b)) {
            (Some(pa), Some(pb)) => self.worker.submit(key, &pa, &pb, self.content),
            _ => true,
        }
    }

    /// Records the shuffles of `unpacks` (after `begin`, before the copies out of `upload`).
    unsafe fn record_unpacks(&self, core: &Core, unpacks: &[Option<Unpack>]) -> Result<(), String> {
        if let Some(packing) = &self.packing {
            // Zero copy: the HTP wrote the slots outside Vulkan.
            let outputs = &self.gpu.outputs;
            let foreign: &[vk::Buffer] =
                if outputs.rpc.is_some() && unpacks.iter().any(Option::is_some) {
                    slice::from_ref(&outputs.buffer)
                } else {
                    &[]
                };
            core.buffer_ownership(foreign, true, vk::AccessFlags::SHADER_READ);
            for &unpack in unpacks.iter().flatten() {
                self.gpu.record_unpack(core, &packing.layout, unpack)?;
            }
            core.buffer_ownership(foreign, false, vk::AccessFlags::SHADER_READ);
        }
        Ok(())
    }
}

/// Puts the fields at byte `offset` of `gpu.upload`. A mapped slot is returned
/// as a shuffle for the consuming submission instead of being copied now.
fn stage_fields(
    gpu: &mut NpuGpu,
    packed: bool,
    net: (usize, usize),
    fields: &neural::Fields,
    offset: usize,
    planes: usize,
) -> Result<Option<Unpack>, NpuError> {
    let net_bytes = net.0 * net.1 * 4;
    match fields {
        neural::Fields::Bytes(bytes) => {
            if bytes.len() != 3 * net_bytes {
                return Err(NpuError::Model("NPU fields have an unexpected size".into()));
            }
            // SAFETY: no submission is pending; the borrow ends in this statement.
            unsafe { gpu.upload.bytes_mut(offset, planes * net_bytes) }
                .map_err(NpuError::Gpu)?
                .copy_from_slice(&bytes[..planes * net_bytes]);
            Ok(None)
        }
        neural::Fields::Mapped(slot) if packed => Ok(Some(Unpack {
            slot: *slot,
            offset,
            planes,
        })),
        neural::Fields::Mapped(_) => {
            Err(NpuError::Model("mapped NPU fields without GPU pack".into()))
        }
    }
}

/// Outcome of one learned-mode attempt.
enum NpuStep {
    /// The learned output is in the shared output image.
    Done,
    /// Hybrid mode: the Vulkan-pass output is in the shared output image.
    Hybrid,
    /// Adaptive per-pair choice (identical resized sources): render with the
    /// existing Vulkan passes on the prepared analysis.
    UseVulkan,
}

/// Failure of one learned-mode attempt.
enum NpuError {
    Late(neural::JobKey),
    /// Model/packing/inference/validation failure: disable the NPU and render
    /// the same output with the existing passes.
    Model(String),
    /// Vulkan failure: reported exactly like the existing path.
    Gpu(String),
}

/// Vulkan-compute motion interpolator bound to one EGL/GLES 3 context and
/// thread (`!Send`, `!Sync`). Same contract as `motion::MotionEngine`.
pub struct VulkanEngine {
    width: usize,
    height: usize,
    source_fps: f64,
    target_fps: f64,
    /// Output rate origin ([`retarget`](Self::retarget)): output
    /// index, its source position and its time in microseconds after the
    /// first source; output `i` lies `(i - index) / target_fps` seconds later.
    origin: (i64, f64, f64),
    /// Generated-frame level, see [`GENERATED_LEVELS`].
    generated_level: u8,
    levels: [(usize, usize); LEVELS],
    gl_context: *mut c_void,
    read_fbo: u32,
    upload: u32,
    diag: u32,
    /// A GLES command touched a shared buffer since the last `glFinish`.
    gl_dirty: bool,
    slots: Vec<Slot>,
    fwd: [Img; LEVELS],
    bwd: [Img; LEVELS],
    /// Padded 3x3 median of the flow at each level from 1 (`record_median`),
    /// shared by both directions; level 0 has none.
    median: [Img; LEVELS],
    mid: Img,
    cut: Img,
    dummy: Img,
    neon: Option<crate::neon_worker::Worker>,
    neon_fit: vk::Pipeline,
    neon_stage: HostBuf,
    neon_seed: Img,
    neon_checks: u8,
    neon_attempts: u8,
    neon_hits: u64,
    neon_misses: u64,
    prepacked: u64,
    early_pyramids: u64,
    gpu_lead: [u64; 3],
    early_seeds: u64,
    output: Option<Shared>,
    /// Adopted outputs ([`adopt_outputs`](Self::adopt_outputs)):
    /// caller textures whose storage is an own AHB, so synthesis writes them
    /// directly instead of the shared output plus a GL copy.
    targets: Vec<Shared>,
    adopt: bool,
    /// Decoder input conversion ([`queue_hardware_buffer`](Self::queue_hardware_buffer)).
    converter: ycbcr::Converter,
    /// The adopted output the current synthesis writes; None: the shared output.
    target: Option<usize>,
    /// The caller's image the current [`render_into`](Self::render_into) writes.
    external: Option<(vk::Image, vk::ImageView)>,
    /// Window presentation ([`attach_window`](Self::attach_window)).
    presenter: present::Presenter,
    /// The image holding the last produced output (index, image, view): the
    /// source slot, the shared output or the adopted target it was written to.
    /// Cleared before anything can overwrite it (next render or input).
    last_output: Option<(i64, vk::Image, vk::ImageView)>,
    /// Source index A of the pair whose forward flow and cut flag are current.
    pair: Option<u64>,
    /// Source index A of the pair whose backward flow is current. Invariant:
    /// `pair_bwd.is_some()` implies `pair_bwd == pair`. Cleared whenever
    /// `pair` is invalidated; set only after a waited successful submission.
    pair_bwd: Option<u64>,
    queued: u64,
    first_pts: Option<i64>,
    last_pts: Option<i64>,
    ended: bool,
    next_output: i64,
    /// Optional learned mode; `None` unless `enable_npu` succeeded.
    npu: Option<Npu>,
    /// Sticky reason the learned mode failed to start or was disabled.
    npu_failure: Option<String>,
    /// Diagnostic only, handed to the next `enable_npu`.
    npu_fail_after: Option<u64>,
    /// Diagnostic stage timer, read once at construction.
    profile: StageProfile,
    /// Per-pair cost governor.
    governor: Governor,
    /// Whether the last output fed the cost model as generated (read by the Vulkan
    /// frame path's fit check to measure the outputs the model leaves out).
    last_generated: bool,
    /// Cost memory key: width, height, wide search, analysis scale.
    cost_key: (usize, usize, bool, u8),
    /// Reduced motion search ([`enable_low_search`](Self::enable_low_search)):
    /// analysis levels 1/8, 1/16, 1/32, the 1/4 luma scratch its level 0 is
    /// built from, and the warp for the 1/8 mid field (null until first use).
    low: bool,
    low_luma: Img,
    low_warp: vk::Pipeline,
    /// ADPF performance hint ([`crate::hint`]): opened by the ladder's rule.
    hint: crate::hint::Hint,
    // Drop order: engine Drop releases images, then the core (device,
    // instance, loader), then EGL/AHB function tables.
    core: Option<Rc<Core>>,
    /// None: Vulkan-only engine ([`new_shared`](Self::new_shared)), no GL call.
    egl: Option<EglApi>,
    ahb: AhbApi,
    _gl_thread: PhantomData<*const ()>,
}

impl VulkanEngine {
    /// Creates the Vulkan device, pipelines and analysis images, and the
    /// shared output buffer, on the current EGL/GLES 3 context.
    ///
    /// Requires finite positive rates with `target_fps >= source_fps`,
    /// `1..=16384` dimensions within GL and Vulkan limits, Vulkan 1.1 with
    /// `VK_ANDROID_external_memory_android_hardware_buffer` and
    /// `VK_EXT_queue_family_foreign`, and sampled+storage RGBA8 AHB images.
    pub fn new(
        width: usize,
        height: usize,
        source_fps: f64,
        target_fps: f64,
        quality: SearchQuality,
    ) -> Result<Self, String> {
        if !source_fps.is_finite()
            || !target_fps.is_finite()
            || source_fps <= 0.0
            || target_fps < source_fps
        {
            return Err(format!(
                "invalid rates source={source_fps} target={target_fps}: need finite, positive, target >= source"
            ));
        }
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(format!("unsupported frame dimensions {width}x{height}"));
        }
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(4))
            .ok_or("frame size overflows usize")?;
        let major = gles_major_version()?;
        if major < 3 {
            return Err(format!(
                "GLES {major} context; the Vulkan backend needs GLES 3"
            ));
        }
        check_pending("VulkanEngine::new")?;
        let max = get_int(gl::MAX_TEXTURE_SIZE);
        check("query GL_MAX_TEXTURE_SIZE")?;
        let max = usize::try_from(max).unwrap_or(0);
        if width > max || height > max {
            return Err(format!(
                "{width}x{height} exceeds GL_MAX_TEXTURE_SIZE {max}"
            ));
        }
        // SAFETY: plain EGL queries.
        let (display, context) = unsafe { (eglGetCurrentDisplay(), eglGetCurrentContext()) };
        if display.is_null() || context.is_null() {
            return Err("VulkanEngine::new: no current EGL display/context".into());
        }
        let egl = EglApi::load(display)?;
        let ahb = AhbApi::load()?;
        let core = Core::new(width, height, quality)?;

        let mut this = Self::assemble(
            width,
            height,
            source_fps,
            target_fps,
            Rc::new(core),
            Some(egl),
            context,
            ahb,
        );
        // Declared after `this`: on error GL state is restored first, then
        // `this` drops and destroys whatever was created.
        let guard = StateGuard::enter(true);
        this.create_objects()?;
        drop(guard);
        check("VulkanEngine::new: restore GL state")?;
        this.forced_low_search()?;
        Ok(this)
    }

    /// Vulkan-only engine on `core`, shared with the caller's
    /// [`Display`]: no EGL context, no GL call. Sources come from
    /// [`queue_hardware_buffer`](Self::queue_hardware_buffer), outputs go to
    /// [`render_into`](Self::render_into); the GL entry points fail.
    fn new_shared(
        core: Rc<Core>,
        width: usize,
        height: usize,
        source_fps: f64,
        target_fps: f64,
    ) -> Result<Self, String> {
        if !source_fps.is_finite()
            || !target_fps.is_finite()
            || source_fps <= 0.0
            || target_fps < source_fps
        {
            return Err(format!(
                "invalid rates source={source_fps} target={target_fps}: need finite, positive, target >= source"
            ));
        }
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(format!("unsupported frame dimensions {width}x{height}"));
        }
        core.require_alive()?;
        let ahb = AhbApi::load()?;
        let mut this = Self::assemble(
            width,
            height,
            source_fps,
            target_fps,
            core,
            None,
            ptr::null_mut(),
            ahb,
        );
        this.create_objects()?;
        this.forced_low_search()?;
        Ok(this)
    }

    /// [`LOW_SEARCH_ENV`] `1`: starts in the reduced motion search.
    fn forced_low_search(&mut self) -> Result<(), String> {
        if std::env::var(LOW_SEARCH_ENV).as_deref() == Ok("1") {
            self.enable_low_search()?;
        }
        Ok(())
    }

    /// Whether the reduced motion search runs.
    pub fn low_search(&self) -> bool {
        self.low
    }

    /// Switches to the reduced motion search: the analysis runs one octave lower,
    /// the warp stays at full resolution. One way for the life of the engine, and
    /// it uses its own cost memory key. `false`: not offered (the NPU is active).
    pub fn enable_low_search(&mut self) -> Result<bool, String> {
        if self.low {
            return Ok(true);
        }
        if self.npu.is_some() {
            return Ok(false);
        }
        let core = self.core.clone().ok_or("Vulkan core missing")?;
        let d = core.device()?;
        let quarter = (self.width.div_ceil(4), self.height.div_ceil(4));
        let mut levels = [(0, 0); LEVELS];
        let mut size = (quarter.0.div_ceil(2), quarter.1.div_ceil(2));
        for level in &mut levels {
            *level = size;
            size = (size.0.div_ceil(2), size.1.div_ceil(2));
        }
        // SAFETY: between submissions (each one is waited for), so no
        // analysis image is in use. The new images are created and
        // initialised first; on any error they are destroyed and the engine
        // keeps its normal search unchanged.
        unsafe {
            core.require_alive()?;
            if self.low_warp == vk::Pipeline::null() {
                self.low_warp = core.create_pipeline(WARP_EIGHTH_SPIRV.0, WARP_EIGHTH_SPIRV.1)?;
            }
            let worker = if core.neon_threads > 0 && levels[LEVELS - 1] == (60, 34) {
                crate::neon_worker::Worker::start(core.neon_threads, RING)
                    .map_err(|e| neural::log(&format!("NEON unavailable: {e}. Using Vulkan")))
                    .ok()
            } else {
                None
            };
            let mut fwd = [Img::default(); LEVELS];
            let mut bwd = [Img::default(); LEVELS];
            let mut median = [Img::default(); LEVELS];
            let mut mid = Img::default();
            let mut low_luma = Img::default();
            let mut luma = vec![[Img::default(); LEVELS]; self.slots.len()];
            let result = (|| -> Result<(), String> {
                for level in 0..LEVELS {
                    let usage = luma_usage(worker.is_some(), level);
                    fwd[level] = core.create_image_with(levels[level], usage, "forward flow")?;
                    bwd[level] = core.create_image_with(levels[level], usage, "backward flow")?;
                }
                for level in 1..LEVELS {
                    median[level] = core.create_image(padded(levels[level]), "flow median")?;
                }
                mid = core.create_image(levels[0], "mid field")?;
                low_luma = core.create_image(quarter, "reduced search 1/4 luma")?;
                for slot in &mut luma {
                    for level in 0..LEVELS {
                        slot[level] = core.create_image_with(
                            levels[level],
                            luma_usage(worker.is_some(), level),
                            "source luma",
                        )?;
                    }
                }
                let mut internal: Vec<_> = fwd.iter().chain(&bwd).map(|i| i.image).collect();
                internal.extend(median[1..].iter().map(|i| i.image));
                internal.extend([mid.image, low_luma.image]);
                if worker.is_some() {
                    self.neon_fit = core.create_pipeline(
                        "NEON fit",
                        include_bytes!(concat!(env!("OUT_DIR"), "/neon_fit.spv")),
                    )?;
                    self.neon_stage = core.create_host_buffer_with(
                        3 * 16320,
                        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                        true,
                        "NEON staging",
                    )?;
                    self.neon_seed = core.create_image_with(
                        (60, 34),
                        INTERNAL_USAGE | vk::ImageUsageFlags::TRANSFER_DST,
                        "NEON seed",
                    )?;
                    internal.push(self.neon_seed.image);
                }
                internal.extend(luma.iter().flat_map(|s| s.iter().map(|l| l.image)));
                core.begin("reduced motion search: initialise images")?;
                core.init_images(&internal, &[]);
                core.submit_wait("reduced motion search: initialise images")
            })();
            if let Err(e) = result {
                if !core.lost.get() {
                    for img in fwd
                        .iter_mut()
                        .chain(bwd.iter_mut())
                        .chain(median.iter_mut())
                        .chain([&mut mid, &mut low_luma])
                    {
                        img.destroy(d);
                    }
                    self.free_neon(d);
                    for img in luma.iter_mut().flat_map(|s| s.iter_mut()) {
                        img.destroy(d);
                    }
                }
                return Err(e);
            }
            for img in self
                .fwd
                .iter_mut()
                .chain(self.bwd.iter_mut())
                .chain(self.median.iter_mut())
            {
                img.destroy(d);
            }
            self.mid.destroy(d);
            for (slot, new) in self.slots.iter_mut().zip(luma) {
                for l in &mut slot.luma {
                    l.destroy(d);
                }
                slot.luma = new;
                slot.pyramid = false;
            }
            (self.fwd, self.bwd, self.median, self.mid, self.low_luma) =
                (fwd, bwd, median, mid, low_luma);
            self.pair = None;
            self.pair_bwd = None;
            self.levels = levels;
            self.neon = worker;
            self.low = true;
        }
        // A successful switch is logged too, so the log shows which search runs.
        neural::log(&format!(
            "Reduced motion search active: {}x{}, analysis levels {:?}, mid field {:?}, 1/4 luma {:?}",
            self.width, self.height, self.levels, self.levels[0], quarter
        ));
        // The normal model stays in the memory (written at every measurement).
        self.cost_key.3 = 1;
        self.governor.cost = cost_memory_get(self.cost_key);
        self.governor.generated_seen = 0;
        Ok(true)
    }

    // Every caller already holds these parts separately; a bundle struct would only rename them.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        width: usize,
        height: usize,
        source_fps: f64,
        target_fps: f64,
        core: Rc<Core>,
        egl: Option<EglApi>,
        context: *mut c_void,
        ahb: AhbApi,
    ) -> Self {
        let mut levels = [(0, 0); LEVELS];
        let mut size = (width.div_ceil(4), height.div_ceil(4));
        for level in &mut levels {
            *level = size;
            size = (size.0.div_ceil(2), size.1.div_ceil(2));
        }
        Self {
            width,
            height,
            source_fps,
            target_fps,
            origin: (0, 0.0, 0.0),
            generated_level: 0,
            levels,
            gl_context: context,
            read_fbo: 0,
            upload: 0,
            diag: 0,
            gl_dirty: false,
            slots: Vec::with_capacity(RING),
            fwd: [Img::default(); LEVELS],
            bwd: [Img::default(); LEVELS],
            median: [Img::default(); LEVELS],
            mid: Img::default(),
            cut: Img::default(),
            dummy: Img::default(),
            neon: None,
            neon_fit: vk::Pipeline::null(),
            neon_stage: HostBuf::null(),
            neon_seed: Img::default(),
            neon_checks: 0,
            neon_attempts: 0,
            neon_hits: 0,
            neon_misses: 0,
            prepacked: 0,
            early_pyramids: 0,
            gpu_lead: [0; 3],
            early_seeds: 0,
            output: None,
            targets: Vec::new(),
            adopt: false,
            converter: ycbcr::Converter::new(),
            target: None,
            external: None,
            presenter: present::Presenter::new(),
            last_output: None,
            pair: None,
            pair_bwd: None,
            queued: 0,
            first_pts: None,
            last_pts: None,
            ended: false,
            next_output: 0,
            npu: None,
            npu_failure: None,
            npu_fail_after: None,
            profile: StageProfile::from_env(),
            governor: {
                let mut g = Governor::new(source_fps);
                g.cost = cost_memory_get((width, height, core.wide, 0));
                g
            },
            last_generated: false,
            cost_key: (width, height, core.wide, 0),
            low: false,
            low_luma: Img::default(),
            low_warp: vk::Pipeline::null(),
            hint: crate::hint::Hint::new(source_fps),
            core: Some(core),
            egl,
            ahb,
            _gl_thread: PhantomData,
        }
    }

    /// Uploads tight RGBA8 rows (row 0 = texture row 0) into an owned source.
    /// Startup/diagnostic path: CPU -> GL staging texture -> shared buffer.
    pub fn queue(&mut self, rgba: &[u8], pts: i64) -> Result<(), String> {
        let expected = self.width * self.height * 4;
        if rgba.len() != expected {
            return Err(format!(
                "RGBA input size={} expected={expected}",
                rgba.len()
            ));
        }
        self.validate_input(pts)?;
        self.require_context("queue")?;
        let slot = {
            let _guard = StateGuard::enter(true);
            let slot = self.acquire_slot()?;
            // SAFETY: own staging texture of exactly width x height; `rgba`
            // holds width * height * 4 tight bytes and GL copies before returning.
            unsafe {
                prepare_unpack(true);
                gl::glActiveTexture(gl::TEXTURE0);
                if self.upload == 0 {
                    self.upload = new_texture(self.width, self.height, gl::NEAREST);
                    check("queue: allocate staging texture")?;
                }
                gl::glBindTexture(gl::TEXTURE_2D, self.upload);
                gl::glTexSubImage2D(
                    gl::TEXTURE_2D,
                    0,
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    gl::RGBA,
                    gl::UNSIGNED_BYTE,
                    rgba.as_ptr().cast(),
                );
            }
            check("queue: upload source")?;
            self.gl_dirty = true;
            self.copy_gl(
                self.upload,
                self.slots[slot].src.texture,
                "queue: copy into shared source",
            )?;
            slot
        };
        check("queue: restore GL state")?;
        self.commit(slot, pts);
        Ok(())
    }

    /// Copies `texture` (GL_TEXTURE_2D, RGBA8, level 0, width x height) into
    /// an owned shared source before returning. The input is attached to an
    /// own read framebuffer and detached again; it is not retained.
    pub fn queue_texture(&mut self, texture: u32, pts: i64) -> Result<(), String> {
        self.validate_input(pts)?;
        self.require_context("queue_texture")?;
        // SAFETY: plain query on the current context.
        if texture == 0 || unsafe { gl::glIsTexture(texture) } == 0 {
            return Err(format!("queue_texture: {texture} is not a texture"));
        }
        let slot = {
            let _guard = StateGuard::enter(true);
            let slot = self.acquire_slot()?;
            self.gl_dirty = true;
            self.copy_gl(
                texture,
                self.slots[slot].src.texture,
                "queue_texture: copy input",
            )?;
            slot
        };
        check("queue_texture: restore GL state")?;
        self.commit(slot, pts);
        Ok(())
    }

    /// Decoder input: converts `ahb` inside `crop` straight into a source with
    /// Vulkan, with no GL step. The buffer is imported once and kept until
    /// [`forget_hardware_buffer`](Self::forget_hardware_buffer) or destruction.
    ///
    /// # Safety
    /// `ahb` is a live AHardwareBuffer whose producer finished writing it.
    pub unsafe fn queue_hardware_buffer(
        &mut self,
        ahb: *mut c_void,
        crop: Crop,
        color: DecoderColor,
        pts: i64,
    ) -> Result<(), String> {
        self.validate_input(pts)?;
        let step = crop.sample_step((self.width as u32, self.height as u32), color)?;
        let mut desc = AhbDesc::default();
        (self.ahb.describe)(ahb, &mut desc);
        let inside =
            |start: u32, len: u32, size: u32| start.checked_add(len).is_some_and(|end| end <= size);
        if !inside(crop.left, crop.width, desc.width) || !inside(crop.top, crop.height, desc.height)
        {
            return Err(format!(
                "queue_hardware_buffer: crop {crop:?} outside buffer {desc:?}"
            ));
        }
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        if !core.ycbcr {
            return Err("queue_hardware_buffer: samplerYcbcrConversion unsupported".into());
        }
        self.require_owner("queue_hardware_buffer")?;
        let slot = if self.egl.is_some() {
            // A new slot allocates GL names (its source is EGLImage-shared).
            let slot = {
                let _guard = StateGuard::enter(true);
                self.acquire_slot()?
            };
            check("queue_hardware_buffer: restore GL state")?;
            slot
        } else {
            self.acquire_slot()?
        };
        // An exact-source output may still be copying this slot's source in GL.
        let started = Instant::now();
        self.finish_gl()?;
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        let target = (self.slots[slot].src.image, self.slots[slot].src.view);
        // Prepare the small, reusable source data while Vulkan still owns the
        // decoder conversion. Never evict a live packed source for speculation.
        let active = self.target_fps > self.source_fps;
        let coarse = active && self.neon.as_ref().is_some_and(|w| w.active());
        let (base, phase) = self.position(self.next_output);
        let lead = input_lead(base, self.queued);
        let gpu = active && self.low && !coarse && self.npu.is_none() && !self.governor.degraded;
        // Current moves only the work for an immediately needed second endpoint.
        // Leave exact and repeated outputs on the normal conversion path.
        let early = gpu
            && core
                .ahead
                .for_source(crop.width, crop.height)
                .pyramid(lead, || {
                    phase > 0.0 && self.generated(self.next_output, base)
                });
        let prepare = early || coarse;
        let prepack = self.npu.as_ref().is_some_and(|npu| {
            active
                && core.prepack
                && npu.hybrid
                && npu.packing.as_ref().is_some_and(|pack| {
                    let p = (self.queued % PACK_POSITIONS as u64) as usize;
                    Arc::strong_count(&pack.tokens[p]) == 1
                        && !pack.held[p]
                            .is_some_and(|f| self.slots.iter().any(|s| s.frame == Some(f)))
                })
        });
        let mut plan = None;
        core.begin("decoder input")?;
        self.converter.record(
            core,
            &self.ahb,
            ahb,
            crop,
            color,
            target,
            step,
            prepare || prepack,
        )?;
        if prepare || prepack {
            use vk::{AccessFlags as A, PipelineStageFlags as S};
            core.memory_barrier(
                S::COMPUTE_SHADER,
                A::SHADER_WRITE,
                S::COMPUTE_SHADER,
                A::SHADER_READ,
            );
            if prepare {
                self.record_pyramid(core, slot)?;
            }
            if coarse {
                core.memory_barrier(
                    S::COMPUTE_SHADER,
                    A::SHADER_WRITE,
                    S::TRANSFER,
                    A::TRANSFER_READ,
                );
                core.device()?.cmd_copy_image_to_buffer(
                    core.command,
                    self.slots[slot].luma[LEVELS - 1].image,
                    vk::ImageLayout::GENERAL,
                    self.neon_stage.buffer,
                    &[buffer_image_copy(0, (60, 34))],
                );
            } else if let Some(npu) = self.npu.as_mut() {
                let full = (self.width, self.height);
                let positions = npu.plan_resized(&[(slot, self.queued)]);
                let push = Push::new(&[dims(full), inv(full), dims(npu.content)], 0.0);
                core.dispatch_pipeline(
                    npu.gpu.resize_pipeline,
                    &[nearest(target.1)],
                    self.dummy.view,
                    npu.gpu.resize[0].view,
                    npu.content,
                    &push,
                    "NPU source resize",
                )?;
                core.memory_barrier(
                    S::COMPUTE_SHADER,
                    A::SHADER_WRITE,
                    S::TRANSFER,
                    A::TRANSFER_READ,
                );
                npu.gpu.record_copy_out(
                    core,
                    &positions,
                    npu.content,
                    npu.packing.as_ref().map(|p| &p.layout),
                )?;
                plan = Some(positions);
            }
            if coarse || prepack {
                core.memory_barrier(S::TRANSFER, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
            }
            core.ownership(&[target.0], false);
        }
        core.submit_wait("decoder input")?;
        if let (Some(npu), Some(positions)) = (&mut self.npu, plan) {
            let d = core.device()?;
            npu.gpu.readback.invalidate(d)?;
            npu.gpu.rgba.invalidate(d)?;
            npu.gpu.frames.invalidate(d)?;
            npu.store_resized(&[(slot, self.queued)], &positions)?;
            self.prepacked += 1;
        }
        if coarse {
            if let Some(worker) = &mut self.neon {
                self.neon_stage.invalidate(core.device()?)?;
                worker.enqueue(self.queued, slot, self.neon_stage.bytes(0, 8160)?);
            }
        }
        if active {
            if let Some(w) = &mut self.neon {
                w.queued(self.queued, slot, started.elapsed().as_micros() as u64);
            }
        }
        player_gpu_add(started.elapsed(), 0);
        let kick = core.ahead == PrepareAhead::Future && prepack && lead.is_some_and(|n| n <= 1);
        if gpu {
            self.gpu_lead[match lead {
                None => 0,
                Some(0) => 1,
                Some(_) => 2,
            }] += 1;
        }
        self.commit(slot, pts);
        self.slots[slot].pyramid = prepare;
        self.early_pyramids += u64::from(early);
        if kick {
            // The input fence and cache invalidations completed. Use the same
            // phase, cut, ordering and two-pair limits as synthesis. No wait.
            if let Some(npu) = &self.npu {
                let key = (base, base + 1);
                self.schedule_npu(npu, base, npu.cut == Some((key, true)));
                self.early_seeds += 1;
            }
        }
        Ok(())
    }

    /// The decoder is about to free `ahb`: drops its import.
    pub fn forget_hardware_buffer(&mut self, ahb: *mut c_void) -> Result<(), String> {
        // A lost engine keeps the import: a timed-out submit may still read it.
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        core.require_alive()?;
        let d = core.device()?;
        // SAFETY: inputs wait for their submit, so the device no longer uses it.
        unsafe { self.converter.forget(d, &self.ahb, ahb) };
        Ok(())
    }

    /// Renders output `index` (must equal the number of outputs produced so
    /// far) into `texture` (GL_TEXTURE_2D, RGBA8, width x height). Returns
    /// `false`, without side effects, until every source it needs is queued.
    /// After [`end`](Self::end), outputs past the last source time stay `false`.
    pub fn render_texture(&mut self, index: i32, texture: u32) -> Result<bool, String> {
        self.require_context("render_texture")?;
        self.produce(index, Some(texture), None, None)
    }

    /// Diagnostic: like [`render_texture`](Self::render_texture) into an owned
    /// texture, then reads it back as tight RGBA rows in raw GL order.
    pub fn render(&mut self, index: i32, rgba: &mut [u8]) -> Result<bool, String> {
        let expected = self.width * self.height * 4;
        if rgba.len() != expected {
            return Err(format!(
                "RGBA output size={} expected={expected}",
                rgba.len()
            ));
        }
        self.require_context("render")?;
        if self.diag == 0 {
            let guard = StateGuard::enter(true);
            // SAFETY: allocates an own texture; bindings are restored by the guard.
            unsafe {
                prepare_unpack(true);
                gl::glActiveTexture(gl::TEXTURE0);
                self.diag = new_texture(self.width, self.height, gl::NEAREST);
            }
            let created = check("render: allocate diagnostic texture");
            drop(guard);
            if let Err(e) = created {
                // SAFETY: own name, no longer bound.
                unsafe { gl::glDeleteTextures(1, &self.diag) };
                self.diag = 0;
                return Err(e);
            }
            check("render: restore GL state")?;
        }
        let diag = self.diag;
        self.produce(index, Some(diag), Some(rgba), None)
    }

    /// Vulkan-only output: renders output `index` like
    /// [`render_texture`](Self::render_texture) into `target`, a shared image
    /// of the engine size resting released to FOREIGN in GENERAL. Generated
    /// outputs are written there; source outputs are copied there.
    pub(crate) fn render_into(
        &mut self,
        index: i32,
        target: (vk::Image, vk::ImageView),
    ) -> Result<bool, String> {
        self.require_owner("render_into")?;
        self.external = Some(target);
        let result = self.produce(index, None, None, None);
        self.external = None;
        result
    }

    /// Marks end of stream. The last queued source is the final output time;
    /// nothing is generated beyond it.
    pub fn end(&mut self) {
        self.ended = true;
    }

    // --- window presentation -----------------------------------------------

    /// Starts presenting to `window` as a `width` x `height` output surface with
    /// Media3 orientation `rotation_degrees`, see [`present`](present). The engine
    /// holds its own window reference until [`detach_window`](Self::detach_window).
    /// Returns the surface capabilities and choices.
    ///
    /// # Safety
    /// `window` is a live `ANativeWindow` with no other producer connected.
    pub unsafe fn attach_window(
        &mut self,
        window: *mut c_void,
        width: u32,
        height: u32,
        rotation_degrees: u32,
    ) -> Result<String, String> {
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        core.require_alive()?;
        self.presenter
            .attach(core, &self.ahb, window, width, height, rotation_degrees)
    }

    /// Stops using the window before returning. No-op without a window.
    pub fn detach_window(&mut self) {
        if let Some(core) = self.core.as_ref() {
            // SAFETY: presents wait for their submissions; detach waits for the queue.
            unsafe { self.presenter.detach(core) };
        }
    }

    /// Presents output `index`, which must be the last rendered one (outputs
    /// are not retained: present before the next render or input), at
    /// `desired_present_ns` (CLOCK_MONOTONIC, `System.nanoTime`; 0: as soon as
    /// possible). Reads the output's own Vulkan image, not the GL texture.
    /// Without a window nothing is drawn ([`Presented::NoWindow`]).
    pub fn present(&mut self, index: i64, desired_present_ns: i64) -> Result<Presented, String> {
        let Some((last, image, view)) = self.last_output else {
            return Err(format!(
                "present: output {index} is not the last rendered output (none retained)"
            ));
        };
        if last != index {
            return Err(format!(
                "present: output {index} is not the last rendered output ({last})"
            ));
        }
        if !self.presenter.attached() {
            return Ok(Presented::NoWindow);
        }
        self.require_owner("present")?;
        // The GL copy of this output may still read the image.
        self.finish_gl()?;
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        let source = present::Source {
            image,
            view,
            width: self.width as u32,
            height: self.height as u32,
        };
        // SAFETY: the image is an own shared image resting in FOREIGN/GENERAL.
        unsafe { self.presenter.present(core, source, desired_present_ns) }.map(|p| p.0)
    }

    // --- optional learned mode -----------------------------------------------

    /// Enables learned synthesis with the prepared context of `quality`. It is
    /// active only after the session, tensor signature, a test execution and every
    /// Vulkan object succeeded. A failure is stored as
    /// [`npu_failure`](Self::npu_failure) and never retried on this engine.
    pub fn enable_npu(
        &mut self,
        runtime_directory: &str,
        model_directory: &str,
        quality: SearchQuality,
    ) -> Result<(), String> {
        if let Some(npu) = &self.npu {
            if npu.worker.quality() == quality {
                return Ok(());
            }
            return Err(format!(
                "NPU already active with the {} context; requested {}",
                npu.worker.quality().name(),
                quality.name()
            ));
        }
        if self.low {
            return Err(
                "NPU not used with the reduced motion search (GPU-only analysis at 1/8)".into(),
            );
        }
        if let Some(reason) = &self.npu_failure {
            return Err(format!(
                "NPU not retried on this engine after an earlier failure: {reason}"
            ));
        }
        self.core()?;
        match self.open_npu(runtime_directory, model_directory, quality) {
            Ok(npu) => {
                self.npu = Some(npu);
                Ok(())
            }
            Err(e) => {
                let reason = format!(
                    "NPU initialization failed ({} context): {e}",
                    quality.name()
                );
                if self.core.as_ref().is_some_and(|c| !c.lost.get()) {
                    self.npu_failure = Some(reason.clone());
                }
                Err(reason)
            }
        }
    }

    /// True while learned synthesis is enabled and has not failed.
    pub fn npu_active(&self) -> bool {
        self.npu.is_some()
    }

    /// Sticky initialization or runtime failure reason of the learned mode.
    pub fn npu_failure(&self) -> Option<&str> {
        self.npu_failure.as_deref()
    }

    /// Model, geometry and output counters while active.
    pub fn npu_description(&self) -> Option<String> {
        self.npu.as_ref().map(|n| {
            format!(
                "NPU learned interpolation, content {}x{} in network {}x{}, {} learned / {} static-Vulkan outputs: {}",
                n.content.0,
                n.content.1,
                n.net.0,
                n.net.1,
                n.neural_outputs,
                n.static_outputs,
                n.worker.description()
            )
        })
    }

    /// Diagnostic only: fail the learned mode deliberately once `count`
    /// learned outputs succeeded (e.g. from
    /// `neural::diagnostic_fail_after_from_env`). Applies to the active and
    /// to a later-enabled session. Logged explicitly.
    pub fn set_npu_fail_after(&mut self, count: Option<u64>) {
        if let Some(n) = count {
            neural::log(&format!(
                "diagnostic: NPU failure injected after {n} learned outputs"
            ));
        }
        self.npu_fail_after = count;
        if let Some(npu) = &mut self.npu {
            npu.fail_after = count;
        }
    }

    fn open_npu(
        &self,
        runtime_directory: &str,
        model_directory: &str,
        quality: SearchQuality,
    ) -> Result<Npu, String> {
        // The session lives on the worker thread; a failure below drops the
        // worker, which joins that thread before returning.
        let worker =
            neural::Worker::open(runtime_directory, model_directory, quality, self.target_fps)?;
        let net = worker.network_size();
        let content = neural::fit_content((self.width, self.height), net);
        let core = self.core()?;
        let d = core.device()?;
        // SAFETY: plain format query on the chosen physical device.
        let features = unsafe {
            core.instance
                .get_physical_device_format_properties(core.physical, FORMAT)
        }
        .optimal_tiling_features;
        if !features.contains(vk::FormatFeatureFlags::TRANSFER_SRC) {
            return Err(format!(
                "R8G8B8A8_UNORM optimal features {features:?} lack TRANSFER_SRC"
            ));
        }
        let hybrid = std::env::var(NPU_HYBRID_ENV).as_deref() != Ok("0");
        let blend = hybrid && std::env::var(NPU_BLEND_ENV).as_deref() != Ok("0");
        let blend_debug = blend && std::env::var(NPU_BLEND_DEBUG_ENV).as_deref() == Ok("1");
        let select = blend && !blend_debug && std::env::var(NPU_SELECT_ENV).as_deref() != Ok("0");
        let seedchk = blend && std::env::var(NPU_SEEDCHK_ENV).as_deref() == Ok("1");
        let flow_dump = std::env::var(NPU_FLOW_DUMP_ENV)
            .ok()
            .filter(|dir| blend && !dir.is_empty());
        let layout = worker
            .staging_layout()
            .filter(|_| std::env::var(NPU_GPU_PACK_ENV).as_deref() != Ok("0"));
        // Zero copy: None when off, else the reason it fell back (filled below).
        let mut zero_copy: Option<Result<(), String>> = match (
            &layout,
            std::env::var(NPU_ZERO_COPY_ENV).as_deref() != Ok("0"),
        ) {
            (Some(_), true) if core.fd_ext.is_some() => Some(Ok(())),
            (Some(_), true) => Some(Err(
                "the device lacks VK_KHR_external_memory_fd / VK_EXT_external_memory_dma_buf"
                    .into(),
            )),
            _ => None,
        };
        let mut gpu = NpuGpu::null();
        // SAFETY: objects are created idle and stored before the next step,
        // so the cleanup below destroys every one on error.
        let result = unsafe {
            (|| -> Result<(), String> {
                gpu.resize_pipeline =
                    core.create_pipeline(NPU_RESIZE_SPIRV.0, NPU_RESIZE_SPIRV.1)?;
                gpu.warp_pipeline = core.create_pipeline(NPU_WARP_SPIRV.0, NPU_WARP_SPIRV.1)?;
                for img in &mut gpu.resize {
                    *img = core.create_image_with(net, NPU_RESIZE_USAGE, "NPU resize target")?;
                }
                gpu.cut_copy =
                    core.create_image_with((1, 1), NPU_RESIZE_USAGE, "NPU cut flag copy")?;
                gpu.flow_a = core.create_image(net, "NPU flow A")?;
                gpu.flow_b = core.create_image(net, "NPU flow B")?;
                gpu.mask = core.create_image(net, "NPU mask")?;
                gpu.mid = core.create_image((3 * net.0, net.1), "NPU midpoint fields")?;
                let content_bytes = content.0 * content.1 * 4;
                let net_bytes = net.0 * net.1 * 4;
                gpu.readback = core.create_host_buffer(
                    3 * content_bytes + 4,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    "NPU readback",
                )?;
                // The GPU unpack writes it as a storage buffer.
                let upload_usage = if layout.is_some() {
                    vk::BufferUsageFlags::STORAGE_BUFFER
                } else {
                    vk::BufferUsageFlags::empty()
                };
                gpu.upload = core.create_host_buffer(
                    6 * net_bytes,
                    vk::BufferUsageFlags::TRANSFER_SRC | upload_usage,
                    "NPU upload",
                )?;
                if hybrid {
                    let coarse = match quality {
                        SearchQuality::Wide => COARSE_WIDE_NPU_SPIRV,
                        SearchQuality::Standard => COARSE_NPU_SPIRV,
                    };
                    gpu.seed_pipeline = core.create_pipeline(NPU_SEED_SPIRV.0, NPU_SEED_SPIRV.1)?;
                    gpu.coarse_npu_pipeline = core.create_pipeline(coarse.0, coarse.1)?;
                    gpu.fine_npu_pipeline =
                        core.create_pipeline(FINE_NPU_SPIRV.0, FINE_NPU_SPIRV.1)?;
                    gpu.cut_points_pipeline =
                        core.create_pipeline(FINE_CUT_POINTS_SPIRV.0, FINE_CUT_POINTS_SPIRV.1)?;
                    gpu.seed = core.create_image(self.levels[0], "hybrid NPU seed")?;
                }
                if blend {
                    let spirv = match (
                        blend_debug,
                        std::env::var(NPU_BLEND_B_ENV).as_deref() != Ok("0"),
                    ) {
                        (false, false) => NPU_BLEND_SPIRV,
                        (true, false) => NPU_BLEND_DEBUG_SPIRV,
                        (false, true) => NPU_BLEND_B_SPIRV,
                        (true, true) => NPU_BLEND_B_DEBUG_SPIRV,
                    };
                    gpu.blend_pipeline = core.create_pipeline(spirv.0, spirv.1)?;
                    gpu.blend_out =
                        core.create_image((self.width, self.height), "blend Vulkan output")?;
                    gpu.flag_tile_pipeline =
                        core.create_pipeline(NPU_FLAG_TILE_SPIRV.0, NPU_FLAG_TILE_SPIRV.1)?;
                    gpu.flag_sum_pipeline =
                        core.create_pipeline(NPU_FLAG_SUM_SPIRV.0, NPU_FLAG_SUM_SPIRV.1)?;
                    let q = self.levels[0];
                    gpu.flag_tiles = core.create_image(
                        (q.0.div_ceil(FLAG_TILE), q.1.div_ceil(FLAG_TILE)),
                        "blend flag tiles",
                    )?;
                    gpu.flag =
                        core.create_image_with((1, 1), NPU_RESIZE_USAGE, "blend pair flag")?;
                    let conf = if seedchk {
                        NPU_FB_CONF_SEEDCHK_SPIRV
                    } else {
                        NPU_FB_CONF_SPIRV
                    };
                    gpu.fb_conf_pipeline = core.create_pipeline(conf.0, conf.1)?;
                    gpu.conf = core.create_image(q, "blend confidence field")?;
                    gpu.region_pipeline =
                        core.create_pipeline(NPU_REGION_SPIRV.0, NPU_REGION_SPIRV.1)?;
                    gpu.region = core.create_image(q, "blend region-filled confidence field")?;
                    if flow_dump.is_some() {
                        for img in &mut gpu.flow_dump {
                            *img = core.create_image_with(q, NPU_RESIZE_USAGE, "flow dump copy")?;
                        }
                        gpu.flow_dump_buf = core.create_host_buffer(
                            3 * q.0 * q.1 * 4,
                            vk::BufferUsageFlags::TRANSFER_DST,
                            "flow dump",
                        )?;
                    }
                }
                if let Some(layout) = &layout {
                    // Host-read memory prefers HOST_CACHED: the static test and
                    // the fallback copy read `rgba`, QNN reads `frames`, the
                    // worker's validation reads `outputs`.
                    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
                    gpu.rgba = core.create_host_buffer_with(
                        PACK_POSITIONS * content_bytes,
                        storage | vk::BufferUsageFlags::TRANSFER_DST,
                        true,
                        "NPU packed sources (RGBA8)",
                    )?;
                    if let Some(Ok(())) = zero_copy {
                        if let Err(e) = gpu.create_staging(core, layout, true) {
                            zero_copy = Some(Err(e));
                        }
                    }
                    if gpu.frames.rpc.is_none() {
                        gpu.create_staging(core, layout, false)?;
                    }
                    gpu.lut = core.create_host_buffer(512, storage, "NPU pack table")?;
                    let lut = gpu.lut.bytes_mut(0, 512)?;
                    for (bytes, half) in lut.as_chunks_mut::<2>().0.iter_mut().zip(layout.table) {
                        bytes.copy_from_slice(&half.to_le_bytes());
                    }
                    gpu.lut.flush(d)?;
                    let bindings: [vk::DescriptorSetLayoutBinding; 5] = std::array::from_fn(|i| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(i as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    });
                    gpu.pack_set_layout = d
                        .create_descriptor_set_layout(
                            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                            None,
                        )
                        .map_err(|e| vkerr("NPU GPU pack: vkCreateDescriptorSetLayout", e))?;
                    let set_layouts = [gpu.pack_set_layout];
                    let ranges = [vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        .size(PACK_PUSH)];
                    gpu.pack_layout = d
                        .create_pipeline_layout(
                            &vk::PipelineLayoutCreateInfo::default()
                                .set_layouts(&set_layouts)
                                .push_constant_ranges(&ranges),
                            None,
                        )
                        .map_err(|e| vkerr("NPU GPU pack: vkCreatePipelineLayout", e))?;
                    gpu.pack_pipeline =
                        core.create_pipeline_on(gpu.pack_layout, "npu_pack", NPU_PACK_SPIRV)?;
                    gpu.unpack_pipeline =
                        core.create_pipeline_on(gpu.pack_layout, "npu_unpack", NPU_UNPACK_SPIRV)?;
                    let sizes = [vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(5)];
                    gpu.pack_pool = d
                        .create_descriptor_pool(
                            &vk::DescriptorPoolCreateInfo::default()
                                .max_sets(1)
                                .pool_sizes(&sizes),
                            None,
                        )
                        .map_err(|e| vkerr("NPU GPU pack: vkCreateDescriptorPool", e))?;
                    gpu.pack_set = d
                        .allocate_descriptor_sets(
                            &vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(gpu.pack_pool)
                                .set_layouts(&set_layouts),
                        )
                        .map_err(|e| vkerr("NPU GPU pack: vkAllocateDescriptorSets", e))?[0];
                    gpu.write_pack_set(d);
                }
                core.begin("enable NPU: initialise images")?;
                let mut internal = vec![
                    gpu.resize[0].image,
                    gpu.resize[1].image,
                    gpu.resize[2].image,
                    gpu.cut_copy.image,
                    gpu.flow_a.image,
                    gpu.flow_b.image,
                    gpu.mask.image,
                    gpu.mid.image,
                ];
                if hybrid {
                    internal.push(gpu.seed.image);
                }
                if blend {
                    internal.extend([
                        gpu.blend_out.image,
                        gpu.flag_tiles.image,
                        gpu.flag.image,
                        gpu.conf.image,
                        gpu.region.image,
                    ]);
                    if flow_dump.is_some() {
                        internal.extend(gpu.flow_dump.iter().map(|img| img.image));
                    }
                }
                core.init_images(&internal, &[]);
                core.submit_wait("enable NPU: initialise images")
            })()
        };
        if let Err(e) = result {
            if !core.lost.get() {
                // SAFETY: nothing was submitted, or the submission completed.
                unsafe { gpu.destroy(d) };
            }
            return Err(e);
        }
        neural::log(&format!(
            "NPU learned interpolation enabled: content {}x{} in {}x{}; {}",
            content.0,
            content.1,
            net.0,
            net.1,
            worker.description()
        ));
        if hybrid {
            neural::log(&format!(
                "hybrid mode ({NPU_HYBRID_ENV}=0 disables): Vulkan outputs with flows seeded by one t=0.5 job per pair"
            ));
        }
        if blend {
            neural::log(&format!(
                "confidence blend ({NPU_BLEND_ENV}=0 disables): flagged pairs also run a learned job per output phase, mixed in where the Vulkan flows are inconsistent{}",
                if blend_debug { format!("; {NPU_BLEND_DEBUG_ENV}=1: weight in alpha") } else { String::new() }
            ));
        }
        if select {
            neural::log(&format!(
                "learned selector ({NPU_SELECT_ENV}=0 disables): a pair with >= {LEARNED_ON} unsure blocks per 1080p field \
                 (>= {LEARNED_OFF} after a selected pair) uses the learned warp of every phase"
            ));
        }
        if seedchk {
            neural::log(&format!(
                "seed check ({NPU_SEEDCHK_ENV}=1): textured blocks whose Vulkan forward vector leaves the seed are also unsure"
            ));
        }
        if let Some(dir) = &flow_dump {
            neural::log(&format!("flow dump ({NPU_FLOW_DUMP_ENV}): level-0 forward, backward flow and seed of every seeded pair to {dir}"));
        }
        let packing = match layout {
            Some(layout) => {
                let staging = |gpu: &NpuGpu| neural::Staging {
                    inputs: gpu.frames.ptr,
                    inputs_len: gpu.frames.size,
                    outputs: gpu.outputs.ptr,
                    slots: neural::STAGING_SLOTS,
                    shared: gpu
                        .frames
                        .shared()
                        .zip(gpu.outputs.shared())
                        .map(|(f, o)| [f, o]),
                };
                // SAFETY (both attaches): the buffers stay mapped (and the
                // rpcmem blocks allocated) until `gpu.destroy`, which every
                // path runs only after the worker was joined (`disable_npu`,
                // engine drop). `Packing` tokens guard the inputs; output
                // slots are touched between take and recycle. A refused
                // attach leaves the worker holding nothing.
                let mut attached = unsafe { worker.attach_staging(staging(&gpu)) };
                let refused = match &attached {
                    Err(e) if gpu.frames.rpc.is_some() => Some(e.clone()),
                    _ => None,
                };
                if let Some(e) = refused {
                    zero_copy = Some(Err(format!("QNN registration: {e}")));
                    // SAFETY: no submission used the buffers; the worker holds no handle.
                    attached = unsafe { gpu.create_staging(core, &layout, false) }.and_then(|()| {
                        // SAFETY: as above.
                        unsafe {
                            gpu.write_pack_set(d);
                            worker.attach_staging(staging(&gpu))
                        }
                    });
                }
                if let Err(e) = attached {
                    // SAFETY: nothing was submitted since the waited initialisation.
                    unsafe { gpu.destroy(d) };
                    return Err(e);
                }
                let binding = match &zero_copy {
                    Some(Ok(())) => format!(
                        "zero copy ({NPU_ZERO_COPY_ENV}=0 disables): rpcmem shared memory imported into Vulkan \
                         (frames {} bytes, output slots {} bytes), every tensor registered with QNN",
                        gpu.frames.rpc.as_ref().map_or(0, rpcmem::Block::size),
                        gpu.outputs.rpc.as_ref().map_or(0, rpcmem::Block::size)
                    ),
                    Some(Err(reason)) => format!("zero copy unavailable ({reason}): QNN binds them as RAW client buffers"),
                    None => format!("zero copy off ({NPU_ZERO_COPY_ENV}=0): QNN binds them as RAW client buffers"),
                };
                neural::log(&format!(
                    "GPU pack ({NPU_GPU_PACK_ENV}=0 disables): {PACK_POSITIONS} packed source positions (rgba {:?}, frames {:?}), \
                     {} mapped output slots ({:?}); {binding}",
                    gpu.rgba.flags,
                    gpu.frames.flags,
                    neural::STAGING_SLOTS,
                    gpu.outputs.flags
                ));
                Some(Packing {
                    layout,
                    held: [None; PACK_POSITIONS],
                    tokens: std::array::from_fn(|_| Arc::new(())),
                    busy: 0,
                })
            }
            None => {
                neural::log(&format!(
                    "GPU pack off ({}): CPU pack and unpack",
                    if worker.staging_layout().is_some() {
                        "disabled"
                    } else {
                        "not an FP16 NCHW signature"
                    }
                ));
                None
            }
        };
        Ok(Npu {
            worker,
            gpu,
            net,
            content,
            cache: Vec::with_capacity(RING),
            packing,
            cut: None,
            fail_after: self.npu_fail_after,
            bounded_wait: hybrid
                && tuning_option("SMOOTH_NPU_DEADLINE", c"debug.smooth.npu_deadline") != Some(b'0'),
            deadline: None,
            gpu_pair: None,
            misses: 0,
            bypassed: 0,
            neural_outputs: 0,
            static_outputs: 0,
            cut_outputs: 0,
            fields: None,
            pair_inferences: 0,
            hybrid,
            seeded: None,
            hybrid_outputs: 0,
            seeded_pairs: 0,
            blend,
            blend_mid: None,
            region: None,
            blend_outputs: 0,
            blend_flag: None,
            blend_debug,
            flag_pairs: 0,
            flagged_pairs: 0,
            governed_pairs: 0,
            phase_mark: [0; 3],
            select,
            seedchk,
            flow_dump,
            learned: None,
            learned_prev: None,
            learned_outputs: 0,
            learned_pairs: 0,
        })
    }

    /// Disables the learned mode for good after a model failure: cancels
    /// queued jobs and joins the worker first. The device is idle (every
    /// submission was waited for), so its objects go now.
    fn disable_npu(&mut self, mut npu: Npu, reason: String) {
        npu.worker.shutdown();
        let reason = format!(
            "NPU disabled after {} learned outputs, continuing with Vulkan: {reason}",
            npu.neural_outputs
        );
        neural::log(&format!("{reason} [{}]", npu.counts()));
        if let Some(core) = self.core.as_ref().filter(|c| !c.lost.get()) {
            if let Ok(d) = core.device() {
                // SAFETY: no submission is pending.
                unsafe { npu.gpu.destroy(d) };
            }
        }
        drop(npu);
        self.npu_failure = Some(reason);
    }

    fn core(&self) -> Result<&Core, String> {
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        core.require_alive()?;
        Ok(core)
    }

    /// The owning EGL context for a GL engine; only a live core for a
    /// Vulkan-only one ([`new_shared`](Self::new_shared)).
    fn require_owner(&self, op: &str) -> Result<(), String> {
        if self.egl.is_none() {
            return self.core().map(|_| ());
        }
        self.require_context(op)
    }

    fn require_context(&self, op: &str) -> Result<(), String> {
        self.core()?;
        if self.egl.is_none() {
            return Err(format!("{op}: Vulkan-only engine has no GL context"));
        }
        // SAFETY: plain EGL/GL queries.
        let current = unsafe { eglGetCurrentContext() };
        if current.is_null() || current != self.gl_context {
            return Err(format!(
                "{op}: owning EGL context {:?} is not current (current {current:?})",
                self.gl_context
            ));
        }
        // SAFETY: glGetString returns null or a static string.
        if unsafe { gl::glGetString(gl::VERSION) }.is_null() {
            return Err(format!("{op}: no current GLES context"));
        }
        check_pending(op)
    }

    // --- temporal logic: mirrors motion.rs -------------------------------

    fn validate_input(&self, pts: i64) -> Result<(), String> {
        if self.ended {
            return Err("input supplied after end".into());
        }
        if self.last_pts.is_some_and(|last| pts <= last) {
            return Err(format!(
                "non-increasing input timestamp: previous={:?} current={pts}",
                self.last_pts
            ));
        }
        Ok(())
    }

    fn commit(&mut self, slot: usize, pts: i64) {
        self.last_output = None;
        let s = &mut self.slots[slot];
        s.frame = Some(self.queued);
        s.pyramid = false;
        self.queued += 1;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts);
        }
        self.last_pts = Some(pts);
    }

    /// Source position of output `index`: (lower source, fraction), with
    /// near-integer positions snapped to exact source times.
    fn position(&self, index: i64) -> (u64, f64) {
        let pos =
            self.origin.1 + (index - self.origin.0) as f64 * self.source_fps / self.target_fps;
        let nearest = pos.round();
        if (pos - nearest).abs() <= EXACT_EPSILON {
            return (nearest as u64, 0.0);
        }
        let base = pos.floor();
        (base as u64, pos - base)
    }

    /// Time of output `index` in microseconds after the first source.
    fn output_us(&self, index: i64) -> f64 {
        (self.origin.2 + (index - self.origin.0) as f64 * 1_000_000.0 / self.target_fps).round()
    }

    /// Whether output `index`, an interpolated phase of source pair `pair`,
    /// is generated at the current level ([`GENERATED_LEVELS`]); the pair's
    /// outputs are those from the rate origin on.
    fn generated(&self, index: i64, pair: u64) -> bool {
        self.generated_at(self.generated_level, index, pair)
    }

    /// [`generated`](Self::generated) at `level`.
    fn generated_at(&self, level: u8, index: i64, pair: u64) -> bool {
        if level == 0 {
            return true;
        }
        let step = self.target_fps / self.source_fps;
        let guess = self.origin.0 + ((pair as f64 - self.origin.1) * step).floor() as i64 - 1;
        let mut i = guess.max(self.origin.0);
        while self.position(i).0 < pair {
            i += 1;
        }
        let mut phases = Vec::new();
        loop {
            let (base, frac) = self.position(i);
            if base != pair {
                break;
            }
            if frac > 0.0 {
                phases.push((i, (frac - 0.5).abs()));
            }
            i += 1;
        }
        let m = phases.len();
        let keep = match level {
            1 => (3 * m).div_ceil(4),
            2 => m.div_ceil(2),
            _ => 1,
        };
        let Some(&(_, own)) = phases.iter().find(|p| p.0 == index) else {
            return true;
        };
        let rank = phases
            .iter()
            .filter(|p| p.1 < own || (p.1 == own && p.0 < index))
            .count();
        rank < keep
    }

    /// Sets the generated-frame level ([`GENERATED_LEVELS`]) from the next
    /// output on.
    pub fn set_generated_level(&mut self, level: u8) -> Result<(), String> {
        if level >= GENERATED_LEVELS {
            return Err(format!(
                "generated level {level} out of range 0..{GENERATED_LEVELS}"
            ));
        }
        self.generated_level = level;
        Ok(())
    }

    /// The ladder's performance hint rule ([`crate::hint::Hint::rule`]).
    pub fn cost_limited(&mut self, limited: bool, reason: &str) {
        self.hint.rule(limited, reason);
    }

    /// A ladder window of the debug rung hold ended: with pass timing on, logs
    /// the per-pass GPU times since the previous one (`pass_timing hold <label> ...`).
    pub fn hold_window(&self, label: &str) {
        if let Some(t) = self.core.as_ref().and_then(|c| c.timing.as_ref()) {
            for line in t.hold_lines(label) {
                neural::log(&line);
            }
        }
    }

    /// The display surface was lost (`true`) or is back (`false`): the hint session closes meanwhile.
    pub fn pause_hint(&mut self, paused: bool) {
        self.hint.pause(paused);
        if let Some(w) = &mut self.neon {
            w.pause(paused);
        }
    }

    /// One output's cost into the governor and, for a generated output,
    /// the cost model and its process-wide memory.
    fn add_cost(&mut self, cost: Duration, generated: bool) {
        self.last_generated = generated;
        player_gpu_add(cost, 1);
        // Only GPU-only outputs feed the cost model: NPU outputs include worker waits.
        if self.governor.add(cost, generated && self.npu.is_none()) {
            cost_memory_put(self.cost_key, self.governor.cost);
        }
    }

    /// The governor's average wall time per source pair at the current output rate in
    /// microseconds (NPU included); `None` before the first finished pair.
    pub fn governor_pair_us(&self) -> Option<f64> {
        self.governor.ewma_us
    }

    /// Predicted engine time per source pair in microseconds at output rate
    /// `fps` and the current generated level, from the measured
    /// cost model: `first + (generated - 1) x extra` per pair with a generated
    /// output. `None` with the NPU (its time is shared with a worker), before
    /// [`COST_MIN_SAMPLES`] measured outputs, or when a needed term is unknown.
    pub fn predicted_pair_us(&self, fps: f64) -> Option<f64> {
        if self.npu.is_some() {
            return None;
        }
        if self.low {
            return self.low_search_pair_us(fps);
        }
        self.predict(self.governor.cost, fps)
    }

    /// Predicted time per source pair at `fps` with the reduced motion search
    /// ([`enable_low_search`](Self::enable_low_search)): its own
    /// measurement once it has [`COST_MIN_SAMPLES`], before that the normal
    /// model with the analysis part scaled by [`LOW_SEARCH_ANALYSIS_SHARE`].
    /// `None` with the NPU or while the normal model has too few samples.
    pub fn low_search_pair_us(&self, fps: f64) -> Option<f64> {
        if self.npu.is_some() {
            return None;
        }
        let (w, h, wide, _) = self.cost_key;
        let (measured, normal) = if self.low {
            (self.governor.cost, cost_memory_get((w, h, wide, 0)))
        } else {
            (cost_memory_get((w, h, wide, 1)), self.governor.cost)
        };
        if measured.samples >= COST_MIN_SAMPLES {
            return self.predict(measured, fps);
        }
        let first = normal.first_us?;
        let extra = normal
            .extra_us
            .unwrap_or(LOW_SEARCH_EXTRA_SHARE * first)
            .min(first);
        let prior = CostModel {
            first_us: Some(extra + (first - extra) * LOW_SEARCH_ANALYSIS_SHARE),
            extra_us: Some(extra),
            samples: normal.samples,
        };
        self.predict(prior, fps)
    }

    /// Whether the last rendered output was a generated one: its cost is in the
    /// cost model; a false one (a source shown or a shed repeat, a copy) is not.
    pub fn last_output_generated(&self) -> bool {
        self.last_generated
    }

    /// The source rate and the generated level (for the fixed-work prediction).
    pub fn rate_and_level(&self) -> (f64, u8) {
        (self.source_fps, self.generated_level)
    }

    /// The current search's measured cost (read by the performance test):
    /// `(first_us, extra_us, measured outputs, npu active)`, NaN for an unmeasured term.
    pub fn cost_model(&self) -> (f64, f64, u32, bool) {
        let c = self.governor.cost;
        (
            c.first_us.unwrap_or(f64::NAN),
            c.extra_us.unwrap_or(f64::NAN),
            c.samples,
            self.npu.is_some(),
        )
    }

    /// [`predicted_pair_us`](Self::predicted_pair_us) from `model`.
    fn predict(&self, model: CostModel, fps: f64) -> Option<f64> {
        if !fps.is_finite() || fps < self.source_fps {
            return None;
        }
        if model.samples < COST_MIN_SAMPLES {
            return None;
        }
        let (generated, with_any) = generated_per_pair(self.source_fps, fps, self.generated_level);
        if with_any <= 0.0 {
            return Some(0.0);
        }
        let first = model.first_us?;
        let extra_outputs = (generated - with_any).max(0.0);
        let lower_bound = with_any * first;
        if extra_outputs <= 0.0 {
            return Some(lower_bound);
        }
        match model.extra_us {
            Some(extra) => Some(lower_bound + extra_outputs * extra),
            // Further outputs unmeasured (a degraded governor generates one per
            // pair): the first outputs alone are a lower bound, conclusive only
            // when already over the whole interval.
            None => (lower_bound > COST_LOWER_BOUND_SHARE * self.source_interval_us())
                .then_some(lower_bound),
        }
    }

    /// Source frame interval in microseconds.
    pub fn source_interval_us(&self) -> f64 {
        1_000_000.0 / self.source_fps
    }

    /// From the next render on, a generated output is written straight into
    /// the caller's output texture: on first use its storage becomes an own
    /// AHB (name and sampling parameters kept). The caller must report a
    /// texture it deletes with [`forget_output`](Self::forget_output) before
    /// the name can be reused. The storage outlives this engine as the
    /// texture's EGLImage sibling.
    pub fn adopt_outputs(&mut self) {
        self.adopt = true;
    }

    /// Drops the adoption of `texture`, which the caller is about to delete.
    pub fn forget_output(&mut self, texture: u32) -> Result<(), String> {
        self.require_context("forget_output")?;
        if let Some(i) = self.targets.iter().position(|t| t.texture == texture) {
            self.last_output = None;
            let mut target = self.targets.remove(i);
            let device = self.core.as_ref().and_then(|c| c.device.clone());
            // SAFETY: renders wait for their submits, so the device no longer uses it.
            unsafe { target.destroy(device.as_ref(), self.egl.as_ref(), &self.ahb, true) };
        }
        Ok(())
    }

    /// Index in `targets` of the adopted `texture`, adopting it on first use.
    fn adopt_target(&mut self, texture: u32) -> Result<usize, String> {
        if let Some(i) = self.targets.iter().position(|t| t.texture == texture) {
            return Ok(i);
        }
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        let _guard = StateGuard::enter(true);
        // SAFETY: owning context current (checked by the caller); the new image
        // is idle and stored before any further step.
        unsafe {
            let mut target = create_shared(
                core,
                &self.ahb,
                self.egl.as_ref(),
                self.width,
                self.height,
                "adopt output",
                Some(texture),
            )?;
            let initialised = core.begin("adopt output: initialise image").and_then(|()| {
                core.init_images(&[], &[target.image]);
                core.submit_wait("adopt output: initialise image")
            });
            if let Err(e) = initialised {
                if core.lost.get() {
                    // The submit may still run: quarantined with the lost engine.
                    self.targets.push(target);
                } else {
                    let device = core.device.clone();
                    target.destroy(device.as_ref(), self.egl.as_ref(), &self.ahb, true);
                }
                return Err(e);
            }
            self.targets.push(target);
        }
        Ok(self.targets.len() - 1)
    }

    /// The image the current render writes: the adopted target or the shared output.
    fn out(&self) -> Result<Out, String> {
        let shared = match (self.target, self.external) {
            (Some(i), _) => &self.targets[i],
            (None, Some((image, view))) => {
                return Ok(Out {
                    image,
                    view,
                    texture: 0,
                })
            }
            (None, None) => self
                .output
                .as_ref()
                .ok_or("render: shared output missing")?,
        };
        Ok(Out {
            image: shared.image,
            view: shared.view,
            texture: shared.texture,
        })
    }

    /// Changes the output rate from output `index` on, which must be the next
    /// output. It moves to the first source frame at or after its current position,
    /// so an integer rate ratio keeps exact phases. Requires a finite
    /// `target_fps >= source_fps`. Returns the new origin time in microseconds after
    /// the first source.
    pub fn retarget(&mut self, target_fps: f64, index: i64) -> Result<f64, String> {
        if index != self.next_output {
            return Err(format!(
                "retarget at output {index}, next output is {}",
                self.next_output
            ));
        }
        if !target_fps.is_finite() || target_fps < self.source_fps {
            return Err(format!(
                "invalid retarget rate {target_fps} for source {}",
                self.source_fps
            ));
        }
        let pos =
            self.origin.1 + (index - self.origin.0) as f64 * self.source_fps / self.target_fps;
        let us = self.origin.2 + (index - self.origin.0) as f64 * 1_000_000.0 / self.target_fps;
        let source = if (pos - pos.round()).abs() <= EXACT_EPSILON {
            pos.round()
        } else {
            pos.ceil()
        };
        let us = us + (source - pos) * 1_000_000.0 / self.source_fps;
        self.origin = (index, source, us);
        if self.target_fps != target_fps {
            if let Some(w) = &mut self.neon {
                w.retarget(self.source_fps, self.target_fps, target_fps);
            }
        }
        self.target_fps = target_fps;
        Ok(us)
    }

    fn slot_of(&self, frame: u64) -> Result<usize, String> {
        self.slots
            .iter()
            .position(|s| s.frame == Some(frame))
            .ok_or_else(|| format!("source {frame} is not retained (queued {})", self.queued))
    }

    /// Returns a slot whose frame is no longer needed, allocating up to
    /// [`RING`] shared slots. Must run inside a [`StateGuard`].
    fn acquire_slot(&mut self) -> Result<usize, String> {
        let low = self.position(self.next_output).0;
        if let Some(i) = self
            .slots
            .iter()
            .position(|s| s.frame.is_none_or(|f| f < low) && Rc::strong_count(&s.src) == 1)
        {
            self.slots[i].frame = None;
            self.slots[i].pyramid = false;
            if let Some(npu) = &mut self.npu {
                npu.forget(i);
            }
            return Ok(i);
        }
        if self.slots.len() >= RING {
            return Err(format!(
                "source ring full: all {RING} retained sources are still needed (next output {} needs source {low}); render before queueing more",
                self.next_output
            ));
        }
        let slot = self.new_slot()?;
        self.slots.push(slot);
        Ok(self.slots.len() - 1)
    }

    /// `output`: the caller's GL texture; None: [`render_into`](Self::render_into).
    fn produce(
        &mut self,
        index: i32,
        output: Option<u32>,
        readback: Option<&mut [u8]>,
        direct: Option<&mut Option<Rc<Shared>>>,
    ) -> Result<bool, String> {
        let tail = index == crate::FINAL_SOURCE && self.ended;
        if !tail && i64::from(index) != self.next_output {
            return Err(format!(
                "output requested out of sequence: requested={index} next={}",
                self.next_output
            ));
        }
        // SAFETY: plain query on the current context.
        if let Some(output) = output.filter(|&o| o == 0 || unsafe { gl::glIsTexture(o) } == 0) {
            return Err(format!("render: output {output} is not a texture"));
        }
        self.core()?;
        // Media3's output bound uses actual source PTS, which can differ slightly from
        // the nominal source clock. After end, clamp future sampling to the final frame
        // while still refusing target timestamps beyond the actual final source PTS.
        let (Some(first_pts), Some(last_pts)) = (self.first_pts, self.last_pts) else {
            return Ok(false);
        };
        let output_us = self.output_us(self.next_output);
        let duration_us = (i128::from(last_pts) - i128::from(first_pts)) as f64;
        if (output_us > duration_us) != tail {
            return Ok(false);
        }
        let (mut base, mut frac) = self.position(self.next_output);
        let last = if frac > 0.0 { base + 1 } else { base };
        if tail || last >= self.queued {
            if !self.ended {
                return Ok(false);
            }
            base = self.queued - 1;
            frac = 0.0;
        }
        let a = self.slot_of(base)?;
        let b = if frac > 0.0 {
            Some(self.slot_of(base + 1)?)
        } else {
            None
        };

        // Governor: the previous pair is finished once an output of another
        // pair starts; its cost then counts before this pair's flag decision.
        if let Some(second) = self.governor.begin_output(base) {
            let counts = match &self.npu {
                Some(npu) => [
                    npu.flagged_pairs,
                    npu.learned_pairs,
                    npu.governed_pairs,
                    npu.worker.executes(),
                ],
                None => [0; 4],
            };
            let mut stages = self.profile.window();
            if let Some(npu) = &mut self.npu {
                let now = npu.worker.phase_us();
                for (i, name) in ["npu_pack", "npu_infer", "npu_unpack"].iter().enumerate() {
                    stages.0.push_str(&format!(
                        " {}={:.1}",
                        name,
                        now[i].saturating_sub(npu.phase_mark[i]) as f64 / 1000.0
                    ));
                }
                npu.phase_mark = now;
            }
            neural::log(&self.governor.window_line(
                second,
                counts,
                self.generated_level,
                self.target_fps,
                stages,
            ));
            if let Some(t) = self.core.as_ref().and_then(|c| c.timing.as_ref()) {
                for line in t.window_lines(second) {
                    neural::log(&line);
                }
            }
            if let Some(line) = self.hint.window_line(second) {
                neural::log(&line);
            }
        }
        // Performance hint: a new pair reports the finished one before any work.
        self.hint.begin_output(base);
        // Pair cost of this output: from here to the end of the copy below.
        let started = Instant::now();
        // Generated level: an output that is not generated shows its nearest source.
        let mut shed = b.is_some() && !self.generated(self.next_output, base);
        // Cost governor without the NPU: a degraded engine
        // generates one output per pair (level 3) until it recovers.
        if b.is_some()
            && !shed
            && self.npu.is_none()
            && self.governor.degraded
            && !self.generated_at(3, self.next_output, base)
        {
            shed = true;
            self.governor.window_governed_repeats += 1;
        }
        self.governor.window_repeats += u64::from(shed);
        // The image this output ends up in on the Vulkan side (for `present`).
        self.last_output = None;
        let mut shown_slot = a;
        let mut shown = (self.slots[a].src.image, self.slots[a].src.view);
        let source = match b {
            None => Some(self.slots[a].src.texture),
            Some(b) if shed => {
                shown_slot = if frac < 0.5 { a } else { b };
                let s = &self.slots[shown_slot].src;
                shown = (s.image, s.view);
                Some(s.texture)
            }
            Some(b) => {
                if let (true, Some(output)) = (self.adopt, output) {
                    self.target = Some(self.adopt_target(output)?);
                    // Media3 may still read this texture from its last use:
                    // the finish before the submit orders that read first.
                    self.gl_dirty = true;
                }
                let result = self.synthesize(base, a, b, frac as f32);
                let written = self.out();
                let adopted = self.target.take().is_some();
                result?;
                let written = written?;
                shown = (written.image, written.view);
                if adopted {
                    None
                } else {
                    Some(written.texture)
                }
            }
        };
        if let Some(output) = output {
            {
                let _guard = StateGuard::enter(true);
                if let Some(source) = source {
                    self.gl_dirty = true;
                    self.copy_gl(source, output, "render: copy shared output")?;
                }
                let cost = started.elapsed();
                self.add_cost(cost, b.is_some() && !shed);
                self.hint.output(cost);
                if let Some(rgba) = readback {
                    self.read_back(output, rgba)?;
                }
            }
            check("render: restore GL state")?;
        } else {
            let (image, view) = self.external.ok_or("render_into: no target image")?;
            if let Some(lease) = direct.filter(|_| b.is_none() || shed) {
                *lease = Some(Rc::clone(&self.slots[shown_slot].src));
            } else if shown.0 != image {
                let core = self.core()?;
                // SAFETY: both are own shared images of this size resting in FOREIGN/GENERAL.
                unsafe {
                    core.copy_shared(
                        shown.0,
                        image,
                        self.width as u32,
                        self.height as u32,
                        "render_into: copy source",
                    )?
                };
                shown = (image, view);
            }
            let cost = started.elapsed();
            self.add_cost(cost, b.is_some() && !shed);
            self.hint.output(cost);
        }
        self.last_output = Some((self.next_output, shown.0, shown.1));
        self.next_output += 1;
        Ok(true)
    }

    // --- Vulkan work ------------------------------------------------------

    /// Interpolated output into the shared output image: learned while the
    /// NPU is active, otherwise (and on the adaptive static choice or a model
    /// failure, for this very output) the existing passes.
    fn synthesize(&mut self, base: u64, a: usize, b: usize, t: f32) -> Result<(), String> {
        let started = self.profile.start();
        let result = self.synthesize_inner(base, a, b, t);
        self.profile.end(Stage::Synthesize, started);
        result
    }

    fn synthesize_inner(&mut self, base: u64, a: usize, b: usize, t: f32) -> Result<(), String> {
        if let Some(mut npu) = self.npu.take() {
            if npu.bounded_wait {
                // A late seed or phase commits the rest of the pair to Vulkan.
                // Do not pay another wait while an obsolete job still owns the NPU.
                if npu.gpu_pair == Some(base)
                    || (npu.gpu_pair.is_some() && npu.worker.running_before(base))
                {
                    npu.gpu_pair = Some(base);
                    npu.worker.retain(|job| job.frames.0 > base);
                    npu.bypassed += 1;
                    self.npu = Some(npu);
                    return self.interpolate(base, a, b, t);
                }
                npu.gpu_pair = None;
                // A seed serves a source pair even at high output rates. Leave
                // the rest of the source interval for Vulkan and presentation.
                npu.deadline = Some(
                    Instant::now() + Duration::from_secs_f64((0.60 / self.source_fps).min(0.024)),
                );
            }
            match self.interpolate_npu(&mut npu, base, a, b, t) {
                Err(NpuError::Late(key)) => {
                    npu.misses += 1;
                    npu.bypassed += 1;
                    npu.gpu_pair = Some(base);
                    npu.worker.retain(|job| job.frames.0 > base);
                    if npu.misses.is_power_of_two() {
                        neural::log(&format!("NPU deadline missed frames={:?} phase={} source={} target={} misses={} using Vulkan", key.frames, key.t(), self.source_fps, self.target_fps, npu.misses));
                    }
                    self.npu = Some(npu);
                }
                Ok(NpuStep::Done) => {
                    npu.neural_outputs += 1;
                    self.npu = Some(npu);
                    return Ok(());
                }
                Ok(NpuStep::Hybrid) => {
                    npu.hybrid_outputs += 1;
                    self.npu = Some(npu);
                    return Ok(());
                }
                Ok(NpuStep::UseVulkan) => {
                    npu.static_outputs += 1;
                    self.npu = Some(npu);
                }
                Err(NpuError::Gpu(e)) => {
                    self.npu = Some(npu);
                    return Err(e);
                }
                Err(NpuError::Model(reason)) => self.disable_npu(npu, reason),
            }
        }
        self.interpolate(base, a, b, t)
    }

    /// Learned output in two submissions: the analysis (and resizes) first, then
    /// the field upload and warp. Between them the output waits, bounded, only for
    /// the results it needs, so the worker can run ahead on the next pair. The
    /// backward flow is left to a Vulkan fallback because the learned warp never
    /// reads it.
    fn interpolate_npu(
        &mut self,
        npu: &mut Npu,
        base: u64,
        a: usize,
        b: usize,
        t: f32,
    ) -> Result<NpuStep, NpuError> {
        if npu.hybrid {
            return self.interpolate_npu_hybrid(npu, base, a, b, t);
        }
        let gpu = NpuError::Gpu;
        let (Some(frame_a), Some(frame_b)) = (self.slots[a].frame, self.slots[b].frame) else {
            return Err(gpu("render: interpolation sources are not retained".into()));
        };
        self.finish_gl().map_err(gpu)?;
        let need_a = !self.slots[a].pyramid;
        let need_b = !self.slots[b].pyramid;
        let need_pair = self.pair != Some(base);
        if need_pair {
            self.pair = None;
            self.pair_bwd = None;
            // The analysis below recomputes the forward flow unseeded.
            npu.seeded = None;
        }
        // B of the next pair: only a queued, retained source (never past EOS).
        let lookahead = (base + 2 < self.queued)
            .then(|| self.slot_of(base + 2).ok())
            .flatten()
            .map(|slot| (slot, base + 2));
        let misses: Vec<(usize, u64)> = [(a, frame_a), (b, frame_b)]
            .into_iter()
            .chain(lookahead)
            .filter(|&(slot, frame)| npu.resized(slot, frame).is_none())
            .collect();
        let (cw, ch) = npu.content;
        let region = cw * ch * 4;
        let full = (self.width, self.height);
        let readback = need_pair || !misses.is_empty();
        let plan = npu.plan_resized(&misses);
        if need_a || need_b || readback {
            let started = self.profile.start();
            let core = self.core().map_err(gpu)?;
            let d = core.device().map_err(gpu)?;
            let mut shared = vec![self.slots[a].src.image, self.slots[b].src.image];
            shared.extend(
                misses
                    .iter()
                    .filter(|&&(slot, _)| slot != a && slot != b)
                    .map(|&(slot, _)| self.slots[slot].src.image),
            );
            // SAFETY: recording into the idle own command buffer; every view
            // belongs to a live image in GENERAL (shared ones acquired here).
            unsafe {
                core.begin("render: NPU analysis").map_err(gpu)?;
                core.ownership(&shared, true);
                if need_a {
                    self.record_pyramid(core, a).map_err(gpu)?;
                }
                if need_b {
                    self.record_pyramid(core, b).map_err(gpu)?;
                }
                if need_pair {
                    // Forward flow + cut only: the learned warp never reads
                    // the backward flow. A Vulkan fallback adds it lazily.
                    self.record_pair(core, a, b, false, None).map_err(gpu)?;
                }
                let push = Push::new(&[dims(full), inv(full), dims(npu.content)], 0.0);
                for (r, &(slot, _)) in misses.iter().enumerate() {
                    let input = [nearest(self.slots[slot].src.view)];
                    let target = npu.gpu.resize[r].view;
                    core.dispatch_pipeline(
                        npu.gpu.resize_pipeline,
                        &input,
                        self.dummy.view,
                        target,
                        npu.content,
                        &push,
                        "NPU source resize",
                    )
                    .map_err(gpu)?;
                }
                if need_pair {
                    // A 1:1 resize is an exact texel copy (single tap at the centre).
                    let one = (1, 1);
                    let push = Push::new(&[dims(one), inv(one), dims(one)], 0.0);
                    core.dispatch_pipeline(
                        npu.gpu.resize_pipeline,
                        &[nearest(self.cut.view)],
                        self.dummy.view,
                        npu.gpu.cut_copy.view,
                        one,
                        &push,
                        "NPU cut flag copy",
                    )
                    .map_err(gpu)?;
                }
                if readback {
                    core.memory_barrier(
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                    npu.gpu
                        .record_copy_out(
                            core,
                            &plan,
                            npu.content,
                            npu.packing.as_ref().map(|p| &p.layout),
                        )
                        .map_err(gpu)?;
                    if need_pair {
                        let copy = buffer_image_copy((3 * region) as u64, (1, 1));
                        d.cmd_copy_image_to_buffer(
                            core.command,
                            npu.gpu.cut_copy.image,
                            vk::ImageLayout::GENERAL,
                            npu.gpu.readback.buffer,
                            &[copy],
                        );
                    }
                    core.memory_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::HOST_READ,
                    );
                }
                core.ownership(&shared, false);
                core.submit_wait("render: NPU analysis").map_err(gpu)?;
            }
            self.profile.end(Stage::Analysis, started);
        }
        // Pyramids, forward flow and cut are now current, also for a fallback
        // of this output. `pair_bwd` is untouched: still None after a fresh
        // pair, or Some(base) if an earlier Vulkan output of this pair made it.
        self.slots[a].pyramid = true;
        self.slots[b].pyramid = true;
        self.pair = Some(base);
        if readback {
            let started = self.profile.start();
            let core = self.core().map_err(gpu)?;
            let d = core.device().map_err(gpu)?;
            // SAFETY: the submission writing the buffers was waited for.
            unsafe {
                npu.gpu.readback.invalidate(d).map_err(gpu)?;
                npu.gpu.rgba.invalidate(d).map_err(gpu)?;
                npu.gpu.frames.invalidate(d).map_err(gpu)?;
            }
            npu.store_resized(&misses, &plan).map_err(gpu)?;
            if need_pair {
                // SAFETY: as above. The cut shader writes 0 or 1; the warps test > 0.5.
                let texel = unsafe { npu.gpu.readback.bytes_mut(3 * region, 4) }.map_err(gpu)?;
                npu.cut = Some(((frame_a, frame_b), texel[0] >= 128));
            }
            self.profile.end(Stage::AnalysisCopyOut, started);
        }

        let model = NpuError::Model;
        let (Some(pixels_a), Some(pixels_b)) = (npu.resized(a, frame_a), npu.resized(b, frame_b))
        else {
            return Err(model("resized source cache missing".into()));
        };
        if pixels_a == pixels_b {
            // Static pair: small learned flow biases would distort a static
            // textured scene; the existing passes keep it exact.
            self.schedule_npu(npu, base, false);
            return Ok(NpuStep::UseVulkan);
        }
        if let Some(n) = npu.fail_after {
            if npu.neural_outputs + npu.hybrid_outputs >= n {
                return Err(model(format!(
                    "diagnostic {}={n}: injected failure after {n} learned outputs",
                    neural::FAIL_AFTER_ENV
                )));
            }
        }
        // A failure of any job (also a lookahead one) disables the NPU here.
        if let Some(reason) = npu.worker.failure() {
            return Err(model(reason));
        }
        let key = (frame_a, frame_b);
        // The warp keeps the nearest original on a cut and reads no field:
        // cancel this pair's queued jobs and wait for none.
        let cut = npu.cut == Some((key, true));
        if cut {
            npu.worker.retain(|k| k.frames != key);
        }
        self.schedule_npu(npu, base, cut);
        let (nw, nh) = npu.net;
        let net_bytes = nw * nh * 4;
        // Midpoint fields once per source pair, keyed by the actual frames.
        let fresh = MIDPOINT_MIX && !cut && npu.fields != Some(key);
        // Shuffles of mapped fields into `upload`, and the fields to hand
        // back once the submission reading them was waited for.
        let mut unpacks = Vec::new();
        let mut taken = Vec::new();
        if !cut {
            let timeout = Duration::from_nanos(NPU_RESULT_TIMEOUT_NS);
            let mid_key = neural::JobKey::new(key, 0.5);
            let phase_key = neural::JobKey::new(key, t);
            let started = self.profile.start();
            let mid = if fresh {
                Some(npu.worker.take(mid_key, timeout).map_err(model)?)
            } else {
                None
            };
            // A phase of exactly 0.5 is the midpoint job itself.
            let phase = if fresh && phase_key == mid_key {
                None
            } else {
                Some(npu.worker.take(phase_key, timeout).map_err(model)?)
            };
            self.profile.end(Stage::TakeLearned, started);
            let Some(fields) = phase.as_ref().or(mid.as_ref()) else {
                return Err(model("NPU phase fields missing".into()));
            };
            if fresh {
                npu.fields = None;
                npu.pair_inferences += 1;
            }
            let packed = npu.packing.is_some();
            unpacks.push(stage_fields(&mut npu.gpu, packed, npu.net, fields, 0, 3)?);
            if let Some(m) = &mid {
                unpacks.push(stage_fields(
                    &mut npu.gpu,
                    packed,
                    npu.net,
                    m,
                    3 * net_bytes,
                    3,
                )?);
            }
            taken.extend(phase.into_iter().chain(mid));
        }

        self.finish_gl().map_err(gpu)?;
        let core = self.core().map_err(gpu)?;
        let d = core.device().map_err(gpu)?;
        let output = self.out().map_err(gpu)?;
        let (sa, sb) = (&self.slots[a], &self.slots[b]);
        let shared = [sa.src.image, sb.src.image, output.image];
        let started = self.profile.start();
        // SAFETY: as above; the host writes are flushed before the submission.
        unsafe {
            npu.gpu.upload.flush(d).map_err(gpu)?;
            npu.gpu.outputs.flush(d).map_err(gpu)?;
            core.begin("render: NPU warp").map_err(gpu)?;
            npu.record_unpacks(core, &unpacks).map_err(gpu)?;
            if !cut {
                for (r, img) in [npu.gpu.flow_a, npu.gpu.flow_b, npu.gpu.mask]
                    .iter()
                    .enumerate()
                {
                    let copy = buffer_image_copy((r * net_bytes) as u64, npu.net);
                    d.cmd_copy_buffer_to_image(
                        core.command,
                        npu.gpu.upload.buffer,
                        img.image,
                        vk::ImageLayout::GENERAL,
                        &[copy],
                    );
                }
            }
            if fresh {
                // Cached otherwise: the barrier of the earlier waited
                // submission made them visible and nothing writes them until
                // the next fresh pair.
                for r in 0..3 {
                    let copy = buffer_image_copy(((3 + r) * net_bytes) as u64, npu.net)
                        .image_offset(vk::Offset3D {
                            x: (r * nw) as i32,
                            y: 0,
                            z: 0,
                        });
                    d.cmd_copy_buffer_to_image(
                        core.command,
                        npu.gpu.upload.buffer,
                        npu.gpu.mid.image,
                        vk::ImageLayout::GENERAL,
                        &[copy],
                    );
                }
            }
            core.memory_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
            core.ownership(&shared, true);
            let inputs = [
                nearest(sa.src.view),
                nearest(sb.src.view),
                nearest(npu.gpu.flow_a.view),
                nearest(npu.gpu.flow_b.view),
                nearest(npu.gpu.mask.view),
                nearest(self.cut.view),
                nearest(npu.gpu.mid.view),
            ];
            let push = Push::new(&[dims(full), inv(full), dims(npu.content), inv(npu.net)], t);
            core.dispatch_pipeline(
                npu.gpu.warp_pipeline,
                &inputs,
                self.dummy.view,
                output.view,
                full,
                &push,
                "NPU learned warp",
            )
            .map_err(gpu)?;
            core.ownership(&shared, false);
            core.submit_wait("render: NPU warp").map_err(gpu)?;
        }
        // Read by the waited submission: the worker may reuse them.
        for fields in taken {
            npu.worker.recycle(fields);
        }
        self.profile.end(Stage::LearnedWarp, started);
        if cut {
            npu.cut_outputs += 1;
        } else {
            npu.fields = Some(key);
        }
        Ok(NpuStep::Done)
    }

    /// Hybrid analysis, split so that the pair's model job runs while the GPU
    /// analyses. Jobs are queued before the cut flag is known, so a cut pair's job
    /// runs and its result is discarded. A static pair skips the analysis: the
    /// Vulkan path prepares the whole pair.
    fn interpolate_npu_hybrid(
        &mut self,
        npu: &mut Npu,
        base: u64,
        a: usize,
        b: usize,
        t: f32,
    ) -> Result<NpuStep, NpuError> {
        let gpu = NpuError::Gpu;
        let model = NpuError::Model;
        let (Some(frame_a), Some(frame_b)) = (self.slots[a].frame, self.slots[b].frame) else {
            return Err(gpu("render: interpolation sources are not retained".into()));
        };
        self.finish_gl().map_err(gpu)?;
        let need_pair = self.pair != Some(base);
        if need_pair {
            self.pair = None;
            self.pair_bwd = None;
            // The analysis below recomputes the forward flow unseeded.
            npu.seeded = None;
        }
        // B of the next pair: only a queued, retained source (never past EOS).
        let lookahead = (base + 2 < self.queued)
            .then(|| self.slot_of(base + 2).ok())
            .flatten()
            .map(|slot| (slot, base + 2));
        let misses: Vec<(usize, u64)> = [(a, frame_a), (b, frame_b)]
            .into_iter()
            .chain(lookahead)
            .filter(|&(slot, frame)| npu.resized(slot, frame).is_none())
            .collect();
        let (cw, ch) = npu.content;
        let region = cw * ch * 4;
        let full = (self.width, self.height);
        if !misses.is_empty() {
            let started = self.profile.start();
            let plan = npu.plan_resized(&misses);
            let core = self.core().map_err(gpu)?;
            let d = core.device().map_err(gpu)?;
            let shared: Vec<vk::Image> = misses
                .iter()
                .map(|&(slot, _)| self.slots[slot].src.image)
                .collect();
            // SAFETY: recording into the idle own command buffer; every view
            // belongs to a live image in GENERAL (shared ones acquired here).
            unsafe {
                core.begin("render: NPU resize").map_err(gpu)?;
                core.ownership(&shared, true);
                let push = Push::new(&[dims(full), inv(full), dims(npu.content)], 0.0);
                for (r, &(slot, _)) in misses.iter().enumerate() {
                    let input = [nearest(self.slots[slot].src.view)];
                    let target = npu.gpu.resize[r].view;
                    core.dispatch_pipeline(
                        npu.gpu.resize_pipeline,
                        &input,
                        self.dummy.view,
                        target,
                        npu.content,
                        &push,
                        "NPU source resize",
                    )
                    .map_err(gpu)?;
                }
                core.memory_barrier(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                );
                npu.gpu
                    .record_copy_out(
                        core,
                        &plan,
                        npu.content,
                        npu.packing.as_ref().map(|p| &p.layout),
                    )
                    .map_err(gpu)?;
                core.memory_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::HOST_READ,
                );
                core.ownership(&shared, false);
                core.submit_wait("render: NPU resize").map_err(gpu)?;
                // The submission writing the buffers was waited for.
                npu.gpu.readback.invalidate(d).map_err(gpu)?;
                npu.gpu.rgba.invalidate(d).map_err(gpu)?;
                npu.gpu.frames.invalidate(d).map_err(gpu)?;
            }
            npu.store_resized(&misses, &plan).map_err(gpu)?;
            self.profile.end(Stage::NpuResize, started);
        }

        let (Some(pixels_a), Some(pixels_b)) = (npu.resized(a, frame_a), npu.resized(b, frame_b))
        else {
            return Err(model("resized source cache missing".into()));
        };
        if pixels_a == pixels_b {
            // Static pair: as in `interpolate_npu`; the Vulkan path computes
            // whatever of the pair is not current.
            self.schedule_npu(npu, base, false);
            return Ok(NpuStep::UseVulkan);
        }
        if let Some(n) = npu.fail_after {
            if npu.neural_outputs + npu.hybrid_outputs >= n {
                return Err(model(format!(
                    "diagnostic {}={n}: injected failure after {n} learned outputs",
                    neural::FAIL_AFTER_ENV
                )));
            }
        }
        // A failure of any job (also a lookahead one) disables the NPU here.
        if let Some(reason) = npu.worker.failure() {
            return Err(model(reason));
        }
        let key = (frame_a, frame_b);
        // Queued before the analysis below so that the model runs meanwhile;
        // only a cut flag known from an earlier output skips this pair.
        self.schedule_npu(npu, base, npu.cut == Some((key, true)));

        let need_a = !self.slots[a].pyramid;
        let need_b = !self.slots[b].pyramid;
        if need_a || need_b || need_pair {
            let started = self.profile.start();
            let core = self.core().map_err(gpu)?;
            let d = core.device().map_err(gpu)?;
            let shared = [self.slots[a].src.image, self.slots[b].src.image];
            // SAFETY: as above.
            unsafe {
                core.begin("render: NPU analysis").map_err(gpu)?;
                core.ownership(&shared, true);
                if need_a {
                    self.record_pyramid(core, a).map_err(gpu)?;
                }
                if need_b {
                    self.record_pyramid(core, b).map_err(gpu)?;
                }
                if need_pair {
                    // Cut test only, on a forward flow computed at its
                    // sample texels; the seeded submission rewrites both
                    // flow directions.
                    self.record_cut_analysis(core, &npu.gpu, a, b)
                        .map_err(gpu)?;
                    // A 1:1 resize is an exact texel copy (single tap at the centre).
                    let one = (1, 1);
                    let push = Push::new(&[dims(one), inv(one), dims(one)], 0.0);
                    core.dispatch_pipeline(
                        npu.gpu.resize_pipeline,
                        &[nearest(self.cut.view)],
                        self.dummy.view,
                        npu.gpu.cut_copy.view,
                        one,
                        &push,
                        "NPU cut flag copy",
                    )
                    .map_err(gpu)?;
                    core.memory_barrier(
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                    let copy = buffer_image_copy((3 * region) as u64, one);
                    d.cmd_copy_image_to_buffer(
                        core.command,
                        npu.gpu.cut_copy.image,
                        vk::ImageLayout::GENERAL,
                        npu.gpu.readback.buffer,
                        &[copy],
                    );
                    core.memory_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::HOST_READ,
                    );
                }
                core.ownership(&shared, false);
                core.submit_wait("render: NPU analysis").map_err(gpu)?;
                if need_pair {
                    npu.gpu.readback.invalidate(d).map_err(gpu)?;
                    // No submission is pending. The cut shader writes 0 or 1; the warps test > 0.5.
                    let texel = npu.gpu.readback.bytes_mut(3 * region, 4).map_err(gpu)?;
                    npu.cut = Some((key, texel[0] >= 128));
                }
            }
            self.profile.end(Stage::Analysis, started);
        }
        // Pyramids and cut are now current. The forward flow is not (level 0
        // holds only the cut test's texels): a fallback or a cut output
        // recomputes the pair; `pair_bwd` is untouched (see `interpolate_npu`).
        self.slots[a].pyramid = true;
        self.slots[b].pyramid = true;
        if need_pair {
            self.pair = None;
        }
        // The warp keeps the nearest original on a cut: drop this pair's job
        // (a running one completes; its result is dropped later) and wait for none.
        let cut = npu.cut == Some((key, true));
        if cut {
            npu.worker.retain(|k| k.frames != key);
        }
        self.interpolate_hybrid(npu, base, a, b, t, key, cut)
    }

    /// Hybrid output: the Vulkan passes, with the pair's flows recomputed once
    /// using the learned t = 0.5 fields as an extra candidate. Later outputs of the
    /// pair reuse the seeded flows; a cut pair keeps the unseeded flows.
    #[allow(clippy::too_many_arguments)]
    fn interpolate_hybrid(
        &mut self,
        npu: &mut Npu,
        base: u64,
        a: usize,
        b: usize,
        t: f32,
        key: (u64, u64),
        cut: bool,
    ) -> Result<NpuStep, NpuError> {
        let gpu = NpuError::Gpu;
        let seeded =
            npu.seeded == Some(key) && self.pair == Some(base) && self.pair_bwd == Some(base);
        if npu.blend && !cut {
            if !seeded {
                return self.interpolate_blend_first(npu, base, a, b, t, key);
            }
            if npu.blend_flag == Some((key, true)) {
                let learned = npu.learned == Some(key);
                return self.interpolate_blend(npu, a, b, t, key, learned);
            }
        }
        if cut || seeded {
            let started = self.profile.start();
            self.interpolate(base, a, b, t).map_err(gpu)?;
            self.profile.end(Stage::HybridOutput, started);
            if cut {
                npu.cut_outputs += 1;
            }
            return Ok(NpuStep::Hybrid);
        }
        let started = self.profile.start();
        let fields = npu.hybrid_fields(neural::JobKey::new(key, 0.5));
        self.profile.end(Stage::TakeHybrid, started);
        let fields = fields?;
        let net_bytes = npu.net.0 * npu.net.1 * 4;
        let started = self.profile.start();
        let unpack = stage_fields(&mut npu.gpu, npu.packing.is_some(), npu.net, &fields, 0, 2)?;
        self.profile.end(Stage::HybridUpload, started);
        // Both flows are rewritten below: nothing of this pair is current
        // until that submission succeeded.
        self.pair = None;
        self.pair_bwd = None;
        self.finish_gl().map_err(gpu)?;
        let core = self.core().map_err(gpu)?;
        let d = core.device().map_err(gpu)?;
        let output = self.out().map_err(gpu)?;
        let shared = [
            self.slots[a].src.image,
            self.slots[b].src.image,
            output.image,
        ];
        let full = (self.width, self.height);
        let started = self.profile.start();
        // SAFETY: as in `interpolate_npu`; the host writes are flushed before
        // the submission.
        unsafe {
            npu.gpu.upload.flush(d).map_err(gpu)?;
            npu.gpu.outputs.flush(d).map_err(gpu)?;
            core.begin("render: hybrid seeded flow").map_err(gpu)?;
            npu.record_unpacks(core, &[unpack]).map_err(gpu)?;
            for (r, img) in [npu.gpu.flow_a, npu.gpu.flow_b].iter().enumerate() {
                let copy = buffer_image_copy((r * net_bytes) as u64, npu.net);
                d.cmd_copy_buffer_to_image(
                    core.command,
                    npu.gpu.upload.buffer,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    &[copy],
                );
            }
            core.memory_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
            core.ownership(&shared, true);
            let inputs = [nearest(npu.gpu.flow_a.view), nearest(npu.gpu.flow_b.view)];
            let push = Push::new(&[dims(full), dims(npu.content), inv(npu.net)], 0.0);
            core.dispatch_pipeline(
                npu.gpu.seed_pipeline,
                &inputs,
                self.dummy.view,
                npu.gpu.seed.view,
                self.levels[0],
                &push,
                "hybrid NPU seed",
            )
            .map_err(gpu)?;
            self.record_seeded_flows(core, &npu.gpu, a, b)
                .map_err(gpu)?;
            self.record_output(core, a, b, t, output.view)
                .map_err(gpu)?;
            core.ownership(&shared, false);
            core.submit_wait("render: hybrid seeded flow")
                .map_err(gpu)?;
        }
        // Read by the waited submission: the worker may reuse them.
        npu.worker.recycle(fields);
        self.profile.end(Stage::HybridSeeded, started);
        self.pair = Some(base);
        self.pair_bwd = Some(base);
        npu.seeded = Some(key);
        npu.seeded_pairs += 1;
        Ok(NpuStep::Hybrid)
    }

    /// First blend output of a non-cut pair: the seeded submission plus the pair
    /// flag passes, read back with the same fence wait. An unflagged or governed
    /// pair stays hybrid; a flagged one queues its phase jobs and blends. It skips
    /// the Vulkan output a blend would overwrite.
    #[allow(clippy::too_many_arguments)]
    fn interpolate_blend_first(
        &mut self,
        npu: &mut Npu,
        base: u64,
        a: usize,
        b: usize,
        t: f32,
        key: (u64, u64),
    ) -> Result<NpuStep, NpuError> {
        let gpu = NpuError::Gpu;
        let model = NpuError::Model;
        let net_bytes = npu.net.0 * npu.net.1 * 4;
        if npu.blend_mid.as_ref().map(|m| m.0) != Some(key) {
            let started = self.profile.start();
            let fields = npu.hybrid_fields(neural::JobKey::new(key, 0.5));
            self.profile.end(Stage::TakeHybrid, started);
            let fields = fields?;
            // The previous pair's kept fields are never read again.
            if let Some((_, old)) = npu.blend_mid.replace((key, fields)) {
                npu.worker.recycle(old);
            }
        }
        let Some((_, fields)) = npu.blend_mid.as_ref() else {
            return Err(model("NPU midpoint fields missing".into()));
        };
        let unpack = stage_fields(&mut npu.gpu, npu.packing.is_some(), npu.net, fields, 0, 2)?;
        // The Vulkan output rides in the seeded submission when this pair
        // will most likely stay hybrid (the previous pair did, or the
        // governor is degraded); otherwise it is recorded
        // after the readback only if the flag comes out false.
        let early_output = !npu.blend_debug
            && (self.governor.degraded || !matches!(npu.blend_flag, Some((_, true))));
        // Both flows are rewritten below: nothing of this pair is current
        // until that submission succeeded.
        self.pair = None;
        self.pair_bwd = None;
        npu.region = None;
        self.finish_gl().map_err(gpu)?;
        let core = self.core().map_err(gpu)?;
        let d = core.device().map_err(gpu)?;
        let output = self.out().map_err(gpu)?;
        let (sa, sb) = (&self.slots[a], &self.slots[b]);
        let shared = [sa.src.image, sb.src.image, output.image];
        let full = (self.width, self.height);
        let q = self.levels[0];
        let region = npu.content.0 * npu.content.1 * 4;
        let started = self.profile.start();
        // SAFETY: as in `interpolate_hybrid`; the readback buffer's flag
        // texel (the cut flag's, already read) is free after the analysis.
        unsafe {
            npu.gpu.upload.flush(d).map_err(gpu)?;
            npu.gpu.outputs.flush(d).map_err(gpu)?;
            core.begin("render: blend seeded flow").map_err(gpu)?;
            npu.record_unpacks(core, &[unpack]).map_err(gpu)?;
            for (r, img) in [npu.gpu.flow_a, npu.gpu.flow_b].iter().enumerate() {
                let copy = buffer_image_copy((r * net_bytes) as u64, npu.net);
                d.cmd_copy_buffer_to_image(
                    core.command,
                    npu.gpu.upload.buffer,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    &[copy],
                );
            }
            core.memory_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
            core.ownership(&shared, true);
            let inputs = [nearest(npu.gpu.flow_a.view), nearest(npu.gpu.flow_b.view)];
            let push = Push::new(&[dims(full), dims(npu.content), inv(npu.net)], 0.0);
            core.dispatch_pipeline(
                npu.gpu.seed_pipeline,
                &inputs,
                self.dummy.view,
                npu.gpu.seed.view,
                q,
                &push,
                "hybrid NPU seed",
            )
            .map_err(gpu)?;
            self.record_seeded_flows(core, &npu.gpu, a, b)
                .map_err(gpu)?;
            // Confidence field of the pair from its seeded level-0 flows,
            // kept for every output of the pair; then the pair flag. The seed
            // check also reads A's level-0 luma and the seed, as the level-0
            // forward pass read them.
            let checked = [
                nearest(self.fwd[0].view),
                nearest(self.bwd[0].view),
                nearest(sa.luma[0].view),
                nearest(npu.gpu.seed.view),
            ];
            let inputs = if npu.seedchk {
                &checked[..]
            } else {
                &checked[..2]
            };
            core.dispatch_pipeline(
                npu.gpu.fb_conf_pipeline,
                inputs,
                self.dummy.view,
                npu.gpu.conf.view,
                q,
                &Push::default(),
                "blend confidence field",
            )
            .map_err(gpu)?;
            let tiles = (q.0.div_ceil(FLAG_TILE), q.1.div_ceil(FLAG_TILE));
            core.dispatch_pipeline(
                npu.gpu.flag_tile_pipeline,
                &[nearest(npu.gpu.conf.view)],
                self.dummy.view,
                npu.gpu.flag_tiles.view,
                tiles,
                &Push::default(),
                "blend flag tiles",
            )
            .map_err(gpu)?;
            core.dispatch_pipeline(
                npu.gpu.flag_sum_pipeline,
                &[nearest(npu.gpu.flag_tiles.view)],
                self.dummy.view,
                npu.gpu.flag.view,
                (1, 1),
                &Push::default(),
                "blend pair flag",
            )
            .map_err(gpu)?;
            core.memory_barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            let copy = buffer_image_copy((3 * region) as u64, (1, 1));
            d.cmd_copy_image_to_buffer(
                core.command,
                npu.gpu.flag.image,
                vk::ImageLayout::GENERAL,
                npu.gpu.readback.buffer,
                &[copy],
            );
            core.memory_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ,
            );
            if early_output {
                self.record_output(core, a, b, t, output.view)
                    .map_err(gpu)?;
            }
            core.ownership(&shared, false);
            core.submit_wait("render: blend seeded flow").map_err(gpu)?;
            npu.gpu.readback.invalidate(d).map_err(gpu)?;
        }
        if let Some(dir) = npu.flow_dump.as_deref() {
            let bytes = q.0 * q.1 * 4;
            // SAFETY: the seeded submission was waited for; the flows and the
            // seed stay as it left them until the next pair, and the dump
            // images and buffer serve this submission only.
            unsafe {
                core.begin("flow dump").map_err(gpu)?;
                // A 1:1 resize is an exact texel copy (single tap at the centre).
                let push = Push::new(&[dims(q), inv(q), dims(q)], 0.0);
                for (src, dst) in [self.fwd[0].view, self.bwd[0].view, npu.gpu.seed.view]
                    .into_iter()
                    .zip(&npu.gpu.flow_dump)
                {
                    core.dispatch_pipeline(
                        npu.gpu.resize_pipeline,
                        &[nearest(src)],
                        self.dummy.view,
                        dst.view,
                        q,
                        &push,
                        "flow dump copy",
                    )
                    .map_err(gpu)?;
                }
                core.memory_barrier(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                );
                for (r, img) in npu.gpu.flow_dump.iter().enumerate() {
                    let copy = buffer_image_copy((r * bytes) as u64, q);
                    d.cmd_copy_image_to_buffer(
                        core.command,
                        img.image,
                        vk::ImageLayout::GENERAL,
                        npu.gpu.flow_dump_buf.buffer,
                        &[copy],
                    );
                }
                core.memory_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::HOST_READ,
                );
                core.submit_wait("flow dump").map_err(gpu)?;
                npu.gpu.flow_dump_buf.invalidate(d).map_err(gpu)?;
                let path = format!("{dir}/pair-{}-{}.flow", key.0, key.1);
                std::fs::write(
                    &path,
                    npu.gpu.flow_dump_buf.bytes_mut(0, 3 * bytes).map_err(gpu)?,
                )
                .map_err(|e| gpu(format!("flow dump {path}: {e}")))?;
            }
        }
        // SAFETY: the submission writing the texel was waited for.
        let texel = unsafe { npu.gpu.readback.bytes_mut(3 * region, 4) }.map_err(gpu)?;
        let count = u32::from(texel[1]) * 256 + u32::from(texel[2]);
        // Generated level 0 flags at BLEND_FLAG_MIN blocks (the shader's
        // flag); lower levels need the same share of the field as at 1080p,
        // never fewer blocks, times 2 per level (see [`BLEND_LEVEL_STEP`]).
        let raw = match self.generated_level {
            0 => texel[0] >= 128,
            level => {
                let scaled =
                    (BLEND_FLAG_MIN * (q.0 * q.1) as f64 / (480.0 * 270.0)).max(BLEND_FLAG_MIN);
                f64::from(count) >= scaled * BLEND_LEVEL_STEP.powi(i32::from(level) - 1)
            }
        };
        // The diagnostic weight dump blends every pair.
        let flagged = raw || npu.blend_debug;
        self.profile.end(Stage::HybridSeeded, started);
        // Selector hysteresis: the lower threshold applies only right after
        // a selected pair (any gap, cut or static pair starts over).
        let after_selected = matches!(npu.learned_prev, Some((frame, true)) if frame == key.0);
        let threshold = if after_selected {
            LEARNED_OFF
        } else {
            LEARNED_ON
        } * (q.0 * q.1) as f64
            / (480.0 * 270.0);
        let learned = npu.select && raw && f64::from(count) >= threshold;
        // The selector hysteresis follows the content, not the governor.
        npu.learned_prev = Some((key.1, learned));
        // Cost governor: a degraded engine keeps a flagged pair plain hybrid
        // (no phase jobs, blend or selector). Never for the debug dump.
        // The line keeps the content decision (`flagged`, `learned`);
        // `governed=1` means neither was applied.
        let governed = flagged && !npu.blend_debug && self.governor.degraded;
        neural::log(&format!(
            "blend_flag pair=({},{}) count={count} flagged={} learned={} governed={}{}",
            key.0,
            key.1,
            u8::from(raw),
            u8::from(learned),
            u8::from(governed),
            if npu.seedchk { " seedchk=1" } else { "" }
        ));
        let (flagged, learned) = if governed {
            (false, false)
        } else {
            (flagged, learned)
        };
        self.pair = Some(base);
        self.pair_bwd = Some(base);
        npu.seeded = Some(key);
        npu.seeded_pairs += 1;
        npu.blend_flag = Some((key, flagged));
        npu.learned = learned.then_some(key);
        npu.flag_pairs += 1;
        npu.governed_pairs += u64::from(governed);
        if !flagged {
            if !early_output {
                // The Vulkan output on the seeded flows, exactly as a later
                // output of the pair renders it (`interpolate_hybrid`).
                let started = self.profile.start();
                self.interpolate(base, a, b, t).map_err(gpu)?;
                self.profile.end(Stage::HybridOutput, started);
            }
            return Ok(NpuStep::Hybrid);
        }
        npu.flagged_pairs += 1;
        npu.learned_pairs += u64::from(learned);
        self.schedule_npu(npu, base, false);
        self.interpolate_blend(npu, a, b, t, key, learned)
    }

    /// Blend output of a flagged, seeded pair: the Vulkan output and the learned
    /// pixel of this phase are mixed into the shared output. A selected (`learned`)
    /// pair skips the Vulkan output and uses the plain learned warp.
    fn interpolate_blend(
        &mut self,
        npu: &mut Npu,
        a: usize,
        b: usize,
        t: f32,
        key: (u64, u64),
        learned: bool,
    ) -> Result<NpuStep, NpuError> {
        let gpu = NpuError::Gpu;
        let model = NpuError::Model;
        let net_bytes = npu.net.0 * npu.net.1 * 4;
        let mid_key = neural::JobKey::new(key, 0.5);
        let phase_key = neural::JobKey::new(key, t);
        let started = self.profile.start();
        let kept = npu.blend_mid.as_ref().filter(|m| m.0 == key).map(|m| &m.1);
        let phase = if phase_key == mid_key && kept.is_some() {
            Ok(None)
        } else {
            npu.hybrid_fields(phase_key).map(Some)
        };
        self.profile.end(Stage::TakeBlend, started);
        let phase = phase?;
        let Some(fields) = phase.as_ref().or(kept) else {
            return Err(model("NPU phase fields missing".into()));
        };
        let started = self.profile.start();
        let unpack = stage_fields(
            &mut npu.gpu,
            npu.packing.is_some(),
            npu.net,
            fields,
            3 * net_bytes,
            3,
        )?;
        self.finish_gl().map_err(gpu)?;
        let core = self.core().map_err(gpu)?;
        let d = core.device().map_err(gpu)?;
        let output = self.out().map_err(gpu)?;
        let (sa, sb) = (&self.slots[a], &self.slots[b]);
        let shared = [sa.src.image, sb.src.image, output.image];
        let full = (self.width, self.height);
        // SAFETY: as in `interpolate_hybrid`.
        unsafe {
            npu.gpu.upload.flush(d).map_err(gpu)?;
            npu.gpu.outputs.flush(d).map_err(gpu)?;
            core.begin("render: blend").map_err(gpu)?;
            npu.record_unpacks(core, &[unpack]).map_err(gpu)?;
            for (r, img) in [npu.gpu.flow_a, npu.gpu.flow_b, npu.gpu.mask]
                .iter()
                .enumerate()
            {
                let copy = buffer_image_copy(((3 + r) * net_bytes) as u64, npu.net);
                d.cmd_copy_buffer_to_image(
                    core.command,
                    npu.gpu.upload.buffer,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    &[copy],
                );
            }
            core.memory_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
            core.ownership(&shared, true);
            let push = Push::new(&[dims(full), inv(full), dims(npu.content), inv(npu.net)], t);
            if learned {
                // The inputs of `interpolate_npu`; the cut flag is this
                // (non-cut) pair's.
                let inputs = [
                    nearest(sa.src.view),
                    nearest(sb.src.view),
                    nearest(npu.gpu.flow_a.view),
                    nearest(npu.gpu.flow_b.view),
                    nearest(npu.gpu.mask.view),
                    nearest(self.cut.view),
                    nearest(npu.gpu.mid.view),
                ];
                core.dispatch_pipeline(
                    npu.gpu.warp_pipeline,
                    &inputs,
                    self.dummy.view,
                    output.view,
                    full,
                    &push,
                    "NPU selector learned warp",
                )
                .map_err(gpu)?;
            } else {
                if npu.region != Some(key) {
                    // Region fill of this pair's confidence field (seeded
                    // submission), once per pair.
                    let inputs = [nearest(npu.gpu.conf.view), linear(npu.gpu.flag_tiles.view)];
                    core.dispatch_pipeline(
                        npu.gpu.region_pipeline,
                        &inputs,
                        self.dummy.view,
                        npu.gpu.region.view,
                        self.levels[0],
                        &Push::default(),
                        "blend region fill",
                    )
                    .map_err(gpu)?;
                }
                self.record_output(core, a, b, t, npu.gpu.blend_out.view)
                    .map_err(gpu)?;
                let inputs = [
                    nearest(sa.src.view),
                    nearest(sb.src.view),
                    nearest(npu.gpu.flow_a.view),
                    nearest(npu.gpu.flow_b.view),
                    nearest(npu.gpu.mask.view),
                    nearest(npu.gpu.blend_out.view),
                    linear(npu.gpu.region.view),
                    nearest(self.mid.view),
                ];
                core.dispatch_pipeline(
                    npu.gpu.blend_pipeline,
                    &inputs,
                    self.dummy.view,
                    output.view,
                    full,
                    &push,
                    "NPU confidence blend",
                )
                .map_err(gpu)?;
            }
            core.ownership(&shared, false);
            core.submit_wait("render: blend").map_err(gpu)?;
        }
        // Read by the waited submission: the worker may reuse them.
        if let Some(taken) = phase {
            npu.worker.recycle(taken);
        }
        if !learned {
            npu.region = Some(key);
        }
        self.profile.end(Stage::BlendSubmit, started);
        // Flows unchanged: `pair` / `pair_bwd` / `seeded` stay current.
        if learned {
            npu.learned_outputs += 1;
        } else {
            npu.blend_outputs += 1;
        }
        Ok(NpuStep::Hybrid)
    }

    /// Queues the worker jobs the current pair (`base`) and the next pair will need,
    /// so the model runs ahead of the GL thread. Older pairs' jobs and results are
    /// dropped first, so at most two pairs are in flight.
    fn schedule_npu(&self, npu: &Npu, base: u64, skip_current: bool) {
        let started = self.profile.start();
        self.schedule_npu_inner(npu, base, skip_current);
        self.profile.end(Stage::Schedule, started);
    }

    fn schedule_npu_inner(&self, npu: &Npu, base: u64, skip_current: bool) {
        npu.worker.retain(|k| k.frames.0 >= base);
        let cached = |frame: u64| {
            self.slot_of(frame)
                .ok()
                .and_then(|slot| npu.resized(slot, frame).map(|bytes| ((slot, frame), bytes)))
        };
        let mut pairs = Vec::with_capacity(2);
        for pair in [base, base + 1] {
            if pair + 1 >= self.queued {
                break;
            }
            if pair == base && (skip_current || npu.gpu_pair == Some(base)) {
                continue;
            }
            let (Some((pa, bytes_a)), Some((pb, bytes_b))) = (cached(pair), cached(pair + 1))
            else {
                continue;
            };
            if bytes_a == bytes_b {
                continue;
            }
            let phases = self.pair_phases(pair);
            if phases.is_empty() {
                continue;
            }
            pairs.push(((pair, pair + 1), pa, pb, phases));
        }
        if npu.blend {
            // Seeds of both pairs first, then the phases of a pair already
            // flagged (its first output computes the flag); a phase of
            // exactly 0.5 is the seed job (kept once taken).
            let kept = npu.blend_mid.as_ref().map(|m| m.0);
            for &(key, pa, pb, _) in &pairs {
                if npu.seeded != Some(key)
                    && kept != Some(key)
                    && !npu.submit(neural::JobKey::new(key, 0.5), pa, pb)
                {
                    return;
                }
            }
            for (key, pa, pb, phases) in &pairs {
                if npu.blend_flag != Some((*key, true)) {
                    continue;
                }
                for &t in phases {
                    if t == 0.5 && kept == Some(*key) {
                        continue;
                    }
                    if !npu.submit(neural::JobKey::new(*key, t), *pa, *pb) {
                        return;
                    }
                }
            }
            return;
        }
        for (key, pa, pb, phases) in pairs {
            if npu.hybrid {
                if npu.seeded != Some(key) && !npu.submit(neural::JobKey::new(key, 0.5), pa, pb) {
                    return;
                }
                continue;
            }
            let midpoint = (MIDPOINT_MIX && npu.fields != Some(key)).then_some(0.5);
            for t in midpoint.into_iter().chain(phases) {
                if !npu.submit(neural::JobKey::new(key, t), pa, pb) {
                    return;
                }
            }
        }
    }

    /// Phases (output order) of the outputs from `next_output` on that fall
    /// strictly inside source pair (`pair`, `pair + 1`) and that `produce`
    /// would render with the sources and PTS known now.
    fn pair_phases(&self, pair: u64) -> Vec<f32> {
        let mut phases = Vec::new();
        let (Some(first_pts), Some(last_pts)) = (self.first_pts, self.last_pts) else {
            return phases;
        };
        if pair + 1 >= self.queued {
            return phases;
        }
        let duration_us = (i128::from(last_pts) - i128::from(first_pts)) as f64;
        let mut index = self.next_output;
        loop {
            let (base, frac) = self.position(index);
            let output_us = self.output_us(index);
            if base > pair || output_us > duration_us {
                break;
            }
            if base == pair && frac > 0.0 && self.generated(index, pair) {
                phases.push(frac as f32);
            }
            index += 1;
        }
        phases
    }

    /// One command buffer: (pyramids) (flows + cut | backward flow only)
    /// mid field + warp into the shared output, then one bounded fence wait.
    /// Without a learned output the backward flow is never missing on its
    /// own, so the pure Vulkan path records exactly the original passes.
    fn interpolate(&mut self, base: u64, a: usize, b: usize, t: f32) -> Result<(), String> {
        self.finish_gl()?;
        let need_a = !self.slots[a].pyramid;
        let need_b = !self.slots[b].pyramid;
        let need_pair = self.pair != Some(base);
        if need_pair {
            self.pair = None;
            self.pair_bwd = None;
        }
        // Forward flow/cut current (prepared by a learned attempt for this
        // pair) but backward flow not: compute only the missing direction.
        let need_bwd = self.pair_bwd != Some(base);
        if need_bwd {
            self.pair_bwd = None;
        }
        let started = self.profile.start();
        let trial_started = (need_pair && self.neon.is_some()).then(Instant::now);
        let seed = if need_pair {
            self.neon
                .as_mut()
                .and_then(|w| w.result(b, self.slots[b].frame?))
        } else {
            None
        };
        let checking = seed.is_some() && self.neon_checks < 4;
        if !checking && need_pair && self.neon.as_ref().is_some_and(|w| w.active()) {
            if seed.is_some() {
                self.neon_hits += 1;
            } else {
                self.neon_misses += 1;
            }
        }
        {
            let core = self.core()?;
            let output = self.out()?;
            let shared = [
                self.slots[a].src.image,
                self.slots[b].src.image,
                output.image,
            ];
            // SAFETY: recording into the idle own command buffer; every view
            // belongs to a live image in GENERAL (shared ones acquired here).
            unsafe {
                core.begin("render: interpolate")?;
                core.ownership(&shared, true);
                if need_a {
                    self.record_pyramid(core, a)?;
                }
                if need_b {
                    self.record_pyramid(core, b)?;
                }
                if need_pair {
                    self.record_pair(core, a, b, true, seed.as_deref())?;
                } else if need_bwd {
                    self.record_backward(core, a, b)?;
                }
                self.record_output(core, a, b, t, output.view)?;
                core.ownership(&shared, false);
                core.submit_wait("render: interpolate")?;
            }
        }
        if checking {
            // SAFETY: the submission completed. Both copies are in disjoint
            // ranges after the seed upload, with no mapped pointer on workers.
            let (equal, moving) = unsafe {
                self.neon_stage.invalidate(self.core()?.device()?)?;
                let cpu = self.neon_stage.bytes(16320, 16320)?;
                let gpu = self.neon_stage.bytes(32640, 16320)?;
                compare_motion(cpu, gpu)
            };
            self.neon_attempts += 1;
            if equal && moving {
                self.neon_checks += 1;
            }
            neural::log(&format!(
                "Motion check pair={base} equal={equal} moving={moving} matched={} attempts={}",
                self.neon_checks, self.neon_attempts
            ));
            if !equal || (self.neon_attempts >= 12 && self.neon_checks < 4) {
                if let Some(w) = &mut self.neon {
                    w.disable();
                }
            }
        } else if let (Some(w), Some(start), Some(frame)) =
            (&mut self.neon, trial_started, self.slots[b].frame)
        {
            w.measured(frame, b, start.elapsed().as_micros() as u64, seed.is_some());
        }
        let stage = if need_pair {
            Stage::VulkanPair
        } else if need_bwd {
            Stage::VulkanBwd
        } else {
            Stage::VulkanOutput
        };
        self.profile.end(stage, started);
        self.slots[a].pyramid = true;
        self.slots[b].pyramid = true;
        self.pair = Some(base);
        self.pair_bwd = Some(base);
        Ok(())
    }

    unsafe fn record_pyramid(&self, core: &Core, slot: usize) -> Result<(), String> {
        let s = &self.slots[slot];
        let full = (self.width, self.height);
        let dummy = self.dummy.view;
        let push = Push::new(&[inv(full)], 0.0);
        if self.low {
            // Reduced search: the normal 1/4 level into the scratch, then the
            // exact 2x2 box into the 1/8 level 0 (the normal 1/8 level).
            let quarter = (self.width.div_ceil(4), self.height.div_ceil(4));
            core.dispatch(
                LUMA,
                &[nearest(s.src.view)],
                dummy,
                self.low_luma.view,
                quarter,
                &push,
                "luma pyramid 1/4 (reduced search)",
            )?;
            let push = Push::new(&[inv(quarter)], 0.0);
            core.dispatch(
                DOWN,
                &[linear(self.low_luma.view)],
                dummy,
                s.luma[0].view,
                self.levels[0],
                &push,
                "luma pyramid level 0",
            )?;
        } else {
            core.dispatch(
                LUMA,
                &[nearest(s.src.view)],
                dummy,
                s.luma[0].view,
                self.levels[0],
                &push,
                "luma pyramid level 0",
            )?;
        }
        for level in 1..LEVELS {
            let push = Push::new(&[inv(self.levels[level - 1])], 0.0);
            core.dispatch(
                DOWN,
                &[linear(s.luma[level - 1].view)],
                dummy,
                s.luma[level].view,
                self.levels[level],
                &push,
                "luma pyramid",
            )?;
        }
        Ok(())
    }

    /// Forward (and, with `backward`, backward) flow pyramids and the cut
    /// flag (as `ensure_pair`). With `backward` the original interleaved
    /// dispatch order is kept. Every dispatch is followed by a global barrier
    /// and each direction reads only the luma pyramids and its own coarser
    /// level, so omitting the backward dispatches leaves the forward flow and
    /// cut flag bit-identical.
    unsafe fn record_pair(
        &self,
        core: &Core,
        a: usize,
        b: usize,
        backward: bool,
        seed: Option<&[u8; 16320]>,
    ) -> Result<(), String> {
        let (la, lb) = (self.slots[a].luma, self.slots[b].luma);
        let dummy = self.dummy.view;
        let directions = [(&self.fwd, &la, &lb), (&self.bwd, &lb, &la)];
        let count = if backward { 2 } else { 1 };
        if let Some(data) = seed {
            // The decoder and previous render submissions have both completed.
            // Worker messages own their bytes. No worker borrows mapped storage.
            let d = core.device()?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.neon_stage.ptr, data.len());
            self.neon_stage.flush(d)?;
            let level = LEVELS - 1;
            let size = self.levels[level];
            use vk::{AccessFlags as A, PipelineStageFlags as S};
            for (i, &(flows, from, to)) in directions.iter().enumerate() {
                core.memory_barrier(
                    S::COMPUTE_SHADER,
                    A::SHADER_READ,
                    S::TRANSFER,
                    A::TRANSFER_WRITE,
                );
                d.cmd_copy_buffer_to_image(
                    core.command,
                    self.neon_stage.buffer,
                    self.neon_seed.image,
                    vk::ImageLayout::GENERAL,
                    &[buffer_image_copy(i as u64 * 8160, size)],
                );
                core.memory_barrier(
                    S::TRANSFER,
                    A::TRANSFER_WRITE,
                    S::COMPUTE_SHADER,
                    A::SHADER_READ,
                );
                core.dispatch_pipeline(
                    self.neon_fit,
                    &[
                        linear(from[level].view),
                        linear(to[level].view),
                        nearest(self.neon_seed.view),
                    ],
                    dummy,
                    flows[level].view,
                    size,
                    &Push::new(&[dims(size), inv(size)], 0.0),
                    "NEON fit",
                )?;
                if self.neon_checks < 4 {
                    // Capture both fields, leaving the GPU reference in place
                    // for the finer levels and presentation during validation.
                    for offset in [16320, 32640] {
                        core.memory_barrier(
                            S::COMPUTE_SHADER,
                            A::SHADER_WRITE,
                            S::TRANSFER,
                            A::TRANSFER_READ,
                        );
                        d.cmd_copy_image_to_buffer(
                            core.command,
                            flows[level].image,
                            vk::ImageLayout::GENERAL,
                            self.neon_stage.buffer,
                            &[buffer_image_copy(offset + i as u64 * 8160, size)],
                        );
                        core.memory_barrier(
                            S::TRANSFER,
                            A::TRANSFER_READ,
                            S::COMPUTE_SHADER,
                            A::SHADER_READ | A::SHADER_WRITE,
                        );
                        if offset == 16320 {
                            self.record_flow_level(core, level, flows, from, to)?;
                        }
                    }
                }
            }
        }
        for level in (0..LEVELS - usize::from(seed.is_some())).rev() {
            for &(flows, from, to) in &directions[..count] {
                self.record_flow_level(core, level, flows, from, to)?;
            }
        }
        let q = self.levels[0];
        let inputs = [
            nearest(self.fwd[0].view),
            nearest(self.slots[a].src.view),
            nearest(self.slots[b].src.view),
        ];
        core.dispatch(
            CUT,
            &inputs,
            dummy,
            self.cut.view,
            (1, 1),
            &Push::new(&[dims(q), inv(q)], 0.0),
            "scene-cut test",
        )
    }

    /// Hybrid analysis: the forward flow pyramid of `record_pair` with level 0
    /// computed only at the texels the scene-cut test reads (byte-identical
    /// there), then that test. Leaves the rest of `fwd[0]` stale.
    unsafe fn record_cut_analysis(
        &self,
        core: &Core,
        gpu: &NpuGpu,
        a: usize,
        b: usize,
    ) -> Result<(), String> {
        let (la, lb) = (self.slots[a].luma, self.slots[b].luma);
        let dummy = self.dummy.view;
        for level in (1..LEVELS).rev() {
            self.record_flow_level(core, level, &self.fwd, &la, &lb)?;
        }
        let q = self.levels[0];
        let push = Push::new(&[dims(q), inv(q), inv(padded(self.levels[1]))], 0.0);
        let prev_view = self.record_median(core, 0, &self.fwd)?;
        let inputs = [linear(la[0].view), linear(lb[0].view), nearest(prev_view)];
        core.dispatch_pipeline(
            gpu.cut_points_pipeline,
            &inputs,
            dummy,
            self.fwd[0].view,
            CUT_POINTS_DISPATCH,
            &push,
            "block-matching flow (cut texels)",
        )?;
        let inputs = [
            nearest(self.fwd[0].view),
            nearest(self.slots[a].src.view),
            nearest(self.slots[b].src.view),
        ];
        core.dispatch(
            CUT,
            &inputs,
            dummy,
            self.cut.view,
            (1, 1),
            &Push::new(&[dims(q), inv(q)], 0.0),
            "scene-cut test",
        )
    }

    /// Backward flow pyramid only (B -> A), coarse to fine, with the very
    /// passes `record_pair` uses for that direction. For a pair whose forward
    /// flow and cut flag a learned attempt already prepared.
    unsafe fn record_backward(&self, core: &Core, a: usize, b: usize) -> Result<(), String> {
        let (la, lb) = (self.slots[a].luma, self.slots[b].luma);
        for level in (0..LEVELS).rev() {
            self.record_flow_level(core, level, &self.bwd, &lb, &la)?;
        }
        Ok(())
    }

    /// Both flow pyramids, interleaved as in `record_pair`, with the seeded
    /// flow variants: the forward seed (`gpu.seed`, level-0 texels) is scaled
    /// by 1 / 2^level, and negated for the backward direction. No cut test.
    unsafe fn record_seeded_flows(
        &self,
        core: &Core,
        gpu: &NpuGpu,
        a: usize,
        b: usize,
    ) -> Result<(), String> {
        let (la, lb) = (self.slots[a].luma, self.slots[b].luma);
        let dummy = self.dummy.view;
        for level in (0..LEVELS).rev() {
            let coarsest = level + 1 == LEVELS;
            let pipeline = if coarsest {
                gpu.coarse_npu_pipeline
            } else {
                gpu.fine_npu_pipeline
            };
            let size = self.levels[level];
            let prev = if coarsest {
                (1, 1)
            } else {
                padded(self.levels[level + 1])
            };
            let scale = 1.0 / (1u32 << level) as f32;
            for (flows, from, to, sign) in [(&self.fwd, &la, &lb, 1.0), (&self.bwd, &lb, &la, -1.0)]
            {
                let prev_view = if coarsest {
                    dummy
                } else {
                    self.record_median(core, level, flows)?
                };
                let inputs = [
                    linear(from[level].view),
                    linear(to[level].view),
                    nearest(prev_view),
                    nearest(gpu.seed.view),
                ];
                let push = Push::new(&[dims(size), inv(size), inv(prev)], sign * scale);
                core.dispatch_pipeline(
                    pipeline,
                    &inputs,
                    dummy,
                    flows[level].view,
                    size,
                    &push,
                    "hybrid block-matching flow",
                )?;
            }
        }
        Ok(())
    }

    /// One block-matching level of the flow `from` -> `to` into `flows`.
    unsafe fn record_flow_level(
        &self,
        core: &Core,
        level: usize,
        flows: &[Img; LEVELS],
        from: &[Img; LEVELS],
        to: &[Img; LEVELS],
    ) -> Result<(), String> {
        let dummy = self.dummy.view;
        let coarsest = level + 1 == LEVELS;
        let pipeline = if coarsest { COARSE } else { FINE };
        let size = self.levels[level];
        let prev = if coarsest {
            (1, 1)
        } else {
            padded(self.levels[level + 1])
        };
        let push = Push::new(&[dims(size), inv(size), inv(prev)], 0.0);
        let prev_view = if coarsest {
            dummy
        } else {
            self.record_median(core, level, flows)?
        };
        let inputs = [
            linear(from[level].view),
            linear(to[level].view),
            nearest(prev_view),
        ];
        let label = match (level, self.low) {
            (0, false) => "block-matching flow 1/4",
            (1, false) | (0, true) => "block-matching flow 1/8",
            (1, true) => "block-matching flow 1/16",
            _ => "block-matching flow coarse",
        };
        core.dispatch(
            pipeline,
            &inputs,
            dummy,
            flows[level].view,
            size,
            &push,
            label,
        )
    }

    /// The padded median of `flows[level + 1]` that the finer `level` reads
    /// as its coarser level (`FLOW_MEDIAN_SHADER`); returns its view.
    unsafe fn record_median(
        &self,
        core: &Core,
        level: usize,
        flows: &[Img; LEVELS],
    ) -> Result<vk::ImageView, String> {
        let coarser = self.levels[level + 1];
        let push = Push::new(&[inv(coarser)], 0.0);
        let inputs = [nearest(flows[level + 1].view)];
        core.dispatch(
            MEDIAN,
            &inputs,
            self.dummy.view,
            self.median[level + 1].view,
            padded(coarser),
            &push,
            "flow median",
        )?;
        Ok(self.median[level + 1].view)
    }

    unsafe fn record_output(
        &self,
        core: &Core,
        a: usize,
        b: usize,
        t: f32,
        output: vk::ImageView,
    ) -> Result<(), String> {
        let (sa, sb) = (&self.slots[a], &self.slots[b]);
        let q = self.levels[0];
        let full = (self.width, self.height);
        let dummy = self.dummy.view;
        let inputs = [
            nearest(self.fwd[0].view),
            nearest(self.bwd[0].view),
            linear(sa.luma[0].view),
            linear(sb.luma[0].view),
        ];
        core.dispatch(
            MID,
            &inputs,
            dummy,
            self.mid.view,
            q,
            &Push::new(&[dims(q), inv(q)], t),
            "mid-time motion field",
        )?;
        let inputs = [
            nearest(self.mid.view),
            nearest(sa.src.view),
            nearest(sb.src.view),
            nearest(self.cut.view),
        ];
        let push = Push::new(&[dims(full), inv(full), dims(q), inv(q)], t);
        if self.low {
            return core.dispatch_pipeline(
                self.low_warp,
                &inputs,
                dummy,
                output,
                full,
                &push,
                "motion-compensated warp",
            );
        }
        core.dispatch(
            WARP,
            &inputs,
            dummy,
            output,
            full,
            &push,
            "motion-compensated warp",
        )
    }

    /// Explicit GL -> Vulkan ordering: finishes pending GLES access to
    /// shared buffers before a Vulkan submission touches them.
    fn finish_gl(&mut self) -> Result<(), String> {
        if self.gl_dirty {
            // SAFETY: plain GL call on the owning context.
            unsafe { glFinish() };
            check("glFinish before Vulkan submission")?;
            self.gl_dirty = false;
        }
        Ok(())
    }

    /// New ring slot: shared source + luma pyramid, initialised by one
    /// blocking submission. Must run inside a [`StateGuard`].
    fn new_slot(&self) -> Result<Slot, String> {
        let core = self.core()?;
        let d = core.device()?;
        // SAFETY: on the owning context inside the caller's guard; the device
        // is idle between submissions.
        unsafe {
            let src = create_shared(
                core,
                &self.ahb,
                self.egl.as_ref(),
                self.width,
                self.height,
                "allocate source slot",
                None,
            )?;
            let mut slot = Slot {
                src: Rc::new(src),
                luma: [Img::default(); LEVELS],
                frame: None,
                pyramid: false,
            };
            let result = (|| -> Result<(), String> {
                for level in 0..LEVELS {
                    slot.luma[level] = core.create_image_with(
                        self.levels[level],
                        luma_usage(self.neon.is_some(), level),
                        "source luma",
                    )?;
                }
                core.begin("allocate source slot: initialise")?;
                let internal: Vec<_> = slot.luma.iter().map(|l| l.image).collect();
                core.init_images(&internal, &[slot.src.image]);
                core.submit_wait("allocate source slot: initialise")
            })();
            if let Err(e) = result {
                if core.lost.get() {
                    // Raw handles in this local slot remain resident until
                    // process exit, together with the lost engine's device.
                    return Err(e);
                }
                Rc::get_mut(&mut slot.src)
                    .expect("new slot not yet shared")
                    .destroy(Some(d), self.egl.as_ref(), &self.ahb, true);
                for l in &mut slot.luma {
                    l.destroy(d);
                }
                return Err(e);
            }
            Ok(slot)
        }
    }

    unsafe fn free_neon(&mut self, d: &ash::Device) {
        self.neon_seed.destroy(d);
        self.neon_stage.destroy(d);
        d.destroy_pipeline(self.neon_fit, None);
        self.neon_fit = vk::Pipeline::null();
    }

    fn create_objects(&mut self) -> Result<(), String> {
        // SAFETY: fresh own framebuffer name; the constructor's guard restores bindings.
        if self.egl.is_some() {
            unsafe { gl::glGenFramebuffers(1, &mut self.read_fbo) };
            check("VulkanEngine: create framebuffer")?;
        }
        let core = self.core.as_ref().ok_or("Vulkan core missing")?;
        // SAFETY: images are created idle; each is stored before the next
        // step so Drop destroys it on any error.
        unsafe {
            for level in 0..LEVELS {
                self.fwd[level] = core.create_image(self.levels[level], "forward flow")?;
                self.bwd[level] = core.create_image(self.levels[level], "backward flow")?;
            }
            for level in 1..LEVELS {
                self.median[level] =
                    core.create_image(padded(self.levels[level]), "flow median")?;
            }
            self.mid = core.create_image(self.levels[0], "mid field")?;
            self.cut = core.create_image((1, 1), "cut flag")?;
            self.dummy = core.create_image((1, 1), "dummy")?;
            self.output = Some(create_shared(
                core,
                &self.ahb,
                self.egl.as_ref(),
                self.width,
                self.height,
                "allocate shared output",
                None,
            )?);
            let mut internal: Vec<_> = self.fwd.iter().chain(&self.bwd).map(|i| i.image).collect();
            internal.extend(self.median[1..].iter().map(|i| i.image));
            internal.extend([self.mid.image, self.cut.image, self.dummy.image]);
            let output = self.output.as_ref().map(|o| o.image).unwrap_or_default();
            core.begin("VulkanEngine::new: initialise images")?;
            core.init_images(&internal, &[output]);
            core.submit_wait("VulkanEngine::new: initialise images")
        }
    }

    // --- GLES transport ---------------------------------------------------

    /// Byte-exact width x height copy of `source` into `destination` through
    /// the own read framebuffer. `source` is detached on every path. Must run
    /// inside a [`StateGuard`].
    fn copy_gl(&self, source: u32, destination: u32, stage: &str) -> Result<(), String> {
        // SAFETY: own framebuffer; attachment validity is checked below.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.read_fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                source,
                0,
            );
        }
        let result = (|| {
            check(stage)?;
            require_complete(stage)?;
            // SAFETY: the read framebuffer is complete; the destination is a
            // texture checked by the caller or owned, written at level 0.
            unsafe {
                gl::glActiveTexture(gl::TEXTURE0);
                gl::glBindTexture(gl::TEXTURE_2D, destination);
                glx::glCopyTexSubImage2D(
                    gl::TEXTURE_2D,
                    0,
                    0,
                    0,
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                );
            }
            check(stage)
        })();
        // SAFETY: own framebuffer.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.read_fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                0,
                0,
            );
        }
        result?;
        check(stage)
    }

    fn read_back(&self, texture: u32, rgba: &mut [u8]) -> Result<(), String> {
        // SAFETY: own framebuffer; attachment validity is checked below.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.read_fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                texture,
                0,
            );
        }
        let result = (|| {
            check("render: attach readback")?;
            require_complete("render: readback")?;
            prepare_pack(true);
            // SAFETY: `rgba` holds exactly width * 4 * height bytes; rows of
            // width * 4 bytes satisfy PACK_ALIGNMENT 4; no pack buffer.
            unsafe {
                gl::glReadPixels(
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    gl::RGBA,
                    gl::UNSIGNED_BYTE,
                    rgba.as_mut_ptr().cast(),
                );
            }
            check("render: glReadPixels")
        })();
        // SAFETY: own framebuffer.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.read_fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                0,
                0,
            );
        }
        result?;
        check("render: detach readback")
    }
}

impl Drop for VulkanEngine {
    fn drop(&mut self) {
        if self.gpu_lead != [0; 3] {
            neural::log(&format!(
                "Reduced GPU inputs: before B={} current B={} future={} early pyramids={}",
                self.gpu_lead[0], self.gpu_lead[1], self.gpu_lead[2], self.early_pyramids
            ));
        }
        if self.neon.take().is_some() || self.prepacked != 0 || self.early_pyramids != 0 {
            neural::log(&format!(
                "Prepared inputs: NPU packed={} NEON hits={} GPU fallbacks={} early pyramids={} NPU schedule calls at input={}",
                self.prepacked, self.neon_hits, self.neon_misses,self.early_pyramids,self.early_seeds
            ));
        }
        if let Some(npu) = &mut self.npu {
            // Cancel and join first: no job outlives the engine.
            npu.worker.shutdown();
            neural::log(&format!("NPU teardown: {}", npu.counts()));
        }
        if let Some(line) = self.profile.report() {
            neural::log(&line);
            #[cfg(target_os = "android")]
            eprintln!("{line}");
        }
        if self.core.as_ref().is_some_and(|c| c.lost.get()) {
            // Preserve backing memory/EGL imports and dynamic-loader refs.
            // The player receives a fatal processing error; no more calls
            // may enqueue into this lost engine. Process exit reclaims it.
            // NPU Vulkan handles are plain values and stay resident too; the
            // QNN session (independent of the GPU) closed on its worker above.
            self.ahb.lib = ptr::null_mut();
            if let Some(core) = self.core.take() {
                mem::forget(core);
            }
            return;
        }
        // SAFETY: GL names are deleted only while the owning context is
        // current (otherwise they die with it). The device is idled before any
        // image is destroyed; shared buffers go GL -> EGLImage -> Vulkan -> AHB.
        unsafe {
            let gl_current =
                !self.gl_context.is_null() && eglGetCurrentContext() == self.gl_context;
            if gl_current && self.gl_dirty {
                glFinish();
            }
            let device = self.core.as_ref().and_then(|c| c.device.clone());
            if let Some(d) = &device {
                let _ = d.device_wait_idle();
            }
            if let Some(core) = self.core.as_ref() {
                self.presenter.destroy(core);
            }
            for slot in &mut self.slots {
                // Only Vulkan-only sources can outlive their engine. The
                // final display reference releases them in that case.
                if let Some(src) = Rc::get_mut(&mut slot.src) {
                    src.destroy(device.as_ref(), self.egl.as_ref(), &self.ahb, gl_current);
                }
                if let Some(d) = &device {
                    for l in &mut slot.luma {
                        l.destroy(d);
                    }
                }
            }
            if let Some(output) = &mut self.output {
                output.destroy(device.as_ref(), self.egl.as_ref(), &self.ahb, gl_current);
            }
            for target in &mut self.targets {
                target.destroy(device.as_ref(), self.egl.as_ref(), &self.ahb, gl_current);
            }
            if let Some(d) = &device {
                self.converter.destroy(d, &self.ahb);
            }
            if let (Some(npu), Some(d)) = (&mut self.npu, &device) {
                // Vulkan objects only; the worker was joined above.
                npu.gpu.destroy(d);
            }
            if let Some(d) = &device {
                for img in self
                    .fwd
                    .iter_mut()
                    .chain(self.bwd.iter_mut())
                    .chain(self.median.iter_mut())
                {
                    img.destroy(d);
                }
                self.mid.destroy(d);
                self.cut.destroy(d);
                self.dummy.destroy(d);
                self.free_neon(d);
                self.low_luma.destroy(d);
                if self.low_warp != vk::Pipeline::null() {
                    d.destroy_pipeline(self.low_warp, None);
                }
            }
            if gl_current {
                gl::glDeleteFramebuffers(1, &self.read_fbo);
                gl::glDeleteTextures(1, &self.upload);
                gl::glDeleteTextures(1, &self.diag);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn motion_check_requires_matching_motion() {
        let flat = [128, 0, 128, 0];
        let motion = [128, 0, 128, 1];
        assert_eq!(super::compare_motion(&flat, &flat), (true, false));
        assert_eq!(super::compare_motion(&flat, &motion), (false, true));
        assert_eq!(super::compare_motion(&motion, &motion), (true, true));
    }
    use super::*;

    #[test]
    fn decoder_lookahead_starts_at_the_second_endpoint() {
        assert_eq!(input_lead(0, 0), None);
        assert_eq!(input_lead(8, 7), None);
        assert_eq!(input_lead(8, 8), None);
        assert_eq!(input_lead(8, 9), Some(0));
        assert_eq!(input_lead(8, 10), Some(1));
        assert_eq!(input_lead(8, 11), Some(2));
    }

    #[test]
    fn default_preparation_uses_source_dimensions() {
        use super::PrepareAhead::*;
        for (w, h) in [(1920, 1080), (1080, 1920)] {
            assert!(FullHd.for_source(w, h).pyramid(Some(0), || true));
            assert!(!Off.for_source(w, h).pyramid(Some(0), || true));
        }
        for (w, h) in [(3840, 2160), (1280, 720)] {
            assert!(!FullHd.for_source(w, h).pyramid(Some(0), || unreachable!()));
            assert!(Current.for_source(w, h).pyramid(Some(0), || true));
            assert!(Future.for_source(w, h).pyramid(Some(1), || unreachable!()));
        }
    }

    #[test]
    fn current_preparation_only_for_the_required_second_endpoint() {
        use super::PrepareAhead::*;
        for lead in [None, Some(0), Some(1), Some(8)] {
            assert!(!Off.pyramid(lead, || unreachable!()));
            assert_eq!(
                Future.pyramid(lead, || unreachable!()),
                lead.is_some_and(|n| n > 0)
            );
            assert_eq!(Current.pyramid(lead, || true), lead == Some(0));
            assert!(!Current.pyramid(lead, || false));
        }
    }

    #[test]
    fn prepared_sources_survive_a_full_decoder_queue() {
        for base in 0..PACK_POSITIONS {
            let mut held = [None; PACK_POSITIONS];
            let last = base + 1 + smooth_timeline::rate::MAX_FRAMES_AHEAD;
            for frame in base..=last {
                held[frame % PACK_POSITIONS] = Some(frame);
            }
            for frame in base..=last {
                assert_eq!(held[frame % PACK_POSITIONS], Some(frame));
            }
        }
    }

    #[test]
    fn fine_specializations_are_scoped_to_measured_devices() {
        let mali = fine_variant("Mali-G76").unwrap();
        let adreno = fine_variant("Adreno (TM) 840").unwrap();
        assert_eq!(mali.0, "fine_g76");
        assert_eq!(adreno.0, "fine_840");
        assert_ne!(mali.1, adreno.1);
        for (_, code) in [mali, adreno] {
            assert_ne!(code, SPIRV[FINE].1);
        }
        for other in ["", "Mali-G76X", "Adreno (TM) 8400"] {
            assert!(fine_variant(other).is_none());
        }
    }
}
