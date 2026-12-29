//! Optional learned interpolation model (RIFE 4.25 lite flow/mask graph on
//! the HTP through [`crate::qnn::Session`]). It knows nothing about Vulkan,
//! GLES or timing. [`Worker`] keeps the session on one thread because a
//! session must stay on the thread that opened it. With rpcmem staging
//! ([`Staging::shared`]) the HTP reads and writes the tensors without a host
//! copy.
//!
//! The graph signature (tensor roles, NCHW or NHWC, FP16 or FP32) is read from
//! the prepared context and validated, never assumed. A shape that fits both
//! layouts is rejected. Content is scaled into the network size without
//! enlarging, placed top-left and zero-padded; see [`fit_content`].

use std::collections::VecDeque;
use std::ffi::CString;
use std::path::Path;
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::qnn::{DataType, ExecutionProfile, Session, TensorInfo};
use crate::SearchQuality;

/// Prepared context for [`SearchQuality::Standard`] inside the model directory.
pub const STANDARD_CONTEXT: &str = "rife-v81-standard.bin";
/// Prepared context for [`SearchQuality::Wide`] inside the model directory.
pub const WIDE_CONTEXT: &str = "rife-v81-wide.bin";
/// Diagnostic only: see [`diagnostic_fail_after_from_env`].
pub const FAIL_AFTER_ENV: &str = "SMOOTH_NPU_FAIL_AFTER";

/// Network side bounds accepted from metadata (RIFE needs multiples of 32).
const NETWORK_MULTIPLE: usize = 32;
const MAX_NETWORK: usize = 4096;
/// A sigmoid in FP16 lies in [0, 1]; anything beyond this slack means the
/// graph does not end in the expected sigmoid and is rejected.
const MASK_SLACK: f32 = 1.0 / 1024.0;
/// Recycled result buffers kept by a [`Worker`] (3 network-sized RGBA8
/// fields each, 295 KB at 192x128).
const SPARE_FIELDS: usize = 8;
/// Mapped output slots a caller should attach ([`Worker::attach_staging`]):
/// two pairs of phase results plus a kept midpoint; a job finding none free
/// unpacks into a [`Fields::Bytes`] buffer instead.
pub const STAGING_SLOTS: usize = 16;
/// Longest wait of [`Worker::attach_staging`] for the zero-copy registration.
const REGISTER_TIMEOUT: Duration = Duration::from_secs(5);
const LOG_TAG: &std::ffi::CStr = c"smoothframes";

pub fn context_file(quality: SearchQuality) -> &'static str {
    match quality {
        SearchQuality::Standard => STANDARD_CONTEXT,
        SearchQuality::Wide => WIDE_CONTEXT,
    }
}

#[cfg(target_os = "android")]
#[link(name = "log")]
extern "C" {
    fn __android_log_write(
        priority: std::ffi::c_int,
        tag: *const std::ffi::c_char,
        text: *const std::ffi::c_char,
    ) -> std::ffi::c_int;
}

/// One warning line in logcat (stderr off Android).
#[cfg(target_os = "android")]
pub fn log(message: &str) {
    let text = CString::new(message.replace('\0', " ")).unwrap_or_default();
    // SAFETY: both strings are NUL-terminated and outlive the call. 5 = WARN.
    unsafe {
        __android_log_write(5, LOG_TAG.as_ptr(), text.as_ptr());
    }
}

/// One warning line in logcat (stderr off Android).
#[cfg(not(target_os = "android"))]
pub fn log(message: &str) {
    let text = CString::new(message.replace('\0', " ")).unwrap_or_default();
    eprintln!("{}: {}", LOG_TAG.to_string_lossy(), text.to_string_lossy());
}

/// Diagnostic only, never read implicitly: parses `SMOOTH_NPU_FAIL_AFTER=n`
/// (fail the NPU deliberately once `n` neural outputs succeeded) and logs the
/// value. Unset is `None`; an unparsable value is an error.
pub fn diagnostic_fail_after_from_env() -> Result<Option<u64>, String> {
    match std::env::var(FAIL_AFTER_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("{FAIL_AFTER_ENV}: {e}")),
        Ok(value) => {
            let n = value.trim().parse::<u64>().map_err(|e| {
                format!("{FAIL_AFTER_ENV}={value:?}: expected a non-negative integer ({e})")
            })?;
            log(&format!(
                "diagnostic {FAIL_AFTER_ENV}={n}: the NPU session will be failed deliberately after {n} neural outputs"
            ));
            Ok(Some(n))
        }
    }
}

/// Content size of a `full` source inside a `net` network image: one uniform
/// scale `min(netW / fullW, netH / fullH, 1)`, each side rounded and kept in
/// `1..=net`. Network position = full position * content / full per axis.
pub fn fit_content(full: (usize, usize), net: (usize, usize)) -> (usize, usize) {
    let scale = (net.0 as f64 / full.0 as f64)
        .min(net.1 as f64 / full.1 as f64)
        .min(1.0);
    let side = |f: usize, n: usize| ((f as f64 * scale).round() as usize).clamp(1, n);
    (side(full.0, net.0), side(full.1, net.1))
}

// ---------------------------------------------------------------------------
// IEEE binary16

/// Round-to-nearest-even f32 -> f16 bits. NaN, infinity and finite values
/// that round beyond the f16 range are errors (never clamped).
pub fn f16_from_f32(value: f32) -> Result<u16, String> {
    let x = value.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let biased = ((x >> 23) & 0xff) as i32;
    let mantissa = x & 0x7f_ffff;
    if biased == 0xff {
        return Err(format!("non-finite value {value}"));
    }
    if biased == 0 {
        // f32 subnormal: far below half of the smallest f16 subnormal.
        return Ok(sign);
    }
    let e = biased - 112; // f16 biased exponent
    let m = mantissa | 0x80_0000; // 24-bit significand
    let bits = if e >= 1 {
        let mut k = (e as u32) << 10 | (mantissa >> 13);
        let rem = mantissa & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && k & 1 == 1) {
            k += 1; // may carry into the exponent, which is correct
        }
        k
    } else {
        // f16 subnormal: value = k * 2^-24 with k = m * 2^(biased - 126).
        let shift = (14 - e) as u32;
        if shift > 24 {
            0
        } else {
            let mut k = m >> shift;
            let rem = m & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            if rem > half || (rem == half && k & 1 == 1) {
                k += 1;
            }
            k
        }
    };
    if bits >= 0x7c00 {
        return Err(format!("value {value} overflows FP16"));
    }
    Ok(sign | bits as u16)
}

/// Exact IEEE half to single conversion by bit manipulation.
pub fn f32_from_f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let e = u32::from((bits >> 10) & 0x1f);
    let m = u32::from(bits & 0x3ff);
    match e {
        // Subnormal: m * 2^-24 is exact in f32.
        0 => {
            let v = m as f32 * f32::from_bits(0x3380_0000);
            if sign != 0 {
                -v
            } else {
                v
            }
        }
        0x1f => {
            if m == 0 {
                f32::from_bits(sign | 0x7f80_0000)
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(sign | ((e + 112) << 23) | (m << 13)),
    }
}

/// `f16_from_f32(i / 255)` for every byte `i`: the `frames` value of a source
/// byte, shared by the CPU pack and the GPU pack's lookup table.
pub fn byte_f16_table() -> Result<[u16; 256], String> {
    let mut table = [0u16; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        *slot = f16_from_f32(i as f32 / 255.0)?;
    }
    Ok(table)
}

// ---------------------------------------------------------------------------
// Signature

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Nchw,
    Nhwc,
}

#[derive(Clone, Copy, Debug)]
struct Port {
    /// Position in the session's input or output list.
    index: usize,
    dtype: DataType,
    layout: Layout,
    channels: usize,
}

#[derive(Clone, Copy, Debug)]
struct Signature {
    width: usize,
    height: usize,
    frames: Port,
    timestep: Port,
    flow: Port,
    mask: Port,
}

/// (name, dims, dtype) of one application tensor.
type Shape<'a> = (&'a str, &'a [u32], DataType);

fn shape_text(shapes: &[Shape]) -> String {
    shapes
        .iter()
        .map(|(n, d, t)| format!("{n}:{t:?}{d:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Layout and (height, width) of a rank-4 batch-1 tensor with `channels`
/// channels; `hw` pins the spatial size when already known.
fn layout_of(
    dims: &[u32],
    channels: usize,
    hw: Option<(usize, usize)>,
    what: &str,
) -> Result<(Layout, usize, usize), String> {
    if dims.len() != 4 || dims[0] != 1 {
        return Err(format!("{what} {dims:?}: need rank 4 with batch 1"));
    }
    let d: Vec<usize> = dims.iter().map(|&v| v as usize).collect();
    let fits = |h: usize, w: usize| hw.is_none_or(|known| known == (h, w));
    let mut found = Vec::new();
    if d[1] == channels && fits(d[2], d[3]) {
        found.push((Layout::Nchw, d[2], d[3]));
    }
    if d[3] == channels && fits(d[1], d[2]) {
        found.push((Layout::Nhwc, d[1], d[2]));
    }
    match found.as_slice() {
        [one] => Ok(*one),
        [] => Err(format!(
            "{what} {dims:?}: not NCHW/NHWC with {channels} channels{}",
            hw.map_or(String::new(), |(h, w)| format!(" at {w}x{h}"))
        )),
        _ => Err(format!("{what} {dims:?}: ambiguous between NCHW and NHWC")),
    }
}

impl Signature {
    fn from_shapes(inputs: &[Shape], outputs: &[Shape]) -> Result<Self, String> {
        let listing = || {
            format!(
                "inputs [{}] outputs [{}]",
                shape_text(inputs),
                shape_text(outputs)
            )
        };
        if inputs.len() != 2 || outputs.len() != 2 {
            return Err(format!(
                "need 2 inputs (frames, timestep) and 2 outputs (flow, mask); got {}",
                listing()
            ));
        }
        let elements = |dims: &[u32]| dims.iter().map(|&d| d as u64).product::<u64>();
        let scalars: Vec<usize> = (0..2).filter(|&i| elements(inputs[i].1) == 1).collect();
        let &[t_index] = scalars.as_slice() else {
            return Err(format!(
                "need exactly one single-element timestep input; got {}",
                listing()
            ));
        };
        let f_index = 1 - t_index;
        if inputs[f_index].0 == "timestep" || inputs[t_index].0 == "frames" {
            return Err(format!("input names contradict shapes: {}", listing()));
        }
        let (layout, height, width) = layout_of(inputs[f_index].1, 6, None, "frames")?;
        if width % NETWORK_MULTIPLE != 0
            || height % NETWORK_MULTIPLE != 0
            || width > MAX_NETWORK
            || height > MAX_NETWORK
        {
            return Err(format!("network {width}x{height} not a multiple of {NETWORK_MULTIPLE} within {MAX_NETWORK}"));
        }
        let hw = Some((height, width));
        let mut flow = None;
        let mut mask = None;
        for (index, &(name, dims, dtype)) in outputs.iter().enumerate() {
            let as_flow = layout_of(dims, 4, hw, "flow").ok();
            let as_mask = layout_of(dims, 1, hw, "mask").ok();
            match (as_flow, as_mask) {
                (Some(_), Some(_)) => return Err(format!("output {name}{dims:?} fits both flow and mask")),
                (Some((layout, _, _)), None) if name != "mask" && flow.is_none() => {
                    flow = Some(Port { index, dtype, layout, channels: 4 })
                }
                (None, Some((layout, _, _))) if name != "flow" && mask.is_none() => {
                    mask = Some(Port { index, dtype, layout, channels: 1 })
                }
                _ => return Err(format!("output {name}{dims:?} is neither a unique 4-channel flow nor a 1-channel mask at {width}x{height}; {}", listing())),
            }
        }
        let (Some(flow), Some(mask)) = (flow, mask) else {
            return Err(format!(
                "need one flow and one mask output; got {}",
                listing()
            ));
        };
        Ok(Signature {
            width,
            height,
            frames: Port {
                index: f_index,
                dtype: inputs[f_index].2,
                layout,
                channels: 6,
            },
            timestep: Port {
                index: t_index,
                dtype: inputs[t_index].2,
                layout: Layout::Nchw,
                channels: 1,
            },
            flow,
            mask,
        })
    }

    fn from_session(inputs: &[TensorInfo], outputs: &[TensorInfo]) -> Result<Self, String> {
        fn shapes(list: &[TensorInfo]) -> Vec<Shape<'_>> {
            list.iter()
                .map(|t| (t.name(), t.dims(), t.data_type()))
                .collect()
        }
        Self::from_shapes(&shapes(inputs), &shapes(outputs))
    }

    /// Element offset of (channel, row, column) in `port`.
    fn offset(&self, port: &Port, c: usize, y: usize, x: usize) -> usize {
        match port.layout {
            Layout::Nchw => (c * self.height + y) * self.width + x,
            Layout::Nhwc => (y * self.width + x) * port.channels + c,
        }
    }
}

fn kind(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Float16 => "f16",
        DataType::Float32 => "f32",
    }
}

fn layout_name(layout: Layout) -> &'static str {
    match layout {
        Layout::Nchw => "NCHW",
        Layout::Nhwc => "NHWC",
    }
}

/// Exact FP16 bits of element `index` (f32 rounded to nearest even).
fn half_at(bytes: &[u8], dtype: DataType, index: usize, what: &str) -> Result<u16, String> {
    match dtype {
        DataType::Float16 => {
            let bits = u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
            if bits & 0x7c00 == 0x7c00 {
                return Err(format!("{what}[{index}] non-finite (FP16 0x{bits:04x})"));
            }
            Ok(bits)
        }
        DataType::Float32 => {
            let value =
                f32::from_le_bytes(bytes[4 * index..4 * index + 4].try_into().unwrap_or([0; 4]));
            f16_from_f32(value).map_err(|e| format!("{what}[{index}]: {e}"))
        }
    }
}

// ---------------------------------------------------------------------------
// Model

/// Byte buffer aligned to 8 bytes (QNN requires element alignment).
struct Aligned {
    words: Vec<u64>,
    len: usize,
}

impl Aligned {
    fn new(len: usize) -> Self {
        Aligned {
            words: vec![0; len.div_ceil(8)],
            len,
        }
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: `words` owns at least `len` initialised bytes.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, borrowed exclusively.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.len) }
    }
}

/// Summary of one validated output set.
#[derive(Clone, Copy, Debug, Default)]
pub struct OutputStats {
    pub max_abs_flow: f32,
    pub mask_min: f32,
    pub mask_max: f32,
}

/// Opened, validated prepared graph with its own I/O buffers. `Session` is
/// `!Send`: a model stays on the thread that opened it ([`Worker`] or a probe).
pub struct Model {
    session: Session,
    signature: Signature,
    quality: SearchQuality,
    inputs: [Aligned; 2],
    outputs: [Aligned; 2],
    /// Source frame pair currently packed into `frames`.
    frames_key: Option<(u64, u64)>,
    byte_f16: [u16; 256],
    warm_up: OutputStats,
}

impl Model {
    /// Opens `<model_directory>/<context_file(quality)>` on the HTP runtime in
    /// `runtime_directory`, validates the signature, then executes zero
    /// frames at `t = 0.5` and validates the outputs.
    pub fn open(
        runtime_directory: &str,
        model_directory: &str,
        quality: SearchQuality,
    ) -> Result<Self, String> {
        Self::open_for_target(runtime_directory, model_directory, quality, 60.0)
    }

    /// Automatic playback policy: Balanced up to 60.5 fps (the display-rate tolerance),
    /// Maximum above it. Explicit diagnostic power overrides retain their strict parsing.
    pub fn open_for_target(
        runtime_directory: &str,
        model_directory: &str,
        quality: SearchQuality,
        target_fps: f64,
    ) -> Result<Self, String> {
        if !target_fps.is_finite() || target_fps <= 0.0 {
            return Err(format!("invalid NPU target rate {target_fps}"));
        }
        let mut options = crate::qnn::SessionOptions::from_env()?;
        if std::env::var_os(crate::qnn::POWER_ENV).is_none() {
            options.power = if target_fps <= 60.5 {
                crate::qnn::PowerProfile::Balanced
            } else {
                crate::qnn::PowerProfile::Maximum
            };
        }
        let file = context_file(quality);
        let path = Path::new(model_directory).join(file);
        if !path.is_file() {
            return Err(format!(
                "prepared context {file} not found in the model directory"
            ));
        }
        let path_text = path
            .to_str()
            .ok_or_else(|| format!("{file}: model path is not UTF-8"))?;
        let session = Session::open_with_options(runtime_directory, path_text, &options)
            .map_err(|e| format!("{file}: {e}"))?;
        let signature = Signature::from_session(session.inputs(), session.outputs())
            .map_err(|e| format!("{file}: {e}"))?;
        let size = |list: &[TensorInfo], i: usize| list[i].byte_size();
        let inputs = [
            Aligned::new(size(session.inputs(), 0)),
            Aligned::new(size(session.inputs(), 1)),
        ];
        let outputs = [
            Aligned::new(size(session.outputs(), 0)),
            Aligned::new(size(session.outputs(), 1)),
        ];
        let byte_f16 = byte_f16_table()?;
        let mut model = Model {
            session,
            signature,
            quality,
            inputs,
            outputs,
            frames_key: None,
            byte_f16,
            warm_up: OutputStats::default(),
        };
        // Zero frames (buffers start zeroed), mid phase.
        model
            .infer(0.5)
            .map_err(|e| format!("{file}: zero-input execution: {e}"))?;
        model.warm_up = model
            .validate()
            .map_err(|e| format!("{file}: zero-input output: {e}"))?;
        Ok(model)
    }

    /// Network (width, height) from the graph metadata.
    pub fn network_size(&self) -> (usize, usize) {
        (self.signature.width, self.signature.height)
    }

    /// Mapped-staging layout, for an all-FP16 NCHW signature only.
    fn staging_layout(&self) -> Option<StagingLayout> {
        let s = &self.signature;
        let f16_nchw = |p: &Port| p.dtype == DataType::Float16 && p.layout == Layout::Nchw;
        if !(f16_nchw(&s.frames) && f16_nchw(&s.flow) && f16_nchw(&s.mask)) {
            return None;
        }
        let n = s.width * s.height;
        Some(StagingLayout {
            net: (s.width, s.height),
            source_bytes: 6 * n,
            flow_bytes: 8 * n,
            slot_bytes: 10 * n,
            table: self.byte_f16,
        })
    }

    pub fn description(&self) -> String {
        let s = &self.signature;
        let w = &self.warm_up;
        format!(
            "RIFE 4.25 lite flow/mask ({}) network {}x{}, frames {}/{}, timestep {}, flow {}/{}, mask {}/{}; \
             zero-input check max|flow| {:.3} mask [{:.3}, {:.3}]; {}",
            context_file(self.quality),
            s.width,
            s.height,
            kind(s.frames.dtype),
            layout_name(s.frames.layout),
            kind(s.timestep.dtype),
            kind(s.flow.dtype),
            layout_name(s.flow.layout),
            kind(s.mask.dtype),
            layout_name(s.mask.layout),
            w.max_abs_flow,
            w.mask_min,
            w.mask_max,
            self.session.description(),
        )
    }

    /// Packs two resized sources (tight RGBA8 rows of `content` size, row 0
    /// first) into `frames`; skipped when `key` is already packed. Padding
    /// outside `content` is never written and stays zero.
    pub fn pack_frames(
        &mut self,
        key: (u64, u64),
        a: &[u8],
        b: &[u8],
        content: (usize, usize),
    ) -> Result<(), String> {
        if self.frames_key == Some(key) {
            return Ok(());
        }
        let s = self.signature;
        let (cw, ch) = content;
        if cw == 0 || ch == 0 || cw > s.width || ch > s.height {
            return Err(format!(
                "content {cw}x{ch} outside network {}x{}",
                s.width, s.height
            ));
        }
        if a.len() != cw * ch * 4 || b.len() != cw * ch * 4 {
            return Err(format!(
                "resized sources {} / {} bytes, expected {}",
                a.len(),
                b.len(),
                cw * ch * 4
            ));
        }
        self.frames_key = None;
        let port = s.frames;
        let table = self.byte_f16;
        let out = self.inputs[port.index].bytes_mut();
        if port.dtype == DataType::Float16 && port.layout == Layout::Nchw {
            pack_f16_nchw((s.width, s.height), &table, a, b, content, out);
            self.frames_key = Some(key);
            return Ok(());
        }
        for y in 0..ch {
            for x in 0..cw {
                let p = (y * cw + x) * 4;
                for c in 0..3 {
                    for (pair, source) in [(0, a), (3, b)] {
                        let index = s.offset(&port, pair + c, y, x);
                        let byte = source[p + c];
                        match port.dtype {
                            DataType::Float16 => out[2 * index..2 * index + 2]
                                .copy_from_slice(&table[byte as usize].to_le_bytes()),
                            DataType::Float32 => out[4 * index..4 * index + 4]
                                .copy_from_slice(&(byte as f32 / 255.0).to_le_bytes()),
                        }
                    }
                }
            }
        }
        self.frames_key = Some(key);
        Ok(())
    }

    /// One synchronous execution at output phase `t` (0 < t < 1).
    pub fn infer(&mut self, t: f32) -> Result<(), String> {
        self.infer_with(t, None, None)
    }

    /// [`infer`](Self::infer) with caller memory bound instead of the own
    /// buffers: `frames` as the `frames` input, `out` = [flow, mask] as the
    /// outputs. The timestep stays in the own buffer.
    fn infer_with(
        &mut self,
        t: f32,
        frames: Option<&[u8]>,
        out: Option<[&mut [u8]; 2]>,
    ) -> Result<(), String> {
        if !(t > 0.0 && t < 1.0) {
            return Err(format!("timestep {t} outside (0, 1)"));
        }
        let s = self.signature;
        write_timestep(
            s.timestep.dtype,
            t,
            self.inputs[s.timestep.index].bytes_mut(),
        )?;
        let mut inputs = [self.inputs[0].bytes(), self.inputs[1].bytes()];
        if let Some(frames) = frames {
            inputs[s.frames.index] = frames;
        }
        match out {
            Some([flow, mask]) => {
                let mut outputs = if s.flow.index == 0 {
                    [flow, mask]
                } else {
                    [mask, flow]
                };
                self.session.execute(&inputs, &mut outputs)
            }
            None => {
                let [first, second] = &mut self.outputs;
                let mut outputs = [first.bytes_mut(), second.bytes_mut()];
                self.session.execute(&inputs, &mut outputs)
            }
        }
    }

    /// Registers every tensor of the graph in the rpcmem staging memory
    /// (zero copy): each pair offset of `frames`, a timestep
    /// block of its own, and flow and mask of every output slot. On error
    /// every handle registered so far is deregistered again.
    fn register_staging(
        &mut self,
        staging: &Staging,
        layout: &StagingLayout,
    ) -> Result<Registered, String> {
        let [inputs, outputs] = staging
            .shared
            .ok_or("staging is not rpcmem shared memory")?;
        let s = self.signature;
        // Outlives the deregistration below on every path.
        let timestep = crate::rpcmem::Block::alloc(
            self.session.inputs()[s.timestep.index].byte_size(),
            "timestep",
        )?;
        let result = (|| -> Result<Registered, String> {
            let timestep_id = self.session.register(
                false,
                s.timestep.index,
                timestep.fd(),
                timestep.size(),
                0,
            )?;
            // A pair's tensor starts at any source position but the last copy.
            let pairs = (staging.inputs_len / layout.source_bytes).saturating_sub(1);
            let mut frames = Vec::with_capacity(pairs);
            for p in 0..pairs {
                frames.push(self.session.register(
                    false,
                    s.frames.index,
                    inputs.fd,
                    inputs.total,
                    p * layout.source_bytes,
                )?);
            }
            let mut slots = Vec::with_capacity(staging.slots);
            for slot in 0..staging.slots {
                let at = slot * layout.slot_bytes;
                let flow =
                    self.session
                        .register(true, s.flow.index, outputs.fd, outputs.total, at)?;
                let mask = self.session.register(
                    true,
                    s.mask.index,
                    outputs.fd,
                    outputs.total,
                    at + layout.flow_bytes,
                )?;
                slots.push([flow, mask]);
            }
            Ok(Registered {
                timestep: None,
                timestep_id,
                frames,
                slots,
                source_bytes: layout.source_bytes,
            })
        })();
        match result {
            Ok(registered) => Ok(Registered {
                timestep: Some(timestep),
                ..registered
            }),
            Err(e) => {
                if let Err(d) = self.session.deregister_all() {
                    log(&format!(
                        "zero copy: deregister after a failed registration: {d}"
                    ));
                }
                Err(e)
            }
        }
    }

    /// [`infer_with`](Self::infer_with) on registered memory: the pair tensor
    /// at byte `offset` of the staging inputs, output slot `slot`.
    fn infer_registered(
        &mut self,
        t: f32,
        reg: &mut Registered,
        offset: usize,
        slot: usize,
    ) -> Result<(), String> {
        if !(t > 0.0 && t < 1.0) {
            return Err(format!("timestep {t} outside (0, 1)"));
        }
        let s = self.signature;
        let frames = offset
            .is_multiple_of(reg.source_bytes)
            .then(|| reg.frames.get(offset / reg.source_bytes))
            .flatten();
        let (Some(&frames), Some(&[flow, mask])) = (frames, reg.slots.get(slot)) else {
            return Err(format!(
                "zero copy: no registered tensor at frames offset {offset} / output slot {slot}"
            ));
        };
        let len = self.session.inputs()[s.timestep.index].byte_size();
        let block = reg
            .timestep
            .as_ref()
            .ok_or("zero copy: timestep block missing")?;
        // SAFETY: the block is at least `len` bytes and only this thread writes it,
        // between executes (graphExecute is synchronous).
        write_timestep(s.timestep.dtype, t, unsafe {
            std::slice::from_raw_parts_mut(block.ptr(), len)
        })?;
        let mut inputs = [0u32; 2];
        inputs[s.frames.index] = frames;
        inputs[s.timestep.index] = reg.timestep_id;
        let mut outputs = [0u32; 2];
        outputs[s.flow.index] = flow;
        outputs[s.mask.index] = mask;
        self.session.execute_registered(&inputs, &outputs)
    }

    fn validate(&self) -> Result<OutputStats, String> {
        self.convert(None)
    }

    /// Evidence of the latest successful execute.
    pub fn last_profile(&self) -> Option<&ExecutionProfile> {
        self.session.last_profile()
    }

    /// Writes the last outputs as network-sized RGBA8 texel rows: `flow_a`
    /// and `flow_b` hold (x, y) FP16 pairs, `mask` the FP16 weight of A in
    /// bytes 0-1. Non-finite, overflowing or out-of-range values fail.
    pub fn unpack(
        &self,
        flow_a: &mut [u8],
        flow_b: &mut [u8],
        mask: &mut [u8],
    ) -> Result<OutputStats, String> {
        self.convert(Some([flow_a, flow_b, mask]))
    }

    fn convert(&self, mut targets: Option<[&mut [u8]; 3]>) -> Result<OutputStats, String> {
        let s = &self.signature;
        let texels = s.width * s.height * 4;
        if let Some(t) = &targets {
            if t.iter().any(|b| b.len() != texels) {
                return Err(format!("upload slices must be {texels} bytes"));
            }
        }
        let flow = self.outputs[s.flow.index].bytes();
        let mask = self.outputs[s.mask.index].bytes();
        if s.flow.dtype == DataType::Float16
            && s.mask.dtype == DataType::Float16
            && s.flow.layout == Layout::Nchw
            && s.mask.layout == Layout::Nchw
        {
            return convert_f16_nchw(s.width * s.height, flow, mask, targets);
        }
        let mut stats = OutputStats {
            max_abs_flow: 0.0,
            mask_min: f32::INFINITY,
            mask_max: f32::NEG_INFINITY,
        };
        for y in 0..s.height {
            for x in 0..s.width {
                let mut h = [0u16; 4];
                for (c, slot) in h.iter_mut().enumerate() {
                    *slot = half_at(flow, s.flow.dtype, s.offset(&s.flow, c, y, x), "flow")?;
                    stats.max_abs_flow = stats.max_abs_flow.max(f32_from_f16(*slot).abs());
                }
                let index = s.offset(&s.mask, 0, y, x);
                let m = half_at(mask, s.mask.dtype, index, "mask")?;
                let value = f32_from_f16(m);
                if !(-MASK_SLACK..=1.0 + MASK_SLACK).contains(&value) {
                    return Err(format!("mask[{index}] = {value} outside [0, 1]: graph output is not a sigmoid weight"));
                }
                stats.mask_min = stats.mask_min.min(value);
                stats.mask_max = stats.mask_max.max(value);
                if let Some([fa, fb, mk]) = &mut targets {
                    let p = (y * s.width + x) * 4;
                    fa[p..p + 2].copy_from_slice(&h[0].to_le_bytes());
                    fa[p + 2..p + 4].copy_from_slice(&h[1].to_le_bytes());
                    fb[p..p + 2].copy_from_slice(&h[2].to_le_bytes());
                    fb[p + 2..p + 4].copy_from_slice(&h[3].to_le_bytes());
                    mk[p..p + 2].copy_from_slice(&m.to_le_bytes());
                    mk[p + 2..p + 4].copy_from_slice(&[0, 0]);
                }
            }
        }
        Ok(stats)
    }
}

/// [`Model::pack_frames`] for an FP16 NCHW `frames` tensor of network size
/// `net`: the same bytes at the same indices as its generic loop, written one
/// plane row at a time. Element (channel k, y, x) sits at
/// `(k * net_h + y) * net_w + x`; A fills channels 0-2, B channels 3-5.
fn pack_f16_nchw(
    net: (usize, usize),
    table: &[u16; 256],
    a: &[u8],
    b: &[u8],
    content: (usize, usize),
    out: &mut [u8],
) {
    let (nw, nh) = net;
    let (cw, ch) = content;
    for (pair, source) in [(0, a), (3, b)] {
        for c in 0..3 {
            for y in 0..ch {
                let row = ((pair + c) * nh + y) * nw;
                let dst = &mut out[2 * row..2 * (row + cw)];
                let src = &source[y * cw * 4..(y + 1) * cw * 4];
                for (half, texel) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0.iter())
                {
                    half.copy_from_slice(&table[texel[c] as usize].to_le_bytes());
                }
            }
        }
    }
}

/// [`Model::convert`] for FP16 NCHW flow (4 planes) and mask (1 plane):
/// the same checks, statistics and texel bytes, read plane by plane.
fn convert_f16_nchw(
    n: usize,
    flow: &[u8],
    mask: &[u8],
    targets: Option<[&mut [u8]; 3]>,
) -> Result<OutputStats, String> {
    fn halves(bytes: &[u8]) -> impl Iterator<Item = u16> + '_ {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|h| u16::from_le_bytes([h[0], h[1]]))
    }
    let (flow, mask) = (&flow[..8 * n], &mask[..2 * n]);
    // Branch-free reductions over the half bits, checked once at the end; a
    // failing set is rescanned by the per-texel loop for its first offending
    // index. A finite half orders by magnitude like its low 15 bits, and the
    // mask key (-magnitude - 1 for a set sign bit) orders halves like their
    // values, with -0 below +0 as `f32::min` ranks them.
    let max_flow_bits = halves(flow).fold(0u16, |m, bits| m.max(bits & 0x7fff));
    let key = |bits: u16| {
        if bits & 0x8000 == 0 {
            i32::from(bits)
        } else {
            -i32::from(bits & 0x7fff) - 1
        }
    };
    let (min_key, max_key) = halves(mask).fold((i32::MAX, i32::MIN), |(lo, hi), bits| {
        (lo.min(key(bits)), hi.max(key(bits)))
    });
    // -MASK_SLACK is FP16 0x9400 and 1 + MASK_SLACK is 0x3c01.
    if max_flow_bits >= 0x7c00 || min_key < -0x1401 || max_key > 0x3c01 {
        return convert_f16_nchw_texels(n, flow, mask, None);
    }
    let from_key = |k: i32| {
        f32_from_f16(if k >= 0 {
            k as u16
        } else {
            0x8000 | (-k - 1) as u16
        })
    };
    if let Some([fa, fb, mk]) = targets {
        // Texel i of flow_a is (plane 0, plane 1)[i], of flow_b (plane 2, plane 3)[i].
        for (target, planes) in [(fa, &flow[..4 * n]), (fb, &flow[4 * n..])] {
            let (x, y) = planes.split_at(2 * n);
            for ((texel, x), y) in target
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(x.as_chunks::<2>().0.iter())
                .zip(y.as_chunks::<2>().0.iter())
            {
                texel[..2].copy_from_slice(x);
                texel[2..].copy_from_slice(y);
            }
        }
        for (texel, m) in mk
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(mask.as_chunks::<2>().0.iter())
        {
            texel[..2].copy_from_slice(m);
            texel[2..].copy_from_slice(&[0, 0]);
        }
    }
    Ok(OutputStats {
        max_abs_flow: f32_from_f16(max_flow_bits),
        mask_min: from_key(min_key),
        mask_max: from_key(max_key),
    })
}

/// The per-texel form of [`convert_f16_nchw`]: the reference for its output
/// bytes and the source of its error messages.
fn convert_f16_nchw_texels(
    n: usize,
    flow: &[u8],
    mask: &[u8],
    mut targets: Option<[&mut [u8]; 3]>,
) -> Result<OutputStats, String> {
    let half = |bytes: &[u8], i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    let mut max_flow_bits = 0u16;
    let mut mask_min = f32::INFINITY;
    let mut mask_max = f32::NEG_INFINITY;
    for i in 0..n {
        let h = [
            half(flow, i),
            half(flow, n + i),
            half(flow, 2 * n + i),
            half(flow, 3 * n + i),
        ];
        for (c, &bits) in h.iter().enumerate() {
            if bits & 0x7c00 == 0x7c00 {
                return Err(format!(
                    "flow[{}] non-finite (FP16 0x{bits:04x})",
                    c * n + i
                ));
            }
            // Finite halves order by magnitude like their low 15 bits.
            max_flow_bits = max_flow_bits.max(bits & 0x7fff);
        }
        let m = half(mask, i);
        if m & 0x7c00 == 0x7c00 {
            return Err(format!("mask[{i}] non-finite (FP16 0x{m:04x})"));
        }
        let value = f32_from_f16(m);
        if !(-MASK_SLACK..=1.0 + MASK_SLACK).contains(&value) {
            return Err(format!(
                "mask[{i}] = {value} outside [0, 1]: graph output is not a sigmoid weight"
            ));
        }
        mask_min = mask_min.min(value);
        mask_max = mask_max.max(value);
        if let Some([fa, fb, mk]) = &mut targets {
            let p = 4 * i;
            fa[p..p + 2].copy_from_slice(&h[0].to_le_bytes());
            fa[p + 2..p + 4].copy_from_slice(&h[1].to_le_bytes());
            fb[p..p + 2].copy_from_slice(&h[2].to_le_bytes());
            fb[p + 2..p + 4].copy_from_slice(&h[3].to_le_bytes());
            mk[p..p + 2].copy_from_slice(&m.to_le_bytes());
            mk[p + 2..p + 4].copy_from_slice(&[0, 0]);
        }
    }
    Ok(OutputStats {
        max_abs_flow: f32_from_f16(max_flow_bits),
        mask_min,
        mask_max,
    })
}

/// Availability probe (no EGL/Vulkan needed): opens the real session for
/// `quality`, validates the signature, executes zero frames at `t = 0.5` and
/// checks finite flow and an in-range mask. Loading the runtime library
/// alone never reports success. The result states what was checked; the
/// QNN wall time printed by the session is one measured cold execution,
/// not a throughput figure.
pub fn probe(
    runtime_directory: &str,
    model_directory: &str,
    quality: SearchQuality,
) -> Result<String, String> {
    let model = Model::open(runtime_directory, model_directory, quality)?;
    Ok(format!(
        "NPU learned interpolation available (signature and zero-input execution verified): {}",
        model.description()
    ))
}

// ---------------------------------------------------------------------------
// Worker

/// One execution: source frames (A, B) and the bits of the output phase.
/// Results are matched on the whole key, never on part of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobKey {
    pub frames: (u64, u64),
    pub t_bits: u32,
}

impl JobKey {
    pub fn new(frames: (u64, u64), t: f32) -> Self {
        JobKey {
            frames,
            t_bits: t.to_bits(),
        }
    }
    pub fn t(&self) -> f32 {
        f32::from_bits(self.t_bits)
    }
}

/// The timestep input of `dtype` at phase `t`.
fn write_timestep(dtype: DataType, t: f32, slot: &mut [u8]) -> Result<(), String> {
    match dtype {
        DataType::Float16 => slot.copy_from_slice(&f16_from_f32(t)?.to_le_bytes()),
        DataType::Float32 => slot.copy_from_slice(&t.to_le_bytes()),
    }
    Ok(())
}

/// Mapped-staging layout of an FP16 NCHW signature ([`Worker::staging_layout`]).
/// A source's three `frames` planes (A's half of the tensor, or B's) are
/// `source_bytes` long, network size, padding 0x0000; the `frames` tensor of
/// a pair is A's planes immediately followed by B's. An output slot holds the
/// four flow planes (`flow_bytes`), then the mask plane, as the model writes them.
#[derive(Clone, Copy, Debug)]
pub struct StagingLayout {
    pub net: (usize, usize),
    pub source_bytes: usize,
    pub flow_bytes: usize,
    pub slot_bytes: usize,
    /// [`byte_f16_table`]: the half of each source byte.
    pub table: [u16; 256],
}

/// Caller memory the worker binds as RAW client buffers, or registers with
/// QNN when it is rpcmem shared memory ([`Worker::attach_staging`]).
#[derive(Clone, Copy)]
pub struct Staging {
    /// Packed sources; a mapped job's `frames` tensor lies at its offset.
    pub inputs: *const u8,
    pub inputs_len: usize,
    /// `slots` output slots of [`StagingLayout::slot_bytes`] each.
    pub outputs: *mut u8,
    pub slots: usize,
    /// The rpcmem blocks under `inputs` and `outputs` (each starting at
    /// byte 0 of its block), for zero copy; None binds RAW pointers.
    pub shared: Option<[SharedBuffer; 2]>,
}

/// An rpcmem block QNN may register: its fd and whole size.
#[derive(Clone, Copy, Debug)]
pub struct SharedBuffer {
    pub fd: i32,
    pub total: usize,
}

/// QNN handles of the attached staging memory, owned by the worker thread
/// (deregistered before the session closes and before the caller frees it).
struct Registered {
    /// Always Some once built; dropped after the deregistration.
    timestep: Option<crate::rpcmem::Block>,
    timestep_id: u32,
    /// `frames` tensor id per pair offset (`offset / source_bytes`).
    frames: Vec<u32>,
    /// (flow, mask) ids per output slot.
    slots: Vec<[u32; 2]>,
    source_bytes: usize,
}

/// Zero-copy registration requested by [`Worker::attach_staging`].
#[derive(Default)]
enum Registration {
    #[default]
    None,
    Pending,
    Done(Result<(), String>),
}

// SAFETY: plain addresses; `attach_staging` states the lifetime and access rules.
unsafe impl Send for Staging {}

impl Staging {
    /// # Safety
    /// As [`Worker::attach_staging`]; the range is not written while borrowed.
    unsafe fn frames<'a>(self, offset: usize, len: usize) -> Result<&'a [u8], String> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.inputs_len)
        {
            return Err(format!(
                "mapped frames {offset}+{len} outside {} bytes",
                self.inputs_len
            ));
        }
        Ok(std::slice::from_raw_parts(self.inputs.add(offset), len))
    }

    /// (flow, mask) of output slot `slot`.
    /// # Safety
    /// As [`Worker::attach_staging`]; the worker owns the slot (taken from the free list).
    unsafe fn slot<'a>(
        self,
        slot: usize,
        layout: &StagingLayout,
    ) -> Result<(&'a mut [u8], &'a mut [u8]), String> {
        if slot >= self.slots {
            return Err(format!("output slot {slot} outside {}", self.slots));
        }
        let all = std::slice::from_raw_parts_mut(
            self.outputs.add(slot * layout.slot_bytes),
            layout.slot_bytes,
        );
        Ok(all.split_at_mut(layout.flow_bytes))
    }
}

/// Inputs of one job.
enum Sources {
    /// Resized content RGBA8 rows of A and B (see [`Model::pack_frames`]).
    Bytes {
        a: Arc<Vec<u8>>,
        b: Arc<Vec<u8>>,
        content: (usize, usize),
    },
    /// The packed `frames` tensor at `offset` of the staging inputs. The
    /// caller rewrites a source there only while no job holds its token.
    Mapped { offset: usize, _hold: [Arc<()>; 2] },
}

/// The result of one job ([`Worker::take`]); hand it back with [`Worker::recycle`].
pub enum Fields {
    /// A flow, B flow and mask texel rows (network size each, see [`Model::unpack`]).
    Bytes(Vec<u8>),
    /// A validated staging output slot ([`StagingLayout`]), untouched until recycled.
    Mapped(usize),
}

struct Job {
    key: JobKey,
    sources: Sources,
    submitted: Instant,
}

#[derive(Default)]
struct WorkerState {
    queue: VecDeque<Job>,
    running: Option<JobKey>,
    /// Finished jobs: their fields or the model error.
    done: Vec<(JobKey, Result<Fields, String>)>,
    /// Field buffers the owner handed back ([`Worker::recycle`]); a job
    /// takes one instead of allocating. At most [`SPARE_FIELDS`].
    spare: Vec<Vec<u8>>,
    /// Attached mapped memory and its free output slots (a job takes one).
    staging: Option<Staging>,
    free: Vec<usize>,
    registration: Registration,
    /// First model error of any job; the session is gone after it.
    failure: Option<String>,
    stop: bool,
    /// Executions finished by the worker (successful or not).
    executes: u64,
    /// Summed pack, infer and unpack (or validation) microseconds of those executions.
    phase_us: [u64; 3],
    /// Executions with mapped `frames`, with mapped outputs, and on
    /// registered memory (zero copy).
    mapped: [u64; 3],
}

struct WorkerShared {
    state: Mutex<WorkerState>,
    /// Signals the worker: a job was queued or `stop` was set.
    work: Condvar,
    /// Signals the owner: a job finished.
    ready: Condvar,
}

impl WorkerShared {
    fn lock(&self) -> MutexGuard<'_, WorkerState> {
        // A panic while holding the lock leaves plain data; keep using it.
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// The learned model on a dedicated thread. The session is opened, executed
/// and closed on that thread only; the owner queues jobs keyed by
/// [`JobKey`] and later takes the unpacked fields. The worker runs jobs in
/// queue order (pair order, then submission order; see [`Worker::submit`]). After the first model error it records the reason,
/// drops every queued job, closes the session and exits; later submissions
/// are refused. [`shutdown`](Self::shutdown) (also on drop) cancels queued
/// jobs and joins the thread, so no job outlives the owner.
pub struct Worker {
    shared: Arc<WorkerShared>,
    thread: Option<JoinHandle<()>>,
    net: (usize, usize),
    quality: SearchQuality,
    /// [`Model::description`] right after the zero-input check.
    description: String,
    layout: Option<StagingLayout>,
}

impl Worker {
    /// Opens the model on a new thread as [`Model::open_for_target`] does and
    /// waits for the result. With `SMOOTH_PLAYER_QNN_PROFILE` set, every
    /// execute logs one line (queue wait, job time, QNN wall and HTP times).
    pub fn open(
        runtime_directory: &str,
        model_directory: &str,
        quality: SearchQuality,
        target_fps: f64,
    ) -> Result<Self, String> {
        let shared = Arc::new(WorkerShared {
            state: Mutex::new(WorkerState::default()),
            work: Condvar::new(),
            ready: Condvar::new(),
        });
        let profile_log = matches!(
            std::env::var(crate::qnn::PROFILE_ENV).as_deref(),
            Ok("basic") | Ok("detailed")
        );
        let (opened, wait_open) = mpsc::sync_channel(1);
        let runtime = runtime_directory.to_owned();
        let models = model_directory.to_owned();
        let state = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("smooth-npu".into())
            .spawn(move || {
                let mut model = match Model::open_for_target(&runtime, &models, quality, target_fps)
                {
                    Ok(model) => model,
                    Err(e) => {
                        let _ = opened.send(Err(e));
                        return;
                    }
                };
                if opened
                    .send(Ok((
                        model.network_size(),
                        model.description(),
                        model.staging_layout(),
                    )))
                    .is_err()
                {
                    return;
                }
                run_jobs(&mut model, &state, profile_log);
            })
            .map_err(|e| format!("NPU worker thread: {e}"))?;
        let mut worker = Worker {
            shared,
            thread: Some(thread),
            net: (0, 0),
            quality,
            description: String::new(),
            layout: None,
        };
        match wait_open.recv() {
            Ok(Ok((net, description, layout))) => {
                worker.net = net;
                worker.description = description;
                worker.layout = layout;
                Ok(worker)
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Err("NPU worker thread ended while opening the model".into()),
        }
    }

    pub fn network_size(&self) -> (usize, usize) {
        self.net
    }

    pub fn quality(&self) -> SearchQuality {
        self.quality
    }

    pub fn description(&self) -> &str {
        &self.description
    }

    /// The staging layout, or None when the signature is not all-FP16 NCHW
    /// (then only [`submit`](Self::submit) and [`Fields::Bytes`] apply).
    pub fn staging_layout(&self) -> Option<StagingLayout> {
        self.layout
    }

    /// Lets later jobs use mapped memory laid out as [`staging_layout`](Self::staging_layout):
    /// [`submit_mapped`](Self::submit_mapped) jobs read their `frames` from
    /// `inputs`, and every job writes into a free output slot if one is left
    /// (its result is then [`Fields::Mapped`]). With [`Staging::shared`] the
    /// worker thread first registers every tensor with QNN (waited for here,
    /// at most [`REGISTER_TIMEOUT`]); on failure nothing is attached, the
    /// worker holds no handle and the reason is returned, so the caller can
    /// attach other memory. Jobs whose `frames` and output slot are both
    /// registered then execute on handles (zero copy); any other job binds
    /// RAW pointers for all its tensors, never a mix.
    ///
    /// # Safety
    /// Both ranges stay mapped and host-visible until [`shutdown`](Self::shutdown)
    /// returned (and the rpcmem blocks allocated). The caller never writes an
    /// input range a queued or running job holds (its tokens), and touches an
    /// output slot only between taking it and recycling it; device writes to
    /// `inputs` are complete before the job is submitted, host writes to a
    /// slot are made visible to the device by the caller.
    pub unsafe fn attach_staging(&self, staging: Staging) -> Result<(), String> {
        let layout = self.layout.ok_or("staging needs an FP16 NCHW signature")?;
        if staging.inputs.is_null()
            || staging.outputs.is_null()
            || staging.inputs_len < 2 * layout.source_bytes
            || staging.slots == 0
        {
            return Err(format!(
                "staging inputs {} bytes / {} output slots too small",
                staging.inputs_len, staging.slots
            ));
        }
        let mut s = self.shared.lock();
        if s.stop || s.failure.is_some() || s.staging.is_some() {
            return Err("staging attached after a failure, a shutdown or another staging".into());
        }
        s.staging = Some(staging);
        if staging.shared.is_some() {
            s.registration = Registration::Pending;
            self.shared.work.notify_all();
            let deadline = Instant::now() + REGISTER_TIMEOUT;
            while matches!(s.registration, Registration::Pending) && !s.stop && s.failure.is_none()
            {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                s = self
                    .shared
                    .ready
                    .wait_timeout(s, left)
                    .unwrap_or_else(|p| p.into_inner())
                    .0;
            }
            let outcome = match std::mem::take(&mut s.registration) {
                Registration::Done(result) => result,
                // The worker takes no job before it answers, so a late
                // answer is a stuck worker: refuse rather than wait on.
                Registration::Pending => Err(format!(
                    "QNN registration did not finish within {REGISTER_TIMEOUT:?}"
                )),
                Registration::None => Err("QNN registration not answered".into()),
            };
            if let Err(e) = outcome {
                s.staging = None;
                return Err(e);
            }
        }
        s.free = (0..staging.slots).rev().collect();
        Ok(())
    }

    /// Queues `key` unless it is queued, running or finished already.
    /// Refused (false) after a failure or shutdown. The queue is ordered by
    /// need: a job goes before every queued job of a later
    /// pair (larger A frame) and after the queued jobs of its own and earlier
    /// pairs, so a flagged pair's phase jobs never wait behind the next
    /// pair's t = 0.5 seed. A job's result does not depend on the order.
    pub fn submit(
        &self,
        key: JobKey,
        a: &Arc<Vec<u8>>,
        b: &Arc<Vec<u8>>,
        content: (usize, usize),
    ) -> bool {
        self.queue(key, || Sources::Bytes {
            a: Arc::clone(a),
            b: Arc::clone(b),
            content,
        })
    }

    /// [`submit`](Self::submit) for a pair already packed at `offset` of the
    /// staging inputs; the job holds clones of `hold` (A's and B's tokens)
    /// until it is dropped or finished. Refused without attached staging.
    pub fn submit_mapped(&self, key: JobKey, offset: usize, hold: [&Arc<()>; 2]) -> bool {
        if self.shared.lock().staging.is_none() {
            return false;
        }
        self.queue(key, || Sources::Mapped {
            offset,
            _hold: hold.map(Arc::clone),
        })
    }

    fn queue(&self, key: JobKey, sources: impl FnOnce() -> Sources) -> bool {
        let mut s = self.shared.lock();
        if s.stop || s.failure.is_some() {
            return false;
        }
        if s.running == Some(key)
            || s.queue.iter().any(|j| j.key == key)
            || s.done.iter().any(|(k, _)| *k == key)
        {
            return true;
        }
        let at = s
            .queue
            .iter()
            .position(|j| j.key.frames.0 > key.frames.0)
            .unwrap_or(s.queue.len());
        s.queue.insert(
            at,
            Job {
                key,
                sources: sources(),
                submitted: Instant::now(),
            },
        );
        self.shared.work.notify_one();
        true
    }

    /// Takes the result of `key`, waiting at most `timeout` for it. Any
    /// recorded failure (of whichever job) is returned instead.
    pub fn take(&self, key: JobKey, timeout: Duration) -> Result<Fields, String> {
        self.take_until(key, Instant::now() + timeout)?
            .ok_or_else(|| {
                format!(
                    "NPU result for frames {:?} t={} not ready within {} ms",
                    key.frames,
                    key.t(),
                    timeout.as_millis()
                )
            })
    }

    /// Missing the playback deadline leaves the job and its storage owned by
    /// the worker. A later retain discards any unwanted completed result.
    pub fn take_until(&self, key: JobKey, deadline: Instant) -> Result<Option<Fields>, String> {
        let mut s = self.shared.lock();
        loop {
            if let Some(reason) = &s.failure {
                return Err(reason.clone());
            }
            if let Some(i) = s.done.iter().position(|(k, _)| *k == key) {
                return s.done.swap_remove(i).1.map(Some);
            }
            if s.running != Some(key) && !s.queue.iter().any(|j| j.key == key) {
                return Err(format!(
                    "NPU job frames {:?} t={} was never queued",
                    key.frames,
                    key.t()
                ));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            s = self
                .shared
                .ready
                .wait_timeout(s, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Hands taken fields back once the owner no longer reads them (for a
    /// mapped slot: no pending device work reads it); a later job overwrites
    /// them instead of allocating. Beyond `SPARE_FIELDS` kept buffers the
    /// extra one is freed (after the lock is released).
    pub fn recycle(&self, fields: Fields) {
        let mut s = self.shared.lock();
        match fields {
            Fields::Bytes(bytes) if s.spare.len() < SPARE_FIELDS => s.spare.push(bytes),
            Fields::Bytes(_) => {}
            Fields::Mapped(slot) => s.free.push(slot),
        }
    }

    /// Drops queued jobs and finished results whose key fails `keep` (their
    /// output slots return to the free list). A running job completes; its
    /// result is dropped by a later call.
    pub fn retain(&self, keep: impl Fn(&JobKey) -> bool) {
        let mut s = self.shared.lock();
        s.queue.retain(|j| keep(&j.key));
        let mut freed = Vec::new();
        s.done.retain(|(k, result)| {
            let kept = keep(k);
            if let (false, Ok(Fields::Mapped(slot))) = (kept, result) {
                freed.push(*slot);
            }
            kept
        });
        s.free.extend(freed);
    }

    pub fn running_before(&self, base: u64) -> bool {
        self.shared
            .lock()
            .running
            .is_some_and(|job| job.frames.0 < base)
    }

    /// First model error of any job, if one happened.
    pub fn failure(&self) -> Option<String> {
        self.shared.lock().failure.clone()
    }

    pub fn executes(&self) -> u64 {
        self.shared.lock().executes
    }

    /// Summed pack, infer and unpack (or validation) microseconds of all executions.
    pub fn phase_us(&self) -> [u64; 3] {
        self.shared.lock().phase_us
    }

    /// Executions with mapped `frames`, with mapped outputs, and on
    /// registered memory (zero copy).
    pub fn mapped(&self) -> [u64; 3] {
        self.shared.lock().mapped
    }

    /// Cancels queued jobs, lets a running execute finish, then joins the
    /// thread (the session closes there). Idempotent.
    pub fn shutdown(&mut self) {
        {
            let mut s = self.shared.lock();
            s.stop = true;
            s.queue.clear();
            s.done.clear();
            self.shared.work.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            if thread.join().is_err() {
                log("NPU worker thread panicked");
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Worker thread body: runs queued jobs until `stop` or the first error,
/// then deregisters the zero-copy handles (before the session closes and
/// before the owner, which joins this thread first, frees the memory).
fn run_jobs(model: &mut Model, shared: &WorkerShared, profile_log: bool) {
    let mut registered = None;
    run_loop(model, shared, profile_log, &mut registered);
    if let Some(handles) = registered.take() {
        if let Err(e) = model.session.deregister_all() {
            log(&format!("zero copy: {e}"));
        }
        // The timestep block goes after its handle.
        drop(handles);
    }
}

fn run_loop(
    model: &mut Model,
    shared: &WorkerShared,
    profile_log: bool,
    registered: &mut Option<Registered>,
) {
    let layout = model.staging_layout();
    loop {
        let (job, spare, staging, slot) = {
            let mut s = shared.lock();
            loop {
                if s.stop {
                    return;
                }
                if matches!(s.registration, Registration::Pending) {
                    // Answered before any job runs, under the lock: no job
                    // can take the staging in between.
                    let outcome = match (s.staging, layout) {
                        (Some(staging), Some(layout)) => model
                            .register_staging(&staging, &layout)
                            .map(|r| *registered = Some(r)),
                        _ => Err("zero copy: no staging or no FP16 NCHW layout to register".into()),
                    };
                    s.registration = Registration::Done(outcome);
                    shared.ready.notify_all();
                    continue;
                }
                if let Some(job) = s.queue.pop_front() {
                    s.running = Some(job.key);
                    let slot = s.free.pop();
                    break (job, s.spare.pop(), s.staging, slot);
                }
                s = shared.work.wait(s).unwrap_or_else(|p| p.into_inner());
            }
        };
        let started = Instant::now();
        let mut phases = [0u128; 3];
        let mapped = staging
            .zip(layout)
            .zip(slot)
            .map(|((staging, layout), slot)| (staging, layout, slot));
        let result = run_job(
            model,
            &job,
            spare,
            staging,
            mapped,
            registered.as_mut(),
            &mut phases,
        );
        if profile_log {
            log_execute(&job, started, model.last_profile(), result.is_ok(), phases);
        }
        let mut s = shared.lock();
        s.running = None;
        s.executes += 1;
        for (sum, us) in s.phase_us.iter_mut().zip(phases) {
            *sum += us as u64;
        }
        s.mapped[0] += u64::from(matches!(job.sources, Sources::Mapped { .. }));
        s.mapped[1] += u64::from(matches!(result, Ok(Fields::Mapped(_))));
        s.mapped[2] += u64::from(
            result.is_ok()
                && registered.is_some()
                && matches!(job.sources, Sources::Mapped { .. })
                && slot.is_some(),
        );
        if let (Some(slot), Err(_)) = (slot, &result) {
            s.free.push(slot);
        }
        let failed = result.as_ref().err().cloned();
        s.done.push((job.key, result));
        if let Some(reason) = failed {
            s.failure = Some(reason);
            s.queue.clear();
        }
        let stop = s.failure.is_some();
        shared.ready.notify_all();
        if stop {
            return;
        }
    }
}

/// `phases` receives pack, infer and unpack (or validation) microseconds
/// (diagnostic log only). `spare` is a recycled result buffer, if one was
/// free; `mapped` the staging output slot the job writes, if one was free.
/// With `registered` handles a job on mapped `frames` with an output slot
/// executes on handles only; every other job binds pointers only.
fn run_job(
    model: &mut Model,
    job: &Job,
    spare: Option<Vec<u8>>,
    staging: Option<Staging>,
    mapped: Option<(Staging, StagingLayout, usize)>,
    registered: Option<&mut Registered>,
    phases: &mut [u128; 3],
) -> Result<Fields, String> {
    let mut mark = Instant::now();
    let mut lap = |slot: usize| {
        phases[slot] = mark.elapsed().as_micros();
        mark = Instant::now();
    };
    if let (Some(reg), Sources::Mapped { offset, .. }, Some((staging, layout, slot))) =
        (registered, &job.sources, mapped)
    {
        lap(0);
        model.infer_registered(job.key.t(), reg, *offset, slot)?;
        lap(1);
        // SAFETY: attached staging; the slot came off the free list, so only this job touches it.
        let (flow, mask) = unsafe { staging.slot(slot, &layout) }?;
        // The read-only reductions and messages of the unpack, nothing written.
        let (w, h) = model.network_size();
        convert_f16_nchw(w * h, flow, mask, None)?;
        lap(2);
        return Ok(Fields::Mapped(slot));
    }
    let frames = match &job.sources {
        Sources::Bytes { a, b, content } => {
            model.pack_frames(job.key.frames, a, b, *content)?;
            None
        }
        Sources::Mapped { offset, .. } => {
            let (staging, layout) = staging
                .zip(model.staging_layout())
                .ok_or("mapped job without FP16 NCHW staging")?;
            // SAFETY: attached staging; the job's tokens keep the range unwritten.
            Some(unsafe { staging.frames(*offset, 2 * layout.source_bytes) }?)
        }
    };
    lap(0);
    if let Some((staging, layout, slot)) = mapped {
        // SAFETY: attached staging; the slot came off the free list, so only this job touches it.
        let (flow, mask) = unsafe { staging.slot(slot, &layout) }?;
        model.infer_with(job.key.t(), frames, Some([&mut *flow, &mut *mask]))?;
        lap(1);
        // The read-only reductions and messages of the unpack, nothing written.
        let (w, h) = model.network_size();
        convert_f16_nchw(w * h, flow, mask, None)?;
        lap(2);
        return Ok(Fields::Mapped(slot));
    }
    model.infer_with(job.key.t(), frames, None)?;
    lap(1);
    let (w, h) = model.network_size();
    let n = w * h * 4;
    // A successful unpack writes every byte, so a recycled buffer needs no clearing.
    let mut fields = spare
        .filter(|f| f.len() == 3 * n)
        .unwrap_or_else(|| vec![0u8; 3 * n]);
    let (flow_a, rest) = fields.split_at_mut(n);
    let (flow_b, mask) = rest.split_at_mut(n);
    model.unpack(flow_a, flow_b, mask)?;
    lap(2);
    Ok(Fields::Bytes(fields))
}

/// Opt-in per-execute line: queue wait and job time (pack + execute +
/// unpack) measured here, QNN wall time around `graphExecute` and the HTP
/// profile events of that execute (absent when not reported).
fn log_execute(
    job: &Job,
    started: Instant,
    profile: Option<&ExecutionProfile>,
    ok: bool,
    phases: [u128; 3],
) {
    let us = |d: Duration| d.as_micros();
    let opt = |v: Option<u64>| v.map_or("absent".to_string(), |v| v.to_string());
    let mut line = format!(
        "npu execute frames={:?} t={} ok={ok} queue_wait_us={} job_us={}",
        job.key.frames,
        job.key.t(),
        us(started - job.submitted),
        us(started.elapsed())
    );
    line.push_str(&format!(
        " pack_us={} infer_us={} unpack_us={}",
        phases[0], phases[1], phases[2]
    ));
    match profile.filter(|_| ok) {
        None => line.push_str(" qnn=none"),
        Some(p) => line.push_str(&format!(
            " execute_count={} qnn_wall_us={} events_read={} execute_us={} accel_us={} host_rpc_us={} htp_rpc_us={}",
            p.execute_count,
            p.wall_ns / 1000,
            p.events_read,
            opt(p.execute_us),
            opt(p.accel_us),
            opt(p.host_rpc_us),
            opt(p.htp_rpc_us)
        )),
    }
    log(&line);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_job_keeps_its_slot_until_completion() {
        let worker = Worker {
            shared: Arc::new(WorkerShared {
                state: Mutex::new(WorkerState::default()),
                work: Condvar::new(),
                ready: Condvar::new(),
            }),
            thread: None,
            net: (0, 0),
            quality: SearchQuality::Standard,
            description: String::new(),
            layout: None,
        };
        let key = JobKey::new((2, 3), 0.5);
        let next = JobKey::new((3, 4), 0.5);
        let now = Instant::now();
        worker.shared.lock().running = Some(key);
        assert!(worker.take_until(key, now).unwrap().is_none());
        assert!(worker.running_before(3));
        worker.retain(|k| k.frames.0 > 2);
        assert!(worker.shared.lock().free.is_empty());
        {
            let mut s = worker.shared.lock();
            s.running = None;
            s.done.push((key, Ok(Fields::Mapped(1))));
            s.done.push((next, Ok(Fields::Mapped(2))));
        }
        worker.retain(|k| k.frames.0 > 2);
        assert_eq!(worker.shared.lock().free, [1]);
        assert!(matches!(
            worker.take_until(next, now),
            Ok(Some(Fields::Mapped(2)))
        ));
        assert!(worker.take_until(key, now).is_err());
        worker.shared.lock().failure = Some("model failed".into());
        assert!(matches!(worker.take_until(next, now), Err(e) if e == "model failed"));
    }

    #[test]
    fn f16_round_trip_and_rounding() {
        assert_eq!(f16_from_f32(0.0).unwrap(), 0);
        assert_eq!(f16_from_f32(-0.0).unwrap(), 0x8000);
        assert_eq!(f16_from_f32(1.0).unwrap(), 0x3c00);
        assert_eq!(f16_from_f32(65504.0).unwrap(), 0x7bff);
        assert!(f16_from_f32(65520.0).is_err()); // rounds to infinity
        assert!(f16_from_f32(f32::NAN).is_err());
        assert!(f16_from_f32(f32::INFINITY).is_err());
        assert_eq!(f16_from_f32(2.0f32.powi(-24)).unwrap(), 1);
        assert_eq!(f16_from_f32(2.0f32.powi(-25)).unwrap(), 0); // tie to even
        assert_eq!(f16_from_f32(3.0 * 2.0f32.powi(-25)).unwrap(), 2);
        assert_eq!(f16_from_f32(2.0f32.powi(-14)).unwrap(), 0x0400);
        // 1 + 2^-11 is a tie between 0x3c00 and 0x3c01: even wins.
        assert_eq!(f16_from_f32(1.0 + 2.0f32.powi(-11)).unwrap(), 0x3c00);
        for bits in 0u16..0x7c00 {
            assert_eq!(f16_from_f32(f32_from_f16(bits)).unwrap(), bits);
            assert_eq!(f16_from_f32(-f32_from_f16(bits)).unwrap(), bits | 0x8000);
        }
    }

    #[test]
    fn content_fits_without_enlarging() {
        assert_eq!(fit_content((1920, 1080), (512, 320)), (512, 288));
        assert_eq!(fit_content((1080, 1920), (512, 320)), (180, 320));
        assert_eq!(fit_content((64, 48), (512, 320)), (64, 48));
        assert_eq!(fit_content((3840, 1600), (768, 448)), (768, 320));
    }

    fn s<'a>(name: &'a str, dims: &'a [u32], dtype: DataType) -> Shape<'a> {
        (name, dims, dtype)
    }

    #[test]
    fn f16_nchw_pack_matches_generic_indexing() {
        use DataType::Float16 as H;
        let sig = Signature::from_shapes(
            &[s("frames", &[1, 6, 32, 64], H), s("timestep", &[1], H)],
            &[s("flow", &[1, 4, 32, 64], H), s("mask", &[1, 1, 32, 64], H)],
        )
        .unwrap();
        let mut table = [0u16; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f16_from_f32(i as f32 / 255.0).unwrap();
        }
        // Content smaller than the network: the padding must stay untouched.
        let (cw, ch) = (40, 20);
        let a: Vec<u8> = (0..cw * ch * 4).map(|i| (i * 7 + 3) as u8).collect();
        let b: Vec<u8> = (0..cw * ch * 4).map(|i| (i * 13 + 1) as u8).collect();
        let len = 6 * sig.width * sig.height * 2;
        // The generic loop of `Model::pack_frames`.
        let mut expected = vec![0xa5u8; len];
        for y in 0..ch {
            for x in 0..cw {
                let p = (y * cw + x) * 4;
                for c in 0..3 {
                    for (pair, source) in [(0, &a), (3, &b)] {
                        let index = sig.offset(&sig.frames, pair + c, y, x);
                        expected[2 * index..2 * index + 2]
                            .copy_from_slice(&table[source[p + c] as usize].to_le_bytes());
                    }
                }
            }
        }
        let mut out = vec![0xa5u8; len];
        pack_f16_nchw((sig.width, sig.height), &table, &a, &b, (cw, ch), &mut out);
        assert!(
            out == expected,
            "fast FP16 NCHW pack differs from the generic indexing"
        );
    }

    #[test]
    fn f16_nchw_unpack_matches_per_texel_loop() {
        let n = 4096;
        let mut seed = 0x2545_f491u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let bytes = |h: &[u16]| h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        type Pack = fn(usize, &[u8], &[u8], Option<[&mut [u8]; 3]>) -> Result<OutputStats, String>;
        let run = |flow: &[u8], mask: &[u8], f: Pack| {
            let mut t = vec![vec![0xa5u8; 4 * n]; 3];
            let [fa, fb, mk] = &mut t[..] else {
                unreachable!()
            };
            f(n, flow, mask, Some([&mut fa[..], &mut fb[..], &mut mk[..]]))
                .map(|s| (s.max_abs_flow, s.mask_min, s.mask_max, t.concat()))
        };
        // Finite flows of either sign, masks over [-MASK_SLACK, 1 + MASK_SLACK]
        // with the edge values, then single bad halves of each kind.
        let flow: Vec<u16> = (0..4 * n)
            .map(|_| ((next() as u16) % 0x7c00) | (next() as u16 & 0x8000))
            .collect();
        let edges = [0x0000, 0x8000, 0x9400, 0x3c00, 0x3c01, 0x0001, 0x8001];
        let mask: Vec<u16> = (0..n)
            .map(|i| {
                if i < edges.len() {
                    edges[i]
                } else {
                    (next() as u16) % 0x3c01
                }
            })
            .collect();
        let (fb, mb) = (bytes(&flow), bytes(&mask));
        let fast = run(&fb, &mb, convert_f16_nchw).unwrap();
        assert!(
            fast == run(&fb, &mb, convert_f16_nchw_texels).unwrap(),
            "fast FP16 NCHW unpack differs"
        );
        assert_eq!(
            (fast.1.to_bits(), fast.2),
            ((-1.0f32 / 1024.0).to_bits(), 1.0 + 1.0 / 1024.0)
        );
        for (in_flow, at, bits) in [
            (true, 777, 0x7c00),
            (true, 3 * n + 5, 0xfe01),
            (false, 9, 0x7e00),
            (false, 10, 0x9401),
            (false, 11, 0x3c02),
        ] {
            let (mut f, mut m) = (flow.clone(), mask.clone());
            if in_flow {
                f[at] = bits
            } else {
                m[at] = bits
            }
            let (fb, mb) = (bytes(&f), bytes(&m));
            let fast = run(&fb, &mb, convert_f16_nchw).unwrap_err();
            assert_eq!(fast, run(&fb, &mb, convert_f16_nchw_texels).unwrap_err());
        }
    }

    #[test]
    fn signature_layouts() {
        use DataType::{Float16 as H, Float32 as F};
        let nchw = Signature::from_shapes(
            &[
                s("frames", &[1, 6, 320, 512], H),
                s("timestep", &[1, 1, 1, 1], F),
            ],
            &[
                s("mask", &[1, 1, 320, 512], H),
                s("flow", &[1, 4, 320, 512], F),
            ],
        )
        .unwrap();
        assert_eq!(
            (nchw.width, nchw.height, nchw.frames.layout),
            (512, 320, Layout::Nchw)
        );
        assert_eq!((nchw.flow.index, nchw.mask.index), (1, 0));
        let nhwc = Signature::from_shapes(
            &[s("t", &[1], H), s("x", &[1, 448, 768, 6], H)],
            &[s("a", &[1, 448, 768, 4], H), s("b", &[1, 448, 768, 1], H)],
        )
        .unwrap();
        assert_eq!(
            (nhwc.frames.index, nhwc.timestep.index, nhwc.frames.layout),
            (1, 0, Layout::Nhwc)
        );
        // Fits NCHW and NHWC.
        assert!(Signature::from_shapes(
            &[s("frames", &[1, 6, 320, 6], H), s("timestep", &[1], H)],
            &[s("flow", &[1, 4, 320, 6], H), s("mask", &[1, 1, 320, 6], H)],
        )
        .is_err());
        // Two flows, no mask.
        assert!(Signature::from_shapes(
            &[s("frames", &[1, 6, 320, 512], H), s("timestep", &[1], H)],
            &[
                s("flow", &[1, 4, 320, 512], H),
                s("flow2", &[1, 4, 320, 512], H)
            ],
        )
        .is_err());
        // Not a multiple of 32.
        assert!(Signature::from_shapes(
            &[s("frames", &[1, 6, 300, 512], H), s("timestep", &[1], H)],
            &[
                s("flow", &[1, 4, 300, 512], H),
                s("mask", &[1, 1, 300, 512], H)
            ],
        )
        .is_err());
        // Names contradicting shapes.
        assert!(Signature::from_shapes(
            &[s("frames", &[1, 6, 320, 512], H), s("timestep", &[1], H)],
            &[
                s("mask", &[1, 4, 320, 512], H),
                s("flow", &[1, 1, 320, 512], H)
            ],
        )
        .is_err());
    }
}
