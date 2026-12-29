//! Real EGL contracts and quality/throughput measurements for the owned motion engine.
#[path = "support/egl.rs"]
mod egl;
#[path = "support/present_case.rs"]
mod present_case;
use smoothframes::Interpolator;
use std::{
    ffi::{c_char, c_void, CString},
    fs,
    path::{Path, PathBuf},
    ptr,
    time::Instant,
};

#[link(name = "GLESv3")]
extern "C" {
    fn glGetError() -> u32;
    fn glGetIntegerv(p: u32, v: *mut i32);
    fn glGetBooleanv(p: u32, v: *mut u8);
    fn glIsEnabled(p: u32) -> u8;
    fn glIsTexture(t: u32) -> u8;
    fn glEnable(p: u32);
    fn glDisable(p: u32);
    fn glViewport(x: i32, y: i32, w: i32, h: i32);
    fn glColorMask(r: u8, g: u8, b: u8, a: u8);
    fn glActiveTexture(t: u32);
    fn glGenTextures(n: i32, t: *mut u32);
    fn glBindTexture(target: u32, t: u32);
    fn glTexParameteri(target: u32, p: u32, v: i32);
    fn glGetTexParameteriv(target: u32, p: u32, v: *mut i32);
    fn glTexImage2D(
        target: u32,
        level: i32,
        internal: i32,
        w: i32,
        h: i32,
        border: i32,
        format: u32,
        kind: u32,
        data: *const c_void,
    );
    fn glTexSubImage2D(
        target: u32,
        level: i32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        format: u32,
        kind: u32,
        data: *const c_void,
    );
    fn glGenFramebuffers(n: i32, f: *mut u32);
    fn glBindFramebuffer(target: u32, f: u32);
    fn glFramebufferTexture2D(
        target: u32,
        attachment: u32,
        texture_target: u32,
        t: u32,
        level: i32,
    );
    fn glCheckFramebufferStatus(target: u32) -> u32;
    fn glReadPixels(x: i32, y: i32, w: i32, h: i32, format: u32, kind: u32, data: *mut c_void);
    fn glPixelStorei(p: u32, v: i32);
    fn glGenBuffers(n: i32, b: *mut u32);
    fn glBindBuffer(target: u32, b: u32);
    fn glBufferData(target: u32, size: isize, data: *const c_void, usage: u32);
    fn glGenVertexArrays(n: i32, v: *mut u32);
    fn glBindVertexArray(v: u32);
    fn glGenSamplers(n: i32, s: *mut u32);
    fn glBindSampler(unit: u32, s: u32);
    fn glSamplerParameteri(s: u32, p: u32, v: i32);
    fn glFinish();
}
const TEX: u32 = 0x0DE1;
const RGBA: u32 = 0x1908;
const BYTE: u32 = 0x1401;
const FB: u32 = 0x8D40;
const READ_FB: u32 = 0x8CA8;
const DRAW_FB: u32 = 0x8CA9;
const TEX0: u32 = 0x84C0;
const PARAMS: [u32; 4] = [0x2801, 0x2800, 0x2802, 0x2803];
const CAPS: [u32; 7] = [0x0BE2, 0x0B71, 0x0B90, 0x0C11, 0x0B44, 0x0BD0, 0x8C89];
const STORE: [u32; 8] = [
    0x0D05, 0x0CF5, 0x0D02, 0x0D03, 0x0D04, 0x0CF2, 0x0CF3, 0x0CF4,
];
// Decoder input (decode case): MediaCodec output in an AImageReader, as Media3's SurfaceTexture receives it.
#[repr(C)]
#[derive(Default)]
struct CodecInfo {
    offset: i32,
    size: i32,
    pts_us: i64,
    flags: u32,
}
#[repr(C)]
#[derive(Default)]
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
#[link(name = "mediandk")]
extern "C" {
    fn AMediaExtractor_new() -> *mut c_void;
    fn AMediaExtractor_delete(e: *mut c_void) -> i32;
    fn AMediaExtractor_setDataSourceFd(e: *mut c_void, fd: i32, offset: i64, length: i64) -> i32;
    fn AMediaExtractor_getTrackCount(e: *mut c_void) -> usize;
    fn AMediaExtractor_getTrackFormat(e: *mut c_void, idx: usize) -> *mut c_void;
    fn AMediaExtractor_selectTrack(e: *mut c_void, idx: usize) -> i32;
    fn AMediaExtractor_readSampleData(e: *mut c_void, buf: *mut u8, cap: usize) -> isize;
    fn AMediaExtractor_getSampleTime(e: *mut c_void) -> i64;
    fn AMediaExtractor_advance(e: *mut c_void) -> bool;
    fn AMediaFormat_getString(f: *mut c_void, name: *const c_char, out: *mut *const c_char)
        -> bool;
    fn AMediaFormat_getInt32(f: *mut c_void, name: *const c_char, out: *mut i32) -> bool;
    fn AMediaFormat_delete(f: *mut c_void) -> i32;
    fn AMediaCodec_createDecoderByType(mime: *const c_char) -> *mut c_void;
    fn AMediaCodec_configure(
        c: *mut c_void,
        f: *const c_void,
        w: *mut c_void,
        crypto: *mut c_void,
        flags: u32,
    ) -> i32;
    fn AMediaCodec_start(c: *mut c_void) -> i32;
    fn AMediaCodec_stop(c: *mut c_void) -> i32;
    fn AMediaCodec_delete(c: *mut c_void) -> i32;
    fn AMediaCodec_dequeueInputBuffer(c: *mut c_void, timeout_us: i64) -> isize;
    fn AMediaCodec_getInputBuffer(c: *mut c_void, idx: usize, size: *mut usize) -> *mut u8;
    fn AMediaCodec_queueInputBuffer(
        c: *mut c_void,
        idx: usize,
        off: i64,
        size: usize,
        time: u64,
        flags: u32,
    ) -> i32;
    fn AMediaCodec_dequeueOutputBuffer(
        c: *mut c_void,
        info: *mut CodecInfo,
        timeout_us: i64,
    ) -> isize;
    fn AMediaCodec_releaseOutputBuffer(c: *mut c_void, idx: usize, render: bool) -> i32;
    fn AImageReader_newWithUsage(
        w: i32,
        h: i32,
        format: i32,
        usage: u64,
        max: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn AImageReader_getWindow(r: *mut c_void, out: *mut *mut c_void) -> i32;
    fn AImageReader_acquireNextImage(r: *mut c_void, out: *mut *mut c_void) -> i32;
    fn AImageReader_delete(r: *mut c_void);
    fn AImage_getHardwareBuffer(i: *mut c_void, out: *mut *mut c_void) -> i32;
    fn AImage_getCropRect(i: *mut c_void, out: *mut [i32; 4]) -> i32;
    fn AImage_delete(i: *mut c_void);
}
#[link(name = "binder_ndk")]
extern "C" {
    fn ABinderProcess_startThreadPool();
}
#[link(name = "nativewindow")]
extern "C" {
    fn AHardwareBuffer_describe(b: *const c_void, d: *mut AhbDesc);
}
#[link(name = "EGL")]
extern "C" {
    fn eglGetCurrentDisplay() -> *mut c_void;
    fn eglGetProcAddress(name: *const c_char) -> *mut c_void;
}
#[link(name = "GLESv3")]
extern "C" {
    fn glCreateShader(kind: u32) -> u32;
    fn glShaderSource(s: u32, n: i32, src: *const *const c_char, len: *const i32);
    fn glCompileShader(s: u32);
    fn glGetShaderiv(s: u32, p: u32, v: *mut i32);
    fn glCreateProgram() -> u32;
    fn glAttachShader(p: u32, s: u32);
    fn glLinkProgram(p: u32);
    fn glGetProgramiv(p: u32, q: u32, v: *mut i32);
    fn glUseProgram(p: u32);
    fn glGetUniformLocation(p: u32, name: *const c_char) -> i32;
    fn glUniform1i(l: i32, v: i32);
    fn glUniform2f(l: i32, a: f32, b: f32);
    fn glUniform2i(l: i32, a: i32, b: i32);
    fn glDeleteTextures(n: i32, t: *const u32);
    fn glDrawArrays(mode: u32, first: i32, count: i32);
}
fn clean(stage: &str) {
    unsafe {
        let e = glGetError();
        assert_eq!(e, 0, "{stage}: GL error 0x{e:04x}");
    }
}
// As the app: generated outputs go straight into the output texture; OWNPROBE_ADOPT=0 keeps the copy.
fn adopt(e: &mut Interpolator) {
    if std::env::var("OWNPROBE_ADOPT").map_or(true, |v| v != "0") {
        let on = e.adopt_output_textures();
        println!("outputs_adopted={on}");
    }
}
unsafe fn integer(p: u32) -> i32 {
    let mut v = 0;
    glGetIntegerv(p, &mut v);
    v
}

#[derive(Debug, PartialEq)]
struct State {
    ints: Vec<i32>,
    viewport: [i32; 4],
    mask: [u8; 4],
    caps: Vec<u8>,
    textures: Vec<i32>,
    samplers: Vec<i32>,
    source_params: Vec<i32>,
}
unsafe fn state(source: u32) -> State {
    let active = integer(0x84E0);
    let mut s = State {
        ints: [
            0x8CA6, 0x8CAA, 0x8B8D, 0x84E0, 0x8894, 0x85B5, 0x88ED, 0x88EF,
        ]
        .into_iter()
        .chain(STORE)
        .map(|p| integer(p))
        .collect(),
        viewport: [0; 4],
        mask: [0; 4],
        caps: CAPS.iter().map(|&p| glIsEnabled(p)).collect(),
        textures: Vec::new(),
        samplers: Vec::new(),
        source_params: Vec::new(),
    };
    glGetIntegerv(0x0BA2, s.viewport.as_mut_ptr());
    glGetBooleanv(0x0C23, s.mask.as_mut_ptr());
    for unit in 0..4 {
        glActiveTexture(TEX0 + unit);
        s.textures.push(integer(0x8069));
        s.samplers.push(integer(0x8919));
    }
    glActiveTexture(TEX0);
    glBindTexture(TEX, source);
    for p in PARAMS {
        let mut v = 0;
        glGetTexParameteriv(TEX, p, &mut v);
        s.source_params.push(v);
    }
    glBindTexture(TEX, s.textures[0] as u32);
    glActiveTexture(active as u32);
    clean("capture state");
    s
}
unsafe fn normal_pixels() {
    glBindBuffer(0x88EB, 0);
    glBindBuffer(0x88EC, 0);
    for p in STORE {
        glPixelStorei(p, if p == 0x0D05 || p == 0x0CF5 { 1 } else { 0 });
    }
}
unsafe fn texture(w: usize, h: usize, bytes: Option<&[u8]>) -> u32 {
    normal_pixels();
    glActiveTexture(TEX0);
    let mut t = 0;
    glGenTextures(1, &mut t);
    glBindTexture(TEX, t);
    for p in PARAMS {
        glTexParameteri(
            TEX,
            p,
            if p == 0x2801 || p == 0x2800 {
                0x2601
            } else {
                0x2901
            },
        );
    }
    glTexImage2D(
        TEX,
        0,
        RGBA as i32,
        w as i32,
        h as i32,
        0,
        RGBA,
        BYTE,
        bytes.map_or(ptr::null(), |b| b.as_ptr().cast()),
    );
    clean("create texture");
    t
}
// Deliberately non-default bindings, transfer offsets, sampler filters and draw state.
unsafe fn hostile(source: u32, others: [u32; 3]) {
    let mut f = [0; 2];
    glGenFramebuffers(2, f.as_mut_ptr());
    glBindFramebuffer(READ_FB, f[0]);
    glBindFramebuffer(DRAW_FB, f[1]);
    let mut buffers = [0; 3];
    glGenBuffers(3, buffers.as_mut_ptr());
    for (target, buffer) in [0x8892, 0x88EB, 0x88EC].into_iter().zip(buffers) {
        glBindBuffer(target, buffer);
        glBufferData(target, 64, ptr::null(), 0x88E4);
    }
    let mut vao = 0;
    glGenVertexArrays(1, &mut vao);
    glBindVertexArray(vao);
    let mut samplers = [0; 4];
    glGenSamplers(4, samplers.as_mut_ptr());
    for (unit, t) in [source, others[0], others[1], others[2]]
        .into_iter()
        .enumerate()
    {
        glActiveTexture(TEX0 + unit as u32);
        glBindTexture(TEX, t);
        glSamplerParameteri(samplers[unit], 0x2801, 0x2601);
        glSamplerParameteri(samplers[unit], 0x2800, 0x2601);
        glBindSampler(unit as u32, samplers[unit]);
    }
    glActiveTexture(TEX0 + 5);
    for p in STORE {
        glPixelStorei(p, if p == 0x0D05 || p == 0x0CF5 { 8 } else { 3 });
    }
    for p in CAPS {
        glEnable(p);
    }
    glViewport(3, 7, 11, 13);
    glColorMask(0, 1, 0, 1);
    clean("install hostile state");
}
unsafe fn read_texture(t: u32, w: usize, h: usize) -> Vec<u8> {
    normal_pixels();
    let mut f = 0;
    glGenFramebuffers(1, &mut f);
    glBindFramebuffer(FB, f);
    glFramebufferTexture2D(FB, 0x8CE0, TEX, t, 0);
    assert_eq!(glCheckFramebufferStatus(FB), 0x8CD5);
    let mut out = vec![0; w * h * 4];
    glReadPixels(
        0,
        0,
        w as i32,
        h as i32,
        RGBA,
        BYTE,
        out.as_mut_ptr().cast(),
    );
    glFinish();
    clean("read output texture");
    out
}

fn artifact_dir() -> PathBuf {
    std::env::var_os("OWNPROBE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("ownprobe-{}", std::process::id())))
}
fn save_case(label: &str, images: &[(&str, &[u8])], w: usize, h: usize) {
    let dir = artifact_dir().join(label);
    fs::create_dir_all(&dir).unwrap();
    for (name, data) in images {
        fs::write(dir.join(format!("{name}.rgba")), data).unwrap();
    }
    fs::write(
        dir.join("dimensions.txt"),
        format!("width={w}\nheight={h}\nformat=RGBA8 raw GL row order\n"),
    )
    .unwrap();
    eprintln!("raw_artifacts={}", dir.display());
}
fn exact(label: &str, a: &[u8], b: &[u8], w: usize, h: usize) {
    if a != b {
        save_case(label, &[("expected", a), ("actual", b)], w, h);
        let i = a
            .iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .unwrap_or(a.len().min(b.len()));
        panic!(
            "{label}: first_difference={i} expected={:?} actual={:?}",
            a.get(i),
            b.get(i)
        );
    }
}
unsafe fn upload(t: u32, pixels: &[u8], w: usize, h: usize) {
    normal_pixels();
    glActiveTexture(TEX0);
    glBindTexture(TEX, t);
    glTexSubImage2D(
        TEX,
        0,
        0,
        0,
        w as i32,
        h as i32,
        RGBA,
        BYTE,
        pixels.as_ptr().cast(),
    );
    clean("input upload");
}
fn checked_queue(e: &mut Interpolator, input: u32, output: u32, pts: i64) {
    unsafe {
        hostile(input, [output, input, output]);
        let before = state(input);
        e.queue_texture(input, pts).unwrap();
        clean("queue_texture");
        assert_eq!(before, state(input), "queue_texture GL state pts={pts}");
    }
}
fn checked_render(e: &mut Interpolator, input: u32, output: u32, index: i32) -> bool {
    unsafe {
        hostile(input, [output, input, output]);
        let before = state(input);
        let ready = e.render_texture(index, output).unwrap();
        clean("render_texture");
        assert_eq!(
            before,
            state(input),
            "render_texture GL state index={index}"
        );
        ready
    }
}
// Returns outputs at 0, 1/4, 1/2, 3/4, 1 of the source interval.
fn pair(dir: &str, a: &[u8], b: &[u8], w: usize, h: usize) -> Vec<Vec<u8>> {
    let input = unsafe { texture(w, h, Some(a)) };
    let output = unsafe { texture(w, h, None) };
    unsafe {
        hostile(input, [output, input, output]);
    }
    let before = unsafe { state(input) };
    let mut e = Interpolator::new(dir, w, h, 25.0, 100.0).unwrap();
    println!("engine_backend={}", e.backend_description());
    clean("constructor");
    assert_eq!(before, unsafe { state(input) }, "constructor GL state");
    assert!(e.enable_texture_path());
    adopt(&mut e);
    checked_queue(&mut e, input, output, 1_000_000);
    // The engine may emit source0 immediately or wait for the adjacent pair.
    unsafe {
        upload(input, b, w, h);
    } // Deliberately overwrite the borrowed input before rendering.
    checked_queue(&mut e, input, output, 1_040_000);
    assert!(
        e.queue_texture(input, 1_040_000).is_err(),
        "duplicate PTS accepted"
    );
    assert!(
        e.queue_texture(input, 999_999).is_err(),
        "backward PTS accepted"
    );
    assert!(
        e.render_texture(1, output).is_err(),
        "out-of-order output accepted"
    );
    e.end();
    let mut outputs = Vec::new();
    for index in 0..5 {
        assert!(
            checked_render(&mut e, input, output, index),
            "missing pair output {index}"
        );
        outputs.push(unsafe { read_texture(output, w, h) });
    }
    assert!(
        !checked_render(&mut e, input, output, 5),
        "EOS extrapolated beyond last source PTS"
    );
    exact("source0_owned_copy", a, &outputs[0], w, h);
    exact("last_source", b, &outputs[4], w, h);
    // Drop on the owning current context, then recreate in the next pair case.
    drop(e);
    clean("engine drop");
    outputs
}
fn blend(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| (a as u16 + b as u16).div_ceil(2) as u8)
        .collect()
}
fn rejected<T>(label: &str, input: u32, output: u32, action: impl FnOnce() -> Result<T, String>) {
    unsafe {
        hostile(input, [output, input, output]);
    }
    let before = unsafe { state(input) };
    match action() {
        Err(error) => println!("lifecycle rejected={label} error={error}"),
        Ok(value) => {
            drop(value);
            panic!("{label}: invalid operation accepted");
        }
    }
    clean(label);
    assert_eq!(
        before,
        unsafe { state(input) },
        "{label}: error path GL state"
    );
}
fn lifecycle_pattern(w: usize, h: usize, seed: usize) -> Vec<u8> {
    (0..w * h)
        .flat_map(|p| {
            let x = p % w;
            let y = p / w;
            [
                ((x * 17 + y * 31 + seed * 13) % 256) as u8,
                ((x * 7 + y * 43 + seed * 29) % 256) as u8,
                ((x * 53 + y * 3 + seed * 11) % 256) as u8,
                255,
            ]
        })
        .collect()
}
fn lifecycle_new(dir: &str, w: usize, h: usize, input: u32, output: u32) -> Interpolator {
    unsafe {
        hostile(input, [output, input, output]);
    }
    let before = unsafe { state(input) };
    let mut e = Interpolator::new(dir, w, h, 25.0, 50.0).unwrap();
    clean("lifecycle constructor");
    assert_eq!(
        before,
        unsafe { state(input) },
        "lifecycle constructor state"
    );
    assert!(e.enable_texture_path());
    adopt(&mut e);
    e
}
fn lifecycle_drop(e: Interpolator, input: u32, output: u32, label: &str) {
    unsafe {
        hostile(input, [output, input, output]);
    }
    let before = unsafe { state(input) };
    drop(e);
    clean(label);
    unsafe {
        assert_ne!(glIsTexture(input), 0, "{label}: borrowed input destroyed");
        assert_ne!(glIsTexture(output), 0, "{label}: borrowed output destroyed");
    }
    assert_eq!(before, unsafe { state(input) }, "{label}: drop GL state");
}
fn lifecycle(dir: &str) {
    let (w, h) = (9, 7);
    let initial = lifecycle_pattern(w, h, 0);
    let input = unsafe { texture(w, h, Some(&initial)) };
    let output = unsafe { texture(w, h, Some(&initial)) };
    for (iw, ih) in [
        (0, 8),
        (8, 0),
        (0, 0),
        (16385, 8),
        (8, 16385),
        (usize::MAX, 1),
        (1, usize::MAX),
    ] {
        rejected(
            &format!("dimensions=({iw},{ih}) rates=(25,50)"),
            input,
            output,
            || Interpolator::new(dir, iw, ih, 25.0, 50.0),
        );
    }
    for (src, dst) in [
        (0.0, 60.0),
        (-1.0, 60.0),
        (f64::NAN, 60.0),
        (f64::INFINITY, 60.0),
        (24.0, 0.0),
        (24.0, -1.0),
        (24.0, f64::NAN),
        (24.0, f64::INFINITY),
        (25.0, 24.0),
    ] {
        rejected(
            &format!("dimensions=(9,7) rates=({src},{dst})"),
            input,
            output,
            || Interpolator::new(dir, w, h, src, dst),
        );
    }
    for (ow, oh) in [(1, 1), (3, 5), (17, 13), (31, 25)] {
        let pixels = lifecycle_pattern(ow, oh, 2);
        let frames = pair(dir, &pixels, &pixels, ow, oh);
        for (i, frame) in frames.iter().enumerate() {
            exact(&format!("odd_{ow}x{oh}_output{i}"), &pixels, frame, ow, oh);
        }
        println!(
            "lifecycle odd_dimensions=({ow},{oh}) outputs={} exact=true",
            frames.len()
        );
    }
    let mut e = lifecycle_new(dir, w, h, input, output);
    assert!(
        !checked_render(&mut e, input, output, 0),
        "empty stream produced output"
    );
    for i in 0..16 {
        unsafe {
            upload(input, &lifecycle_pattern(w, h, i), w, h);
        }
        checked_queue(&mut e, input, output, i as i64 * 40_000);
    }
    let candidate = lifecycle_pattern(w, h, 16);
    unsafe {
        upload(input, &candidate, w, h);
    }
    rejected("ring17 pts=640000", input, output, || {
        e.queue_texture(input, 640_000)
    });
    for index in 0..2 {
        assert!(checked_render(&mut e, input, output, index));
        if index == 0 {
            exact(
                "ring_source0_retained",
                &initial,
                &unsafe { read_texture(output, w, h) },
                w,
                h,
            );
        }
    }
    // Retry the SAME rejected timestamp: failure must not advance source state.
    checked_queue(&mut e, input, output, 640_000);
    e.end();
    e.end();
    rejected("queue_after_end pts=680000", input, output, || {
        e.queue_texture(input, 680_000)
    });
    rejected("CPU queue_after_end pts=680000", input, output, || {
        e.queue(&candidate, 680_000)
    });
    for index in 2..=32 {
        assert!(
            checked_render(&mut e, input, output, index),
            "ring missing output={index}"
        );
        if index % 2 == 0 {
            exact(
                &format!("ring_source{}", index / 2),
                &lifecycle_pattern(w, h, index as usize / 2),
                &unsafe { read_texture(output, w, h) },
                w,
                h,
            );
        }
    }
    assert!(
        !checked_render(&mut e, input, output, 33),
        "ring EOS extrapolated"
    );
    lifecycle_drop(e, input, output, "ring drop");
    for cycle in 0..8 {
        let phase = cycle % 4;
        let pixels = lifecycle_pattern(w, h, 30 + cycle);
        unsafe {
            upload(input, &pixels, w, h);
            upload(output, &pixels, w, h);
        }
        let mut e = lifecycle_new(dir, w, h, input, output);
        if phase > 0 {
            rejected("short RGBA input", input, output, || {
                e.queue(&pixels[..pixels.len() - 1], 0)
            });
            rejected("zero input texture", input, output, || {
                e.queue_texture(0, 0)
            });
            // Exercise CPU upload as well as borrowed-texture capture under hostile state.
            unsafe {
                hostile(input, [output, input, output]);
            }
            let before = unsafe { state(input) };
            e.queue(&pixels, 0).unwrap();
            clean("CPU queue");
            assert_eq!(before, unsafe { state(input) }, "CPU queue state");
        }
        if phase >= 2 {
            checked_queue(&mut e, input, output, 40_000);
            let mut short = vec![0; pixels.len() - 1];
            rejected("short RGBA output", input, output, || {
                e.render(0, &mut short)
            });
            rejected("zero output texture", input, output, || {
                e.render_texture(0, 0)
            });
            assert!(checked_render(&mut e, input, output, 0));
            if phase == 3 {
                assert!(checked_render(&mut e, input, output, 1));
            }
        }
        lifecycle_drop(
            e,
            input,
            output,
            &format!("early_drop cycle={cycle} phase={phase}"),
        );
        exact(
            "borrowed_input_after_drop",
            &pixels,
            &unsafe { read_texture(input, w, h) },
            w,
            h,
        );
        exact(
            "borrowed_output_after_drop",
            &pixels,
            &unsafe { read_texture(output, w, h) },
            w,
            h,
        );
        println!(
            "lifecycle recreation={cycle} early_drop_phase={phase} borrowed_pixels_exact=true"
        );
    }
    println!("lifecycle contracts_passed=true odd_shapes=4 recreation_cycles=8 ring_sources=17 ring_outputs=33");
}
fn errors(a: &[u8], b: &[u8], pixels: &[usize]) -> (f64, f64) {
    let mut absolute = 0.0;
    let mut square = 0.0;
    for &p in pixels {
        for c in 0..3 {
            let d = a[p * 4 + c] as f64 - b[p * 4 + c] as f64;
            absolute += d.abs();
            square += d * d;
        }
    }
    let n = (pixels.len() * 3) as f64;
    (
        absolute / n,
        if square == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / (square / n)).log10()
        },
    )
}
fn scene(w: usize, h: usize, dx: i32, dy: i32) -> Vec<u8> {
    let mut out = vec![0; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let (ox, oy) = (x as i32 - 48 - dx, y as i32 - 40 - dy);
            let rgb = if (0..80).contains(&ox) && (0..64).contains(&oy) {
                // Translation preserves the entire object texture. Tests exclude hidden background.
                [
                    150 + ((ox * 7 + oy * 3) % 83) as u8,
                    70 + ((ox * 3 + oy * 11) % 103) as u8,
                    30 + ((ox * 13 + oy * 5) % 113) as u8,
                ]
            } else {
                [
                    12 + ((x * 3 + y * 5) % 19) as u8,
                    18 + ((x * 7 + y * 3) % 17) as u8,
                    28 + ((x * 5 + y * 11) % 23) as u8,
                ]
            };
            out[(y * w + x) * 4..(y * w + x) * 4 + 4]
                .copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    }
    out
}
fn synthetic(dir: &str, selected: Option<&str>) {
    let (w, h) = (224, 176);
    let static_frame = scene(w, h, 0, 0);
    if selected.is_none() || matches!(selected, Some("static" | "contracts")) {
        let out = pair(dir, &static_frame, &static_frame, w, h);
        for (i, frame) in out.iter().enumerate() {
            exact(&format!("static_{i}"), &static_frame, frame, w, h);
        }
        println!("PASS static exact, source ownership, PTS/order, EOS and stressed GL state");
    }
    for (label, dx, dy) in [
        ("right", 16, 0),
        ("left", -16, 0),
        ("vertical", 0, 16),
        ("large_translation", 48, 24),
    ] {
        if selected.is_some() && selected != Some(label) {
            continue;
        }
        let a = scene(w, h, 0, 0);
        let b = scene(w, h, dx, dy);
        let truth = scene(w, h, dx / 2, dy / 2);
        let out = pair(dir, &a, &b, w, h);
        let actual = &out[2];
        let blended = blend(&a, &b);
        // Known persistent foreground interior; no claim about newly exposed background recovery.
        let (cx, cy) = (48 + dx / 2, 40 + dy / 2);
        let mut interior = Vec::new();
        let mut edge = Vec::new();
        let mut background = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let (lx, ly) = (x as i32 - cx, y as i32 - cy);
                if (8..72).contains(&lx) && (8..56).contains(&ly) {
                    interior.push(y * w + x);
                }
                if (2..78).contains(&lx)
                    && (2..62).contains(&ly)
                    && (!(6..74).contains(&lx) || !(6..58).contains(&ly))
                {
                    edge.push(y * w + x);
                }
                if x < 20 || y < 16 || x > w - 20 || y > h - 16 {
                    background.push(y * w + x);
                }
            }
        }
        let (own, _) = errors(actual, &truth, &interior);
        let (near, _) = errors(&a, &truth, &interior);
        let (mixed, _) = errors(&blended, &truth, &interior);
        let (own_edge, _) = errors(actual, &truth, &edge);
        let (near_edge, _) = errors(&a, &truth, &edge);
        let (blend_edge, _) = errors(&blended, &truth, &edge);
        let (bg, _) = errors(actual, &truth, &background);
        println!("quality_synthetic case={label} interior_mae={own:.4} nearest_mae={near:.4} blend_mae={mixed:.4} edge_mae={own_edge:.4} nearest_edge_mae={near_edge:.4} blend_edge_mae={blend_edge:.4} static_background_mae={bg:.4}");
        if std::env::var_os("OWNPROBE_OUT").is_some()
            || !(own < near * 0.8
                && own < mixed * 0.8
                && own_edge < near_edge
                && own_edge < blend_edge
                && bg <= 2.0)
        {
            save_case(
                label,
                &[
                    ("source0", &a),
                    ("source1", &b),
                    ("truth", &truth),
                    ("actual", actual),
                    ("nearest", &a),
                    ("blend", &blended),
                ],
                w,
                h,
            );
        }
        assert!(
            own < near * 0.8 && own < mixed * 0.8,
            "{label}: translated texture interior did not improve over both baselines"
        );
        assert!(
            own_edge < near_edge && own_edge < blend_edge,
            "{label}: object edge retains baseline ghosting"
        );
        assert!(bg <= 2.0, "{label}: distant static background changed");
    }
    if selected.is_some() && !matches!(selected, Some("cut" | "cut_isoluminant")) {
        return;
    }
    // A hard cut has no physical midpoint. Quarter times must select the nearer complete image.
    if selected != Some("cut_isoluminant") {
        let a: Vec<u8> = static_frame
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
        let b: Vec<u8> = a
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [255 - p[0], 255 - p[1], 255 - p[2], 255])
            .collect();
        let out = pair(dir, &a, &b, w, h);
        exact("cut_quarter_nearest", &a, &out[1], w, h);
        exact("cut_three_quarters_nearest", &b, &out[3], w, h);
        if out[2] != a && out[2] != b {
            save_case(
                "cut_midpoint",
                &[("source0", &a), ("source1", &b), ("actual", &out[2])],
                w,
                h,
            );
            panic!("scene-cut midpoint blended unrelated scenes");
        }
    }
    // Different solid colours with equal quantized BT.601 analysis luma (both76).
    let a: Vec<u8> = (0..w * h).flat_map(|_| [255, 0, 0, 255]).collect();
    let b: Vec<u8> = (0..w * h).flat_map(|_| [0, 130, 0, 255]).collect();
    let out = pair(dir, &a, &b, w, h);
    exact("cut_isoluminant_quarter_nearest", &a, &out[1], w, h);
    exact("cut_isoluminant_three_quarters_nearest", &b, &out[3], w, h);
    if out[2] != a && out[2] != b {
        save_case(
            "cut_isoluminant_midpoint",
            &[("source0", &a), ("source1", &b), ("actual", &out[2])],
            w,
            h,
        );
        panic!("isoluminant scene-cut midpoint blended unrelated colours");
    }
    println!("PASS cut nearest-frame selection; synthetic selection={selected:?}");
}
fn rounded_pts_eos(dir: &str) {
    let (w, h) = (32, 24);
    let pts = [
        0, 40_000, 80_000, 120_000, 160_000, 200_000, 242_000, 284_000,
    ];
    let input = unsafe { texture(w, h, None) };
    let output = unsafe { texture(w, h, None) };
    let mut e = Interpolator::new(dir, w, h, 25.0, 60.0).unwrap();
    assert!(e.enable_texture_path());
    adopt(&mut e);
    let mut final_source = Vec::new();
    for (i, &timestamp) in pts.iter().enumerate() {
        let frame: Vec<u8> = (0..w * h)
            .flat_map(|p| [(p % 127) as u8, (p / 7 % 131) as u8, (i * 29) as u8, 255])
            .collect();
        unsafe {
            upload(input, &frame, w, h);
        }
        checked_queue(&mut e, input, output, timestamp);
        final_source = frame;
    }
    e.end();
    for index in 0..18 {
        assert!(
            checked_render(&mut e, input, output, index),
            "rounded source PTS EOS missing output {index}; PTS={pts:?}"
        );
    }
    let actual = unsafe { read_texture(output, w, h) };
    exact(
        "rounded_pts_eos_output17_final_source",
        &final_source,
        &actual,
        w,
        h,
    );
    assert!(
        !checked_render(&mut e, input, output, 18),
        "rounded PTS EOS extrapolated beyond284000us"
    );
    drop(e);
    clean("rounded PTS EOS drop");
    println!("PASS rounded_pts_eos source_fps=25 target_fps=60 pts={pts:?} outputs=18 output17=final_source output18=not_ready");
}
fn benchmark(dir: &str, data: &[u8], pts: &[i64], w: usize, h: usize, src: f64, target: f64) {
    let len = w * h * 4;
    let expected = ((pts[pts.len() - 1] - pts[0]) as f64 * target / 1e6).floor() as i32 + 1;
    let input = unsafe { texture(w, h, None) };
    let output = unsafe { texture(w, h, None) };
    let mut e = Interpolator::new(dir, w, h, src, target).unwrap();
    assert!(e.enable_texture_path());
    adopt(&mut e);
    println!("engine_backend={}", e.backend_description());
    let mut index = 0;
    let mut queue_s = 0.0;
    let mut render_s = 0.0;
    unsafe {
        glFinish();
    }
    clean("benchmark initial finish");
    let start = Instant::now();
    for (frame, &timestamp) in data.chunks_exact(len).zip(pts) {
        let t = Instant::now();
        unsafe {
            upload(input, frame, w, h);
        }
        e.queue_texture(input, timestamp).unwrap();
        queue_s += t.elapsed().as_secs_f64();
        while index < expected {
            let t = Instant::now();
            let ready = e.render_texture(index, output).unwrap();
            render_s += t.elapsed().as_secs_f64();
            if !ready {
                break;
            }
            index += 1;
        }
    }
    e.end();
    while index < expected {
        let t = Instant::now();
        assert!(
            e.render_texture(index, output).unwrap(),
            "EOS missing output {index}"
        );
        render_s += t.elapsed().as_secs_f64();
        index += 1;
    }
    unsafe {
        glFinish();
    }
    clean("benchmark finish");
    let elapsed = start.elapsed().as_secs_f64();
    assert_eq!(index, expected);
    assert!(!e.render_texture(index, output).unwrap(), "unbounded EOS");
    let media = (pts[pts.len() - 1] - pts[0]) as f64 / 1e6 + 1.0 / src;
    println!("real_texture inputs={} outputs={index} expected={expected} width={w} height={h} source_fps={src} target_fps={target} seconds={elapsed:.6} media_seconds={media:.6} upload_queue_seconds={queue_s:.6} render_submission_seconds={render_s:.6} realtime_ratio={:.6} processing_fits_media={} gl_finish_in_timer=true",pts.len(),media/elapsed,elapsed<=media);
    if std::env::var_os("OWNPROBE_OUT").is_some() {
        let last = unsafe { read_texture(output, w, h) };
        save_case(
            "benchmark_last",
            &[
                ("output", &last),
                ("last_source", &data[data.len() - len..]),
            ],
            w,
            h,
        );
    }
    drop(e);
    clean("benchmark drop");
}
// Paced playback for energy, queued like the app (FrameInterpolationShaderProgram): one engine, the capture looped
// (each loop shifted after the last frame), source frames queued up to OWNPROBE_AHEAD (default 8, the app's
// MAX_FRAMES_AHEAD) frames at or after the next output time, each arriving no earlier than its own media time minus
// that lead; outputs rendered into a pool of OWNPROBE_POOL (default 4, OUTPUT_POOL_SIZE) textures, a slot freed when
// its output is displayed at its target time. An output finished after its display time counts as late (a drop on
// screen). Runs for OWNPROBE_SECONDS (default 60) seconds of display time.
fn paced(dir: &str, data: &[u8], pts: &[i64], w: usize, h: usize, src: f64, target: f64) {
    let env = |k: &str, d: f64| {
        std::env::var(k)
            .ok()
            .map(|s| s.parse::<f64>().unwrap())
            .unwrap_or(d)
    };
    let len = w * h * 4;
    let seconds = env("OWNPROBE_SECONDS", 60.0);
    let ahead = env("OWNPROBE_AHEAD", 8.0) as usize;
    let pool = env("OWNPROBE_POOL", 4.0) as i32;
    let span = pts[pts.len() - 1] - pts[0] + (1e6 / src).round() as i64;
    let at = |k: usize| pts[k % pts.len()] + (k / pts.len()) as i64 * span;
    let rel = |k: usize| (at(k) - pts[0]) as f64 / 1e6;
    let input = unsafe { texture(w, h, None) };
    let output = unsafe { texture(w, h, None) };
    let mut e = Interpolator::new(dir, w, h, src, target).unwrap();
    assert!(e.enable_texture_path());
    adopt(&mut e);
    // OWNPROBE_LEVEL: generated-frame level, as in the dump case (unset: the engine default).
    let level = std::env::var("OWNPROBE_LEVEL")
        .ok()
        .map(|s| s.parse::<u8>().expect("OWNPROBE_LEVEL 0..3"));
    if let Some(l) = level {
        assert!(
            e.set_generated_level(l).unwrap(),
            "engine has no generated levels"
        );
    }
    println!(
        "engine_backend={} generated_level={level:?}",
        e.backend_description()
    );
    let unix = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64()
    };
    unsafe {
        glFinish();
    }
    clean("paced initial finish");
    let (mut queued, mut index, mut late, mut extra, mut worst, mut first_needed) =
        (0usize, 0i32, 0usize, 0usize, 0f64, 0usize);
    let lead = ahead as f64 / src;
    println!("paced_start unix={:.3} ahead={ahead} pool={pool}", unix());
    let start = Instant::now();
    loop {
        let due = index as f64 / target;
        if due >= seconds {
            break;
        }
        // Output `index` may render once output `index - pool` was displayed (its slot is free again).
        let free = (index - pool) as f64 / target;
        loop {
            let now = start.elapsed().as_secs_f64();
            // Frames at or after the next output time stay below `ahead`; a frame arrives no earlier than its media time minus the lead.
            while rel(first_needed) + 1e-9 < due {
                first_needed += 1;
            }
            while queued < first_needed + ahead && rel(queued) - lead <= now {
                unsafe {
                    upload(input, &data[(queued % pts.len()) * len..][..len], w, h);
                }
                e.queue_texture(input, at(queued)).unwrap();
                queued += 1;
            }
            if now >= free {
                break;
            }
            let next_in = if queued < first_needed + ahead {
                rel(queued) - lead
            } else {
                f64::INFINITY
            };
            std::thread::sleep(std::time::Duration::from_secs_f64(
                (free.min(next_in) - now).max(0.0002),
            ));
        }
        while !e.render_texture(index, output).unwrap() {
            unsafe {
                upload(input, &data[(queued % pts.len()) * len..][..len], w, h);
            }
            e.queue_texture(input, at(queued)).unwrap();
            queued += 1;
            extra += 1;
        }
        unsafe {
            glFinish();
        }
        let lag = start.elapsed().as_secs_f64() - due;
        if lag > 0.0 {
            late += 1;
        }
        worst = worst.max(lag);
        index += 1;
    }
    clean("paced loop");
    let elapsed = start.elapsed().as_secs_f64();
    println!("paced_end unix={:.3}", unix());
    println!("paced outputs={index} inputs={queued} extra_inputs={extra} late_outputs={late} worst_lag_ms={:.1} seconds={elapsed:.3} width={w} height={h} source_fps={src} target_fps={target} ahead={ahead} pool={pool}",worst*1e3);
    e.end();
    drop(e);
    clean("paced drop");
}
// Diagnostic replay: actual captured texture inputs, all generated pixels.
// Readback and filesystem writes are intentional; this is not a benchmark.
fn dump_sequence(dir: &str, data: &[u8], pts: &[i64], w: usize, h: usize, src: f64, target: f64) {
    let count = std::env::var("OWNPROBE_FRAMES")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(pts.len())
        .min(pts.len());
    assert!(count >= 2);
    let pts = &pts[..count];
    let len = w * h * 4;
    let mut expected = ((pts[count - 1] - pts[0]) as f64 * target / 1e6).floor() as i32 + 1;
    // OWNPROBE_LEVEL: generated-frame level; OWNPROBE_RETARGET=index:fps changes the output rate there.
    let level = std::env::var("OWNPROBE_LEVEL")
        .ok()
        .map(|s| s.parse::<u8>().expect("OWNPROBE_LEVEL 0..3"));
    let mut retarget = std::env::var("OWNPROBE_RETARGET").ok().map(|s| {
        let (i, f) = s.split_once(':').expect("OWNPROBE_RETARGET index:fps");
        (i.parse::<i32>().unwrap(), f.parse::<f64>().unwrap())
    });
    // Output rate origin, as in the engine: index, time (us), source position, rate.
    let mut origin = (0i32, 0f64, 0f64, target);
    let destination = artifact_dir();
    fs::create_dir_all(&destination).unwrap();
    fs::write(
        destination.join("dimensions.txt"),
        format!("width={w}\nheight={h}\nformat=RGBA8 raw row order\n"),
    )
    .unwrap();
    let input = unsafe { texture(w, h, None) };
    let output = unsafe { texture(w, h, None) };
    let mut e = Interpolator::new(dir, w, h, src, target).unwrap();
    assert!(e.enable_texture_path());
    adopt(&mut e);
    if let Some(l) = level {
        assert!(
            e.set_generated_level(l).unwrap(),
            "engine has no generated levels"
        );
    }
    println!("engine_backend={} diagnostic_dump=true readback_included=true generated_level={level:?} retarget={retarget:?}",e.backend_description());
    let mut index = 0;
    let mut records = String::from("index,pts_us,nominal_source_position\n");
    let selected = std::env::var("OWNPROBE_INDICES").ok().map(|s| {
        s.split(',')
            .map(|v| v.parse::<i32>().expect("OWNPROBE_INDICES integer"))
            .collect::<Vec<_>>()
    });
    if let Some(indices) = &selected {
        assert!(!indices.is_empty() && indices.iter().all(|&i| i >= 0 && i < expected));
        println!("selected_output_indices={indices:?}");
    }
    let mut emit = |index: i32, origin: (i32, f64, f64, f64)| {
        if selected
            .as_ref()
            .is_none_or(|indices| indices.contains(&index))
        {
            let pixels = unsafe { read_texture(output, w, h) };
            let file = destination.join(format!("frame_{index:04}.rgba"));
            assert!(
                !file.exists(),
                "diagnostic output already exists: {}",
                file.display()
            );
            fs::write(file, &pixels).unwrap();
        }
        let (oi, ous, opos, rate) = origin;
        let k = (index - oi) as f64;
        let timestamp = pts[0] + (ous + k * 1e6 / rate).round() as i64;
        records.push_str(&format!(
            "{index},{timestamp},{:.9}\n",
            opos + k * src / rate
        ));
    };
    let mut retime = |index: i32,
                      e: &mut Interpolator,
                      expected: &mut i32,
                      origin: &mut (i32, f64, f64, f64)| {
        let Some((at, fps)) = retarget else { return };
        if index != at {
            return;
        }
        retarget = None;
        let us = e
            .retarget(fps, i64::from(at))
            .unwrap()
            .expect("engine cannot retarget");
        let (oi, _, opos, rate) = *origin;
        let pos = opos + (at - oi) as f64 * src / rate;
        *origin = (
            at,
            us,
            pos + (us - origin.1 - (at - oi) as f64 * 1e6 / rate) * src / 1e6,
            fps,
        );
        *expected =
            at + (((pts[count - 1] - pts[0]) as f64 - origin.1) * fps / 1e6).floor() as i32 + 1;
    };
    for (frame, &timestamp) in data.chunks_exact(len).take(count).zip(pts) {
        unsafe {
            upload(input, frame, w, h);
        }
        e.queue_texture(input, timestamp).unwrap();
        loop {
            retime(index, &mut e, &mut expected, &mut origin);
            if !(index < expected && e.render_texture(index, output).unwrap()) {
                break;
            }
            emit(index, origin);
            index += 1;
        }
    }
    e.end();
    while index < expected {
        retime(index, &mut e, &mut expected, &mut origin);
        assert!(e.render_texture(index, output).unwrap());
        emit(index, origin);
        index += 1;
    }
    assert!(!e.render_texture(index, output).unwrap());
    fs::write(destination.join("frames.csv"), records).unwrap();
    println!("engine_final_backend={}", e.backend_description());
    drop(e);
    clean("dump sequence drop");
    println!("dump_inputs={count} dump_outputs={index} expected={expected} source_fps={src} target_fps={target} directory={}",destination.display());
}
fn holdout(dir: &str, data: &[u8], pts: &[i64], w: usize, h: usize, src: f64) {
    let len = w * h * 4;
    let count = (pts.len() - 1) / 2;
    assert!(count >= 2);
    let mut e = Interpolator::new(dir, w, h, src / 2.0, src).unwrap();
    assert!(e.enable_texture_path());
    adopt(&mut e);
    println!("engine_backend={}", e.backend_description());
    let mut output = vec![0; len];
    let mut next = 0;
    let mut sums = [0.0; 6];
    let mut samples = 0;
    let pixels: Vec<usize> = (0..w * h).collect();
    // Holdout uses uniform source timestamps: observed 1ms mux rounding is irrelevant to image truth.
    for even in 0..=count {
        e.queue(
            &data[even * 2 * len..(even * 2 + 1) * len],
            (even as f64 * 2e6 / src).round() as i64,
        )
        .unwrap();
        loop {
            if next >= (count * 2 + 1) as i32 || !e.render(next, &mut output).unwrap() {
                break;
            }
            if next % 2 == 1 {
                let n = next as usize;
                let a = &data[(n - 1) * len..n * len];
                let b = &data[(n + 1) * len..(n + 2) * len];
                let truth = &data[n * len..(n + 1) * len];
                if n >= 22 && a != b {
                    let mixed = blend(a, b);
                    let own = errors(&output, truth, &pixels);
                    let near = errors(a, truth, &pixels);
                    let blend_error = errors(&mixed, truth, &pixels);
                    for (dst, value) in sums.iter_mut().zip([
                        own.0,
                        own.1,
                        near.0,
                        near.1,
                        blend_error.0,
                        blend_error.1,
                    ]) {
                        *dst += value;
                    }
                    samples += 1;
                    println!("holdout frame={n} original_pts_us={} own_mae={:.6} own_psnr={:.6} nearest_mae={:.6} nearest_psnr={:.6} blend_mae={:.6} blend_psnr={:.6}",pts[n],own.0,own.1,near.0,near.1,blend_error.0,blend_error.1);
                    if std::env::var_os("OWNPROBE_OUT").is_some()
                        && (samples <= 3 || matches!(n, 47 | 71 | 87 | 117))
                    {
                        save_case(
                            &format!("holdout_{n:04}"),
                            &[
                                ("output", &output),
                                ("truth", truth),
                                ("nearest", a),
                                ("blend", &mixed),
                            ],
                            w,
                            h,
                        );
                    }
                }
            }
            next += 1;
        }
    }
    e.end();
    while next < (count * 2 + 1) as i32 {
        assert!(e.render(next, &mut output).unwrap());
        next += 1;
    }
    assert!(!e.render(next, &mut output).unwrap());
    assert!(samples > 0, "no changing holdout samples after frame22");
    println!("holdout_summary changing_samples={samples} mean_frame_mae_own={} mean_frame_psnr_own={} mean_frame_mae_nearest={} mean_frame_psnr_nearest={} mean_frame_mae_blend={} mean_frame_psnr_blend={} quality_verdict=report_only",sums[0]/samples as f64,sums[1]/samples as f64,sums[2]/samples as f64,sums[3]/samples as f64,sums[4]/samples as f64,sums[5]/samples as f64);
    drop(e);
    clean("holdout drop");
}
// Path A's input conversion, the reference for the decode case: the decoder buffer sampled as
// GL_TEXTURE_EXTERNAL_OES (mediump, as Media3's SDR external shader; nearest as Media3 1.11.1 binds
// it, `linear` for linear sampling) into `texture`, rows in GL order like the engine's sources
// (bottom picture row first), one sample per crop texel.
struct GlReference {
    program: u32,
    framebuffer: u32,
    filter: i32,
}
impl GlReference {
    unsafe fn new(linear: bool) -> Self {
        let compile = |kind: u32, src: &str| {
            let s = glCreateShader(kind);
            let c = CString::new(src).unwrap();
            let p = c.as_ptr();
            glShaderSource(s, 1, &p, ptr::null());
            glCompileShader(s);
            let mut ok = 0;
            glGetShaderiv(s, 0x8B81, &mut ok);
            assert_ne!(ok, 0, "reference shader compile");
            s
        };
        let program = glCreateProgram();
        glAttachShader(program,compile(0x8B31,"#version 300 es\nvoid main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.0-1.0,0.0,1.0);}"));
        glAttachShader(program,compile(0x8B30,"#version 300 es\n#extension GL_OES_EGL_image_external_essl3 : require\nprecision mediump float;\nuniform samplerExternalOES s;uniform highp vec2 inv;uniform highp ivec2 origin;uniform highp int rows;out vec4 o;\nvoid main(){o=vec4(texture(s,vec2(gl_FragCoord.x+float(origin.x),float(origin.y+rows)-gl_FragCoord.y)*inv).rgb,1.0);}"));
        glLinkProgram(program);
        let mut linked = 0;
        glGetProgramiv(program, 0x8B82, &mut linked);
        assert_ne!(linked, 0, "reference program link");
        let mut framebuffer = 0;
        glGenFramebuffers(1, &mut framebuffer);
        clean("reference program");
        Self {
            program,
            framebuffer,
            filter: if linear { 0x2601 } else { 0x2600 },
        }
    }
    unsafe fn draw(&self, ahb: *mut c_void, crop: [i32; 4], texture: u32) {
        let proc_ = |n: &str| {
            let c = CString::new(n).unwrap();
            eglGetProcAddress(c.as_ptr())
        };
        let create: unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            *const i32,
        ) -> *mut c_void = std::mem::transmute(proc_("eglCreateImageKHR"));
        let destroy: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32 =
            std::mem::transmute(proc_("eglDestroyImageKHR"));
        let client: unsafe extern "C" fn(*const c_void) -> *mut c_void =
            std::mem::transmute(proc_("eglGetNativeClientBufferANDROID"));
        let target: unsafe extern "C" fn(u32, *mut c_void) =
            std::mem::transmute(proc_("glEGLImageTargetTexture2DOES"));
        let mut desc = AhbDesc::default();
        AHardwareBuffer_describe(ahb, &mut desc);
        let display = eglGetCurrentDisplay();
        let image = create(
            display,
            ptr::null_mut(),
            0x3140,
            client(ahb),
            [0x30D2, 1, 0x3038].as_ptr(),
        );
        assert!(!image.is_null(), "eglCreateImageKHR for the decoder buffer");
        let mut external = 0;
        glGenTextures(1, &mut external);
        glActiveTexture(TEX0);
        glBindTexture(0x8D65, external);
        target(0x8D65, image);
        for p in PARAMS {
            glTexParameteri(
                0x8D65,
                p,
                if p == 0x2801 || p == 0x2800 {
                    self.filter
                } else {
                    0x812F
                },
            );
        }
        glBindFramebuffer(FB, self.framebuffer);
        glFramebufferTexture2D(FB, 0x8CE0, TEX, texture, 0);
        assert_eq!(glCheckFramebufferStatus(FB), 0x8CD5);
        glUseProgram(self.program);
        glUniform1i(glGetUniformLocation(self.program, c"s".as_ptr()), 0);
        glUniform2f(
            glGetUniformLocation(self.program, c"inv".as_ptr()),
            1.0 / desc.width as f32,
            1.0 / desc.height as f32,
        );
        glUniform2i(
            glGetUniformLocation(self.program, c"origin".as_ptr()),
            crop[0],
            crop[1],
        );
        glUniform1i(
            glGetUniformLocation(self.program, c"rows".as_ptr()),
            crop[3] - crop[1],
        );
        glDisable(0x0BD0);
        glViewport(0, 0, crop[2] - crop[0], crop[3] - crop[1]);
        glDrawArrays(4, 0, 3);
        glUseProgram(0);
        glBindFramebuffer(FB, 0);
        glDeleteTextures(1, &external);
        destroy(display, image);
        clean("reference draw");
    }
}
// Decoder input: ARGS[2] is a clip, decoded by MediaCodec into an AImageReader (PRIVATE,
// GPU_SAMPLED_IMAGE) and queued with queue_hardware_buffer; OWNPROBE_DECODE=gl queues the GL reference
// texture instead. OWNPROBE_FRAMES limits the inputs, OWNPROBE_LEVEL sets the generated level and
// OWNPROBE_INDICES selects the outputs written to OWNPROBE_OUT; every output's FNV-1a 64 hash goes to frames.csv.
// Colour: OWNPROBE_LUMA_BITS (default: the track's bits-per-sample, else 8) as the app
// passes it, OWNPROBE_FILTER=linear samples linearly in both paths (conversion and
// reference), OWNPROBE_YCBCR=raw converts raw codes in the pass instead of the driver's matrix.
fn decode(dir: &str, clip: &str, w: usize, h: usize, src: f64, target: f64) {
    let gl = std::env::var("OWNPROBE_DECODE").is_ok_and(|v| v == "gl");
    let linear = std::env::var("OWNPROBE_FILTER").is_ok_and(|v| v == "linear");
    let raw = std::env::var("OWNPROBE_YCBCR").is_ok_and(|v| v == "raw");
    let forced_bits = std::env::var("OWNPROBE_LUMA_BITS")
        .ok()
        .map(|s| s.parse::<u8>().expect("OWNPROBE_LUMA_BITS 8 or 10"));
    let limit = std::env::var("OWNPROBE_FRAMES")
        .ok()
        .map_or(usize::MAX, |s| s.parse().unwrap());
    let level = std::env::var("OWNPROBE_LEVEL")
        .ok()
        .map(|s| s.parse::<u8>().expect("OWNPROBE_LEVEL 0..3"));
    let selected = std::env::var("OWNPROBE_INDICES").ok().map(|s| {
        s.split(',')
            .map(|v| v.parse::<i32>().expect("OWNPROBE_INDICES integer"))
            .collect::<Vec<_>>()
    });
    let destination = artifact_dir();
    fs::create_dir_all(&destination).unwrap();
    // Codec2 returns finished work through binder callbacks: a plain executable needs a thread pool.
    unsafe {
        ABinderProcess_startThreadPool();
    }
    let input = unsafe { texture(w, h, None) };
    let output = unsafe { texture(w, h, None) };
    let reference = if gl {
        Some(unsafe { GlReference::new(linear) })
    } else {
        None
    };
    let mut e = Interpolator::new(dir, w, h, src, target).unwrap();
    assert!(e.enable_texture_path());
    adopt(&mut e);
    if let Some(l) = level {
        assert!(
            e.set_generated_level(l).unwrap(),
            "engine has no generated levels"
        );
    }
    println!("engine_backend={} decode_input={} generated_level={level:?} selected_output_indices={selected:?}",e.backend_description(),if gl {"gl_reference"} else {"hardware_buffer"});
    let mut records = String::from("index,fnv1a64\n");
    let mut index = 0;
    let mut emit = |index: i32| {
        let pixels = unsafe { read_texture(output, w, h) };
        let hash = pixels.iter().fold(0xcbf29ce484222325u64, |a, &b| {
            (a ^ b as u64).wrapping_mul(0x100000001b3)
        });
        records.push_str(&format!("{index},{hash:016x}\n"));
        if selected.as_ref().is_some_and(|s| s.contains(&index)) {
            fs::write(destination.join(format!("frame_{index:04}.rgba")), &pixels).unwrap();
        }
    };
    let (mut inputs, mut buffers) = (0usize, Vec::new());
    unsafe {
        let ex = AMediaExtractor_new();
        // The extractor runs in the media server, which cannot open a shell path: pass the fd.
        let file = fs::File::open(clip).unwrap();
        let length = file.metadata().unwrap().len() as i64;
        use std::os::fd::AsRawFd;
        assert_eq!(
            AMediaExtractor_setDataSourceFd(ex, file.as_raw_fd(), 0, length),
            0,
            "setDataSourceFd {clip}"
        );
        let mut chosen = None;
        for i in 0..AMediaExtractor_getTrackCount(ex) {
            let f = AMediaExtractor_getTrackFormat(ex, i);
            let mut mime = ptr::null();
            AMediaFormat_getString(f, c"mime".as_ptr(), &mut mime);
            let m = std::ffi::CStr::from_ptr(mime).to_owned();
            if m.to_bytes().starts_with(b"video/") && chosen.is_none() {
                chosen = Some((i, f, m));
            } else {
                AMediaFormat_delete(f);
            }
        }
        let (track, format, mime) = chosen.expect("no video track");
        AMediaExtractor_selectTrack(ex, track);
        let (mut cw, mut ch) = (0, 0);
        AMediaFormat_getInt32(format, c"width".as_ptr(), &mut cw);
        AMediaFormat_getInt32(format, c"height".as_ptr(), &mut ch);
        let mut track_bits = 0;
        let has_bits = AMediaFormat_getInt32(format, c"bits-per-sample".as_ptr(), &mut track_bits);
        let color = smoothframes::DecoderColor {
            luma_bits: forced_bits.unwrap_or(if has_bits && track_bits > 0 {
                track_bits as u8
            } else {
                8
            }),
            raw,
            linear,
            hdr: None,
        };
        println!("decode clip={clip} mime={mime:?} width={cw} height={ch} track_bits_per_sample={} decoder_color={color:?} gl_filter={}",
            if has_bits {track_bits.to_string()} else {"absent".into()},if linear {"linear"} else {"nearest"});
        let mut reader = ptr::null_mut();
        assert_eq!(
            AImageReader_newWithUsage(cw, ch, 0x22, 0x100, 4, &mut reader),
            0,
            "AImageReader PRIVATE GPU_SAMPLED_IMAGE"
        );
        let mut window = ptr::null_mut();
        assert_eq!(AImageReader_getWindow(reader, &mut window), 0);
        let codec = AMediaCodec_createDecoderByType(mime.as_ptr());
        assert!(!codec.is_null(), "decoder for {mime:?}");
        assert_eq!(
            AMediaCodec_configure(codec, format, window, ptr::null_mut(), 0),
            0,
            "configure"
        );
        assert_eq!(AMediaCodec_start(codec), 0, "start");
        let (mut input_done, mut output_done, mut idle) = (false, false, 0);
        while !output_done && inputs < limit && idle < 400 {
            if !input_done {
                let i = AMediaCodec_dequeueInputBuffer(codec, 2000);
                if i >= 0 {
                    let mut cap = 0;
                    let buf = AMediaCodec_getInputBuffer(codec, i as usize, &mut cap);
                    let n = AMediaExtractor_readSampleData(ex, buf, cap);
                    if n < 0 {
                        AMediaCodec_queueInputBuffer(codec, i as usize, 0, 0, 0, 4);
                        input_done = true;
                    } else {
                        AMediaCodec_queueInputBuffer(
                            codec,
                            i as usize,
                            0,
                            n as usize,
                            AMediaExtractor_getSampleTime(ex) as u64,
                            0,
                        );
                        AMediaExtractor_advance(ex);
                    }
                }
            }
            let mut info = CodecInfo::default();
            let o = AMediaCodec_dequeueOutputBuffer(codec, &mut info, 5000);
            if o < 0 {
                idle += 1;
                continue;
            }
            output_done = info.flags & 4 != 0;
            if info.size == 0 && output_done {
                AMediaCodec_releaseOutputBuffer(codec, o as usize, false);
                break;
            }
            AMediaCodec_releaseOutputBuffer(codec, o as usize, true);
            let mut image = ptr::null_mut();
            for _ in 0..100 {
                if AImageReader_acquireNextImage(reader, &mut image) == 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert!(
                !image.is_null(),
                "no reader image for pts_us={}",
                info.pts_us
            );
            idle = 0;
            let (mut ahb, mut crop) = (ptr::null_mut(), [0i32; 4]);
            AImage_getHardwareBuffer(image, &mut ahb);
            AImage_getCropRect(image, &mut crop);
            if !buffers.contains(&ahb) {
                let mut d = AhbDesc::default();
                AHardwareBuffer_describe(ahb, &mut d);
                println!("decoder_buffer index={} pts_us={} crop={crop:?} buffer={}x{} format=0x{:x} usage=0x{:x}",buffers.len(),info.pts_us,d.width,d.height,d.format,d.usage);
                buffers.push(ahb);
            }
            match &reference {
                Some(r) => {
                    r.draw(ahb, crop, input);
                    e.queue_texture(input, info.pts_us).unwrap();
                    glFinish();
                }
                None => e
                    .queue_hardware_buffer(
                        ahb,
                        smoothframes::Crop {
                            left: crop[0] as u32,
                            top: crop[1] as u32,
                            width: (crop[2] - crop[0]) as u32,
                            height: (crop[3] - crop[1]) as u32,
                        },
                        color,
                        info.pts_us,
                    )
                    .unwrap(),
            }
            AImage_delete(image);
            inputs += 1;
            while e.render_texture(index, output).unwrap() {
                emit(index);
                index += 1;
            }
        }
        e.end();
        while e.render_texture(index, output).unwrap() {
            emit(index);
            index += 1;
        }
        println!("decode inputs={inputs} outputs={index} decoder_buffers={} input_done={input_done} output_done={output_done} idle={idle}",buffers.len());
        if !gl {
            for &b in &buffers {
                e.forget_hardware_buffer(b).unwrap();
            }
        }
        drop(e);
        clean("decode drop");
        AMediaCodec_stop(codec);
        AMediaCodec_delete(codec);
        AImageReader_delete(reader);
        AMediaFormat_delete(format);
        AMediaExtractor_delete(ex);
    }
    fs::write(destination.join("frames.csv"), records).unwrap();
    println!(
        "decode_outputs={index} source_fps={src} target_fps={target} directory={}",
        destination.display()
    );
}
// HDR input: OWNPROBE_CASE=hdr writes a synthetic P010 AHardwareBuffer of WIDTH x HEIGHT (a
// multiple of 4): Y codes over the whole 10-bit range per pixel, Cb and Cr constant per 4x4 luma block on a
// hashed code grid. It converts it with the decoder-input pass for PQ and HLG, limited and full range (one
// engine each; output 0 is the source), reads output 0 back and prints, per channel, the max and mean of
// |GPU - 255 * host f64 reference (smooth_timeline::hdr_tone)| over the block-interior pixels (x % 4 and
// y % 4 in 1..=2, so chroma siting cannot pick a neighbour block). Pass: max <= 1.0 and mean <= 0.3 LSB.
#[repr(C)]
struct AhbPlane {
    data: *mut u8,
    pixel_stride: u32,
    row_stride: u32,
}
#[repr(C)]
struct AhbPlanes {
    count: u32,
    planes: [AhbPlane; 4],
}
extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}
fn hdr_code_y(x: usize, y: usize) -> u32 {
    ((x * 37 + y * 101) % 1024) as u32
}
fn hdr_code_c(x: usize, y: usize) -> (u32, u32) {
    let (bx, by) = (x / 4, y / 4);
    (
        ((bx * 173 + by * 59 + 64) % 1024) as u32,
        ((bx * 97 + by * 211 + 300) % 1024) as u32,
    )
}
/// The synthetic P010 buffer of the hdr and hdr_out cases and its plane layout.
fn p010_buffer(w: usize, h: usize) -> (*mut c_void, Vec<String>) {
    assert!(
        w.is_multiple_of(4) && h.is_multiple_of(4),
        "hdr case: {w}x{h} is not a multiple of 4"
    );
    let (code_y, code_c) = (hdr_code_y, hdr_code_c);
    unsafe {
        let lib = dlopen(c"libnativewindow.so".as_ptr(), 2);
        assert!(!lib.is_null(), "dlopen libnativewindow.so");
        let sym = |n: &std::ffi::CStr| {
            let p = dlsym(lib, n.as_ptr());
            assert!(!p.is_null(), "dlsym {n:?}");
            p
        };
        let allocate: unsafe extern "C" fn(*const AhbDesc, *mut *mut c_void) -> i32 =
            std::mem::transmute(sym(c"AHardwareBuffer_allocate"));
        let lock: unsafe extern "C" fn(
            *mut c_void,
            u64,
            i32,
            *const c_void,
            *mut AhbPlanes,
        ) -> i32 = std::mem::transmute(sym(c"AHardwareBuffer_lockPlanes"));
        let unlock: unsafe extern "C" fn(*mut c_void, *mut i32) -> i32 =
            std::mem::transmute(sym(c"AHardwareBuffer_unlock"));
        // P010 (AHARDWAREBUFFER_FORMAT_YCbCr_P010), CPU_WRITE_OFTEN | GPU_SAMPLED_IMAGE.
        let desc = AhbDesc {
            width: w as u32,
            height: h as u32,
            layers: 1,
            format: 0x36,
            usage: 0x30 | 0x100,
            ..Default::default()
        };
        let mut ahb = ptr::null_mut();
        let rc = allocate(&desc, &mut ahb);
        assert!(
            rc == 0 && !ahb.is_null(),
            "AHardwareBuffer_allocate P010 {w}x{h}: {rc}"
        );
        let mut planes = AhbPlanes {
            count: 0,
            planes: std::array::from_fn(|_| AhbPlane {
                data: ptr::null_mut(),
                pixel_stride: 0,
                row_stride: 0,
            }),
        };
        let rc = lock(ahb, 0x30, -1, ptr::null(), &mut planes);
        assert_eq!(rc, 0, "AHardwareBuffer_lockPlanes");
        let layout: Vec<String> = planes.planes[..planes.count as usize]
            .iter()
            .map(|p| {
                format!(
                    "pixel_stride={} row_stride={}",
                    p.pixel_stride, p.row_stride
                )
            })
            .collect();
        assert_eq!(planes.count, 3, "P010 planes: {layout:?}");
        let put = |p: &AhbPlane, x: usize, y: usize, code: u32| {
            let at = p
                .data
                .add(y * p.row_stride as usize + x * p.pixel_stride as usize);
            (at as *mut u16).write_unaligned((code << 6) as u16);
        };
        for y in 0..h {
            for x in 0..w {
                put(&planes.planes[0], x, y, code_y(x, y));
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let (cb, cr) = code_c(2 * x, 2 * y);
                put(&planes.planes[1], x, y, cb);
                put(&planes.planes[2], x, y, cr);
            }
        }
        assert_eq!(unlock(ahb, ptr::null_mut()), 0, "AHardwareBuffer_unlock");
        (ahb, layout)
    }
}
fn hdr_case(dir: &str, w: usize, h: usize, src: f64, target: f64) {
    use smooth_timeline::hdr_tone::{tone_map, Transfer};
    let (code_y, code_c) = (hdr_code_y, hdr_code_c);
    let (ahb, planes) = p010_buffer(w, h);
    let mut d = AhbDesc::default();
    unsafe {
        AHardwareBuffer_describe(ahb, &mut d);
    }
    println!(
        "hdr_case buffer={}x{} format=0x{:x} usage=0x{:x} planes={planes:?}",
        d.width, d.height, d.format, d.usage
    );
    let mut pass = true;
    for (transfer, full_range) in [
        (Transfer::Pq, false),
        (Transfer::Hlg, false),
        (Transfer::Pq, true),
        (Transfer::Hlg, true),
    ] {
        let color = smoothframes::DecoderColor {
            luma_bits: 10,
            raw: false,
            linear: false,
            hdr: Some(smoothframes::HdrInput {
                transfer,
                full_range,
                output: false,
            }),
        };
        let mut e = Interpolator::new(dir, w, h, src, target).unwrap();
        assert!(e.enable_texture_path());
        let crop = smoothframes::Crop {
            left: 0,
            top: 0,
            width: w as u32,
            height: h as u32,
        };
        unsafe {
            e.queue_hardware_buffer(ahb, crop, color, 0).unwrap();
            e.queue_hardware_buffer(ahb, crop, color, (1e6 / src) as i64)
                .unwrap();
        }
        e.end();
        let mut rgba = vec![0u8; w * h * 4];
        let produced = e.render(0, &mut rgba).unwrap();
        e.forget_hardware_buffer(ahb).unwrap();
        drop(e);
        clean("hdr drop");
        // Readback rows are in GL order: row r holds buffer row h - 1 - r (the pass's flip); the unflipped
        // mapping is printed as a diagnostic only.
        for flipped in [true, false] {
            let (mut max, mut sum, mut over, mut n, mut alpha) =
                ([0f64; 3], [0f64; 3], [0usize; 3], 0usize, 0usize);
            for r in 0..h {
                let y = if flipped { h - 1 - r } else { r };
                if !(1..=2).contains(&(y % 4)) {
                    continue;
                }
                for x in (0..w).filter(|x| (1..=2).contains(&(x % 4))) {
                    let (cb, cr) = code_c(x, y);
                    let want = tone_map(
                        transfer,
                        full_range,
                        [code_y(x, y), cb, cr].map(|c| f64::from(c) / 1023.0),
                    );
                    let px = &rgba[(r * w + x) * 4..(r * w + x) * 4 + 4];
                    if px[3] != 255 {
                        alpha += 1;
                    }
                    for c in 0..3 {
                        let diff = (f64::from(px[c]) - 255.0 * want[c]).abs();
                        max[c] = max[c].max(diff);
                        sum[c] += diff;
                        if diff > 1.0 {
                            over[c] += 1;
                        }
                    }
                    n += 1;
                }
            }
            let mean = sum.map(|s| s / n as f64);
            let ok = max.iter().all(|&m| m <= 1.0) && mean.iter().all(|&m| m <= 0.3) && alpha == 0;
            if flipped {
                pass &= ok && produced;
            }
            println!("hdr_case transfer={} range={} rows={} produced={produced} pixels={n} max_lsb=[{:.3},{:.3},{:.3}] mean_lsb=[{:.4},{:.4},{:.4}] over_1_lsb={over:?} alpha_not_255={alpha} {}",
                transfer.name(),if full_range {"full"} else {"limited"},if flipped {"gl_order"} else {"unflipped_diagnostic"},max[0],max[1],max[2],mean[0],mean[1],mean[2],
                if flipped {if ok {"PASS"} else {"FAIL"}} else {"-"});
        }
    }
    unsafe {
        let release: unsafe extern "C" fn(*mut c_void) = std::mem::transmute(dlsym(
            dlopen(c"libnativewindow.so".as_ptr(), 2),
            c"AHardwareBuffer_release".as_ptr(),
        ));
        release(ahb);
    }
    println!("hdr_case result={}", if pass { "PASS" } else { "FAIL" });
    assert!(pass, "hdr case failed");
}
fn release_ahb(ahb: *mut c_void) {
    unsafe {
        let release: unsafe extern "C" fn(*mut c_void) = std::mem::transmute(dlsym(
            dlopen(c"libnativewindow.so".as_ptr(), 2),
            c"AHardwareBuffer_release".as_ptr(),
        ));
        release(ahb);
    }
}
// HDR output: OWNPROBE_CASE=hdr_out converts the hdr case's P010 buffer with the HDR output pass (no tone
// map, RGBA16F display image of a Display, as the app's HDR output path) for PQ and HLG, limited and full range, reads
// the image back and prints per channel the max and mean |1023 * GPU - 1023 * host| in 10-bit code units against the
// host reference smooth_timeline::hdr_tone::electrical (Media3's matrix and clamp) over the block-interior pixels, rows
// in GL order as the hdr case. Pass: max <= 0.5 and mean <= 0.15 code and alpha 1: the 10-bit signal survives. fp16
// steps are 2^-11 on [0.5, 1), 0.4995 of a 10-bit code; Vulkan lets the fp16 store round toward zero, so the error can
// reach one step, still below half a code.
fn hdr_out_case(w: usize, h: usize) {
    use smooth_timeline::hdr_tone::{electrical, Transfer};
    use smoothframes::{Crop, DecoderColor, Display, HdrInput, SearchQuality};
    let (ahb, planes) = p010_buffer(w, h);
    println!("hdr_out buffer={w}x{h} planes={planes:?}");
    let mut pass = true;
    for (transfer, full_range) in [
        (Transfer::Pq, false),
        (Transfer::Hlg, false),
        (Transfer::Pq, true),
        (Transfer::Hlg, true),
    ] {
        let mut display = Display::new(w, h, SearchQuality::Standard).unwrap();
        display.set_hdr_output(Some((transfer, None))).unwrap();
        let id = display.create_target(w as u32, h as u32).unwrap();
        let color = DecoderColor {
            luma_bits: 10,
            raw: false,
            linear: false,
            hdr: Some(HdrInput {
                transfer,
                full_range,
                output: true,
            }),
        };
        unsafe {
            display
                .convert(
                    ahb,
                    Crop {
                        left: 0,
                        top: 0,
                        width: w as u32,
                        height: h as u32,
                    },
                    color,
                    id,
                )
                .unwrap();
        }
        let px = display.read_target(id).unwrap();
        display.forget_inputs();
        drop(display);
        let (mut max, mut sum, mut n, mut alpha) = ([0f64; 3], [0f64; 3], 0usize, 0usize);
        for r in 0..h {
            let y = h - 1 - r;
            if !(1..=2).contains(&(y % 4)) {
                continue;
            }
            for x in (0..w).filter(|x| (1..=2).contains(&(x % 4))) {
                let (cb, cr) = hdr_code_c(x, y);
                let want = electrical(
                    full_range,
                    [hdr_code_y(x, y), cb, cr].map(|c| f64::from(c) / 1023.0),
                );
                let p = &px[(r * w + x) * 4..(r * w + x) * 4 + 4];
                if p[3] != 1.0 {
                    alpha += 1;
                }
                for c in 0..3 {
                    let diff = (1023.0 * f64::from(p[c]) - 1023.0 * want[c]).abs();
                    max[c] = max[c].max(diff);
                    sum[c] += diff;
                }
                n += 1;
            }
        }
        let mean = sum.map(|s| s / n as f64);
        let ok =
            n > 0 && max.iter().all(|&m| m <= 0.5) && mean.iter().all(|&m| m <= 0.15) && alpha == 0;
        pass &= ok;
        println!("hdr_out transfer={} range={} pixels={n} max_code=[{:.3},{:.3},{:.3}] mean_code=[{:.4},{:.4},{:.4}] alpha_not_1={alpha} {}",
            transfer.name(),if full_range {"full"} else {"limited"},max[0],max[1],max[2],mean[0],mean[1],mean[2],if ok {"PASS"} else {"FAIL"});
    }
    release_ahb(ahb);
    println!("hdr_out result={}", if pass { "PASS" } else { "FAIL" });
    assert!(pass, "hdr_out case failed");
}
// HDR output: OWNPROBE_CASE=hdr_surface attaches an AImageReader window (RGBA_8888, CPU_READ_OFTEN, the
// present case's window path) to a Display in HDR output mode for PQ and for HLG, prints the attach description (the
// surface's formats x colour spaces) and the HDR swapchain decision line, then converts the hdr case's P010 buffer and
// presents it once through the chosen pass. Diagnostic: it passes when attach and present return without error.
fn hdr_surface_case(w: usize, h: usize) {
    use smooth_timeline::hdr_tone::Transfer;
    use smoothframes::{Crop, DecoderColor, Display, HdrInput, SearchQuality};
    let (ahb, _) = p010_buffer(w, h);
    let mut pass = true;
    for transfer in [Transfer::Pq, Transfer::Hlg] {
        let mut display = Display::new(w, h, SearchQuality::Standard).unwrap();
        display.set_hdr_output(Some((transfer, None))).unwrap();
        let (mut reader, mut window) = (ptr::null_mut(), ptr::null_mut());
        unsafe {
            assert_eq!(
                AImageReader_newWithUsage(w as i32, h as i32, 1, 3, 3, &mut reader),
                0,
                "AImageReader RGBA_8888 CPU_READ_OFTEN"
            );
            assert_eq!(AImageReader_getWindow(reader, &mut window), 0);
        }
        let attached = unsafe { display.attach_window(window, w as u32, h as u32, 0) };
        println!(
            "hdr_surface transfer={} attach={}",
            transfer.name(),
            attached
                .as_ref()
                .map_or_else(|e| format!("ERROR {e}"), |d| d.clone())
        );
        println!(
            "hdr_surface transfer={} decision={}",
            transfer.name(),
            display.hdr_decision().unwrap_or("none")
        );
        let id = display.create_target(w as u32, h as u32).unwrap();
        let color = DecoderColor {
            luma_bits: 10,
            raw: false,
            linear: false,
            hdr: Some(HdrInput {
                transfer,
                full_range: false,
                output: true,
            }),
        };
        unsafe {
            display
                .convert(
                    ahb,
                    Crop {
                        left: 0,
                        top: 0,
                        width: w as u32,
                        height: h as u32,
                    },
                    color,
                    id,
                )
                .unwrap();
        }
        let presented = display.present(id, 0);
        println!(
            "hdr_surface transfer={} present={presented:?}",
            transfer.name()
        );
        pass &= attached.is_ok() && presented.is_ok();
        display.detach_window();
        display.forget_inputs();
        drop(display);
        unsafe {
            AImageReader_delete(reader);
        }
    }
    release_ahb(ahb);
    println!("hdr_surface result={}", if pass { "PASS" } else { "FAIL" });
    assert!(pass, "hdr_surface case failed");
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(
        args.len(),
        8,
        "usage: ownprobe PLUGINS RGBA PTS WIDTH HEIGHT SOURCE_FPS TARGET_FPS"
    );
    let (w, h) = (
        args[4].parse::<usize>().unwrap(),
        args[5].parse::<usize>().unwrap(),
    );
    let (src, target) = (
        args[6].parse::<f64>().unwrap(),
        args[7].parse::<f64>().unwrap(),
    );
    assert!(w > 0 && h > 0 && src.is_finite() && src > 0.0 && target.is_finite() && target > src);
    let selected = std::env::var("OWNPROBE_CASE").ok();
    let case = selected.as_deref();
    assert!(
        matches!(
            case,
            None | Some(
                "eos"
                    | "static"
                    | "right"
                    | "left"
                    | "vertical"
                    | "large_translation"
                    | "cut"
                    | "cut_isoluminant"
                    | "contracts"
                    | "lifecycle"
                    | "benchmark"
                    | "paced"
                    | "holdout"
                    | "dump"
                    | "decode"
                    | "present"
                    | "hdr"
                    | "hdr_out"
                    | "hdr_surface"
            )
        ),
        "unknown OWNPROBE_CASE={case:?}"
    );
    let context = if case == Some("present") {
        egl::Context::with_windows(3)
    } else {
        egl::Context::new(3)
    }
    .unwrap();
    clean("EGL creation");
    if case == Some("lifecycle") {
        lifecycle(&args[1]);
        return;
    }
    if case == Some("decode") {
        decode(&args[1], &args[2], w, h, src, target);
        return;
    }
    if case == Some("hdr") {
        hdr_case(&args[1], w, h, src, target);
        return;
    }
    if case == Some("hdr_out") {
        hdr_out_case(w, h);
        return;
    }
    if case == Some("hdr_surface") {
        hdr_surface_case(w, h);
        return;
    }
    if case.is_none() || matches!(case, Some("eos" | "contracts")) {
        rounded_pts_eos(&args[1]);
    }
    if case == Some("eos") {
        return;
    }
    if !matches!(
        case,
        Some("benchmark" | "paced" | "holdout" | "dump" | "present")
    ) {
        synthetic(&args[1], case);
    }
    if case.is_some()
        && !matches!(
            case,
            Some("benchmark" | "paced" | "holdout" | "dump" | "present")
        )
    {
        return;
    }
    let data = fs::read(&args[2]).unwrap();
    let pts: Vec<i64> = fs::read_to_string(&args[3])
        .unwrap()
        .lines()
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(pts.len() >= 6 && pts.windows(2).all(|p| p[1] > p[0]));
    assert_eq!(data.len(), pts.len() * w * h * 4);
    println!(
        "raw input={} pts={} frames={} width={w} height={h}",
        Path::new(&args[2]).display(),
        Path::new(&args[3]).display(),
        pts.len()
    );
    if case == Some("dump") {
        dump_sequence(&args[1], &data, &pts, w, h, src, target);
        return;
    }
    if case == Some("present") {
        present_case::run(&context, &args[1], &data, &pts, w, h, src, target);
        return;
    }
    if case == Some("paced") {
        paced(&args[1], &data, &pts, w, h, src, target);
        return;
    }
    if case != Some("holdout") {
        benchmark(&args[1], &data, &pts, w, h, src, target);
    }
    if case == Some("holdout") || std::env::var_os("OWNPROBE_HOLDOUT").is_some() {
        holdout(&args[1], &data, &pts, w, h, src);
    }
}
