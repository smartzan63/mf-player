//! Real EGL byte-equivalence/state checks and captured-frame texture-path benchmark.
#[path = "../color.rs"]
mod color;
#[path = "support/egl.rs"]
mod egl;
#[path = "../gpu.rs"]
mod gpu;
use smoothframes::Interpolator;
use std::{ffi::c_void, fs, ptr, time::Instant};

#[link(name = "GLESv3")]
extern "C" {
    fn glGetError() -> u32;
    fn glGetIntegerv(p: u32, v: *mut i32);
    fn glGetBooleanv(p: u32, v: *mut u8);
    fn glIsEnabled(p: u32) -> u8;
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
fn clean(stage: &str) {
    unsafe {
        let e = glGetError();
        assert_eq!(e, 0, "{stage}: GL error 0x{e:04x}");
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
    for unit in 0..3 {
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
unsafe fn hostile(source: u32, others: [u32; 2]) {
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
    let mut samplers = [0; 3];
    glGenSamplers(3, samplers.as_mut_ptr());
    for (unit, t) in [source, others[0], others[1]].into_iter().enumerate() {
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
fn equal(label: &str, a: &[u8], b: &[u8]) {
    assert_eq!(a.len(), b.len(), "{label} lengths");
    if let Some(i) = a.iter().zip(b).position(|(a, b)| a != b) {
        panic!("{label}: byte {i}: CPU={} GPU={}", a[i], b[i]);
    }
}
fn verify(frame: &[u8], w: usize, h: usize, label: &str) {
    let (cw, ch) = (w / 2, h / 2);
    let (ys, us, vs) = (w + 13, cw + 7, cw + 19);
    // Minimal final rows: no readable padding beyond the final active sample.
    let mut y = vec![0xA5; ys * (h - 1) + w];
    let mut u = vec![0xA5; us * (ch - 1) + cw];
    let mut v = vec![0xA5; vs * (ch - 1) + cw];
    color::rgba_to_yuv(frame, w, h, &mut y, ys, &mut u, us, &mut v, vs);
    let mut nv12 = Vec::with_capacity(w * h * 3 / 2);
    for row in 0..h {
        nv12.extend_from_slice(&y[row * ys..][..w]);
    }
    for row in 0..ch {
        for col in 0..cw {
            nv12.extend_from_slice(&[u[row * us + col], v[row * vs + col]]);
        }
    }
    unsafe {
        let source = texture(w, h, Some(frame));
        let output = texture(w, h, None);
        let other = texture(4, 2, None);
        hostile(source, [output, other]);
        let before = state(source);
        let mut converter = gpu::GpuConverter::new(w, h).expect("GPU converter required");
        clean("converter constructor");
        assert_eq!(before, state(source), "constructor state");
        equal(
            &format!("{label} RGBA->NV12"),
            &nv12,
            converter.read_nv12(source).unwrap(),
        );
        clean("encode");
        assert_eq!(before, state(source), "encode state");
        converter.draw_i420(&y, ys, &u, us, &v, vs, output).unwrap();
        clean("decode");
        assert_eq!(before, state(source), "decode state");
        let actual = read_texture(output, w, h);
        let mut expected = vec![0; w * h * 4];
        color::yuv_to_rgba(&y, ys, &u, us, &v, vs, w, h, &mut expected);
        equal(&format!("{label} padded I420->RGBA"), &expected, &actual);
        drop(converter);
        clean("converter drop");
    }
    println!("PASS colour_equivalence label={label} width={w} height={h} padded_minimal_planes=true state_preserved=true");
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(
        args.len(),
        8,
        "usage: glprobe PLUGINS RGBA PTS WIDTH HEIGHT SOURCE_FPS TARGET_FPS"
    );
    let (w, h) = (
        args[4].parse::<usize>().unwrap(),
        args[5].parse::<usize>().unwrap(),
    );
    let (src, target) = (
        args[6].parse::<f64>().unwrap(),
        args[7].parse::<f64>().unwrap(),
    );
    assert!(w > 0 && w % 4 == 0 && h > 0 && h % 2 == 0);
    assert!(src.is_finite() && src > 0.0 && target.is_finite() && target >= src);
    let data = fs::read(&args[2]).unwrap();
    let pts: Vec<i64> = fs::read_to_string(&args[3])
        .unwrap()
        .lines()
        .map(|v| v.parse().unwrap())
        .collect();
    let frame_len = w.checked_mul(h).and_then(|v| v.checked_mul(4)).unwrap();
    assert!(pts.len() >= 6);
    assert_eq!(data.len(), pts.len().checked_mul(frame_len).unwrap());
    assert!(pts.windows(2).all(|p| p[1] > p[0]));
    let _context = egl::Context::new(3).expect("real GLES3 context required");
    clean("initial EGL context");
    // Asymmetric rows and columns catch flips and wrong chroma pairing independently of capture content.
    let mut orientation = vec![0; 8 * 6 * 4];
    for row in 0..6 {
        for col in 0..8 {
            let i = (row * 8 + col) * 4;
            orientation[i..i + 4].copy_from_slice(&[
                (row * 37 + col * 3) as u8,
                (col * 29) as u8,
                (row * 31 + col * 11) as u8,
                255,
            ]);
        }
    }
    verify(&orientation, 8, 6, "orientation");
    verify(&data[..frame_len], w, h, "capture_first");
    verify(&data[data.len() - frame_len..], w, h, "capture_last");
    unsafe {
        normal_pixels();
        for p in CAPS {
            glDisable(p);
        }
        glColorMask(1, 1, 1, 1);
        for unit in 0..3 {
            glBindSampler(unit, 0);
        }
    }
    clean("benchmark reset");
    let setup = Instant::now();
    let mut engine = Interpolator::new(&args[1], w, h, src, target).unwrap();
    assert!(
        engine.enable_texture_path(),
        "benchmark requires GPU conversion; CPU fallback forbidden"
    );
    let input = unsafe { texture(w, h, None) };
    let output = unsafe { texture(w, h, None) };
    unsafe {
        glFinish();
    }
    clean("benchmark setup");
    println!("setup_seconds={:.6}", setup.elapsed().as_secs_f64());
    let expected = (((pts[pts.len() - 1] - pts[0]) as f64 * target / 1e6).floor() as i32)
        .checked_add(1)
        .unwrap();
    assert!(expected > 0);
    let mut index = 0;
    let mut queue_s = 0.0;
    let mut render_s = 0.0;
    let mut render_samples = Vec::new();
    let start = Instant::now();
    for (frame, &timestamp) in data.chunks_exact(frame_len).zip(&pts) {
        let t = Instant::now();
        unsafe {
            glActiveTexture(TEX0);
            glBindTexture(TEX, input);
            glTexSubImage2D(
                TEX,
                0,
                0,
                0,
                w as i32,
                h as i32,
                RGBA,
                BYTE,
                frame.as_ptr().cast(),
            );
        }
        clean("benchmark input upload");
        engine.queue_texture(input, timestamp).unwrap();
        queue_s += t.elapsed().as_secs_f64();
        while index < expected {
            let t = Instant::now();
            let ready = engine.render_texture(index, output).unwrap();
            let dt = t.elapsed().as_secs_f64();
            render_s += dt;
            if !ready {
                break;
            }
            render_samples.push(dt);
            index += 1;
        }
    }
    engine.end();
    while index < expected {
        let t = Instant::now();
        assert!(
            engine.render_texture(index, output).unwrap(),
            "EOS missing output index={index}"
        );
        let dt = t.elapsed().as_secs_f64();
        render_s += dt;
        render_samples.push(dt);
        index += 1;
    }
    unsafe {
        glFinish();
    } // Includes completion of the final GPU upload/conversion/draw in elapsed time.
    clean("benchmark finish");
    let elapsed = start.elapsed().as_secs_f64();
    assert_eq!(index, expected);
    let last = unsafe { read_texture(output, w, h) };
    assert!(last.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
    let media_seconds = (pts[pts.len() - 1] - pts[0]) as f64 / 1e6 + 1.0 / src;
    println!("render_seconds_by_output={render_samples:?}");
    println!("native_gl_real_frames width={w} height={h} source_fps={src} target_fps={target} inputs={} outputs={index} expected={expected} media_seconds={media_seconds:.6} elapsed_seconds={elapsed:.6} upload_and_queue_seconds={queue_s:.6} render_submission_seconds={render_s:.6} realtime_ratio={:.6} gpu_required=true gl_finish_in_timer=true",pts.len(),media_seconds/elapsed);
    println!("PASS: colour bytes, orientation, padded strides, GL state, GPU path and EOS output count; throughput includes capture upload, excludes decoder/audio/display");
    drop(engine);
    clean("engine drop");
}
