//! `OWNPROBE_CASE=present`: the engine's window presentation against Media3's final GL
//! draw, both into AImageReader windows (RGBA_8888, CPU_READ_OFTEN). Per output: the engine presents its
//! output image (`Interpolator::present`) into one reader; the reference draws the same output texture with
//! Media3's own shaders (vertex_shader_transformation_es2 + fragment_shader_copy_es2, mediump; highp with
//! OWNPROBE_PRESENT_PRECISION=highp) and matrices (ScaleAndRotateTransformation then
//! Presentation.LAYOUT_SCALE_TO_FIT, recomputed here independently of the engine's inverse map) into the
//! other, with eglPresentationTimeANDROID. Both images are compared in memory (no dumps); every image's
//! FNV-1a 64 goes to present.csv in OWNPROBE_OUT. OWNPROBE_PRESENT_CASES selects cases by label;
//! OWNPROBE_PRESENT_CROP=label,index,x,y,w,h writes that crop of both images as raw RGBA.
use super::egl::Context;
use super::{
    clean, eglGetProcAddress, glActiveTexture, glAttachShader, glBindBuffer, glBindFramebuffer,
    glBindTexture, glBindVertexArray, glColorMask, glCompileShader, glCreateProgram,
    glCreateShader, glDisable, glDrawArrays, glFinish, glGetProgramiv, glGetShaderiv,
    glGetUniformLocation, glLinkProgram, glShaderSource, glTexParameteri, glUniform1i,
    glUseProgram, glViewport, read_texture, texture, upload, AImageReader_acquireNextImage,
    AImageReader_delete, AImageReader_getWindow, AImageReader_newWithUsage, AImage_delete,
    Interpolator, TEX, TEX0,
};
use smoothframes::Presented;
use std::{
    ffi::{c_char, c_void, CString},
    fs,
    path::Path,
    ptr,
    time::{Duration, Instant},
};

#[link(name = "GLESv3")]
extern "C" {
    fn glClearColor(r: f32, g: f32, b: f32, a: f32);
    fn glClear(mask: u32);
    fn glGetAttribLocation(p: u32, name: *const c_char) -> i32;
    fn glVertexAttribPointer(
        i: u32,
        n: i32,
        kind: u32,
        normalized: u8,
        stride: i32,
        data: *const c_void,
    );
    fn glEnableVertexAttribArray(i: u32);
    fn glDisableVertexAttribArray(i: u32);
    fn glUniformMatrix4fv(l: i32, n: i32, transpose: u8, v: *const f32);
}
#[link(name = "mediandk")]
extern "C" {
    fn AImage_getWidth(i: *const c_void, out: *mut i32) -> i32;
    fn AImage_getHeight(i: *const c_void, out: *mut i32) -> i32;
    fn AImage_getTimestamp(i: *const c_void, out: *mut i64) -> i32;
    fn AImage_getPlaneRowStride(i: *const c_void, plane: i32, out: *mut i32) -> i32;
    fn AImage_getPlaneData(i: *const c_void, plane: i32, data: *mut *mut u8, len: *mut i32) -> i32;
}
#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}
extern "C" {
    fn clock_gettime(clock: i32, t: *mut Timespec) -> i32;
}
fn monotonic_ns() -> i64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    unsafe { clock_gettime(1, &mut t) };
    t.sec * 1_000_000_000 + t.nsec
}

const VERTEX: &str = "#version 100\nattribute vec4 aFramePosition;\nuniform mat4 uTransformationMatrix;\nuniform mat4 uTexTransformationMatrix;\nvarying vec2 vTexSamplingCoord;\nvoid main() {\n  gl_Position = uTransformationMatrix * aFramePosition;\n  vec4 texturePosition = vec4(aFramePosition.x * 0.5 + 0.5,\n                              aFramePosition.y * 0.5 + 0.5, 0.0, 1.0);\n  vTexSamplingCoord = (uTexTransformationMatrix * texturePosition).xy;\n}\n";
const FRAGMENT: &str = "#version 100\nprecision PRECISION float;\nuniform sampler2D uTexSampler;\nvarying vec2 vTexSamplingCoord;\n\nvoid main() { gl_FragColor = texture2D(uTexSampler, vTexSamplingCoord); }\n";

/// android.graphics.Matrix (SkMatrix, f32) restricted to the 2x2 part Media3 uses here (no translation).
#[derive(Clone, Copy, Debug)]
struct M2 {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
} // x' = a x + b y, y' = c x + d y
impl M2 {
    fn id() -> Self {
        M2 {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
        }
    }
    fn scale(x: f32, y: f32) -> Self {
        M2 {
            a: x,
            b: 0.0,
            c: 0.0,
            d: y,
        }
    }
    /// SkMatrix::setRotate: sin/cos snapped to zero (exact at multiples of 90).
    fn rotate(deg: f32) -> Self {
        let r = (deg as f64).to_radians();
        let snap = |v: f64| {
            if v.abs() <= 1.0 / 4096.0 {
                0.0
            } else {
                v as f32
            }
        };
        let (s, c) = (snap(r.sin()), snap(r.cos()));
        M2 {
            a: c,
            b: -s,
            c: s,
            d: c,
        }
    }
    /// self then other (other * self).
    fn then(self, o: M2) -> M2 {
        M2 {
            a: o.a * self.a + o.b * self.c,
            b: o.a * self.b + o.b * self.d,
            c: o.c * self.a + o.d * self.c,
            d: o.c * self.b + o.d * self.d,
        }
    }
    fn map(self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x + self.b * y, self.c * x + self.d * y)
    }
}
/// ScaleAndRotateTransformation.configure (rotation only) + Presentation.createForWidthAndHeight(W, H, SCALE_TO_FIT),
/// composed as DefaultShaderProgram does (later transformations on the left). Returns the column-major mat4.
fn media3_matrix(w: u32, h: u32, rotation: u32, window: (u32, u32)) -> [f32; 16] {
    let (mut m, mut size) = (M2::id(), (w, h));
    if rotation != 0 {
        let a = w as f32 / h as f32;
        // adjusted = transformationMatrix(postRotate) .preScale(a,1) .postScale(1/a,1)
        let mut adj = M2::scale(a, 1.0)
            .then(M2::rotate(rotation as f32))
            .then(M2::scale(1.0 / a, 1.0));
        let (mut x0, mut x1, mut y0, mut y1) =
            (f32::MAX, f32::MIN_POSITIVE, f32::MAX, f32::MIN_POSITIVE);
        for (x, y) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let (px, py) = adj.map(x, y);
            x0 = x0.min(px);
            x1 = x1.max(px);
            y0 = y0.min(py);
            y1 = y1.max(py);
        }
        let (hw, hh) = ((x1 - x0) / 2.0, (y1 - y0) / 2.0);
        adj = adj.then(M2::scale(1.0 / hw, 1.0 / hh));
        size = (
            (w as f32 * hw).round() as u32,
            (h as f32 * hh).round() as u32,
        );
        m = m.then(adj);
    }
    let requested = window.0 as f32 / window.1 as f32;
    let input = size.0 as f32 / size.1 as f32;
    let fit = if requested > input {
        M2::scale(input / requested, 1.0)
    } else {
        M2::scale(1.0, requested / input)
    };
    m = m.then(fit);
    [
        m.a, m.c, 0.0, 0.0, m.b, m.d, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

struct Reference {
    program: u32,
    position: u32,
    matrix: i32,
    tex_matrix: i32,
    sampler: i32,
    presentation_time: unsafe extern "C" fn(*mut c_void, *mut c_void, i64) -> u32,
}
impl Reference {
    unsafe fn new(precision: &str) -> Self {
        let compile = |kind: u32, src: &str| {
            let s = glCreateShader(kind);
            let c = CString::new(src).unwrap();
            let p = c.as_ptr();
            glShaderSource(s, 1, &p, ptr::null());
            glCompileShader(s);
            let mut ok = 0;
            glGetShaderiv(s, 0x8B81, &mut ok);
            assert_ne!(ok, 0, "Media3 shader compile");
            s
        };
        let program = glCreateProgram();
        glAttachShader(program, compile(0x8B31, VERTEX));
        glAttachShader(
            program,
            compile(0x8B30, &FRAGMENT.replace("PRECISION", precision)),
        );
        glLinkProgram(program);
        let mut linked = 0;
        glGetProgramiv(program, 0x8B82, &mut linked);
        assert_ne!(linked, 0, "Media3 program link");
        let position = glGetAttribLocation(program, c"aFramePosition".as_ptr());
        assert!(position >= 0);
        let f = eglGetProcAddress(c"eglPresentationTimeANDROID".as_ptr());
        assert!(!f.is_null(), "eglPresentationTimeANDROID");
        clean("Media3 reference program");
        Reference {
            program,
            position: position as u32,
            matrix: glGetUniformLocation(program, c"uTransformationMatrix".as_ptr()),
            tex_matrix: glGetUniformLocation(program, c"uTexTransformationMatrix".as_ptr()),
            sampler: glGetUniformLocation(program, c"uTexSampler".as_ptr()),
            presentation_time: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, *mut c_void, i64) -> u32,
            >(f),
        }
    }
    /// FinalShaderProgramWrapper.renderFrameToOutputSurface: focus (viewport W x H), clear, draw, set time, swap.
    // Mirrors the Media3 render call it reproduces, which takes the same inputs.
    #[allow(clippy::too_many_arguments)]
    unsafe fn draw(
        &self,
        ctx: &Context,
        surface: *mut c_void,
        texture: u32,
        size: (u32, u32),
        rotation: u32,
        window: (u32, u32),
        desired: i64,
    ) {
        ctx.make_current(surface);
        glBindFramebuffer(0x8D40, 0);
        glBindVertexArray(0);
        glBindBuffer(0x8892, 0);
        for cap in [0x0BE2, 0x0C11, 0x0B71, 0x0B90] {
            glDisable(cap);
        }
        glColorMask(1, 1, 1, 1);
        glViewport(0, 0, window.0 as i32, window.1 as i32);
        glClearColor(0.0, 0.0, 0.0, 0.0);
        glClear(0x4000);
        glUseProgram(self.program);
        glActiveTexture(TEX0);
        glBindTexture(TEX, texture);
        glUniform1i(self.sampler, 0);
        let m = media3_matrix(size.0, size.1, rotation, window);
        let identity = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        glUniformMatrix4fv(self.matrix, 1, 0, m.as_ptr());
        glUniformMatrix4fv(self.tex_matrix, 1, 0, identity.as_ptr());
        // GlUtil.getNormalizedCoordinateBounds (NDC square), drawn as a triangle fan like GlProgram.
        let square = [
            -1.0f32, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0,
        ];
        glVertexAttribPointer(self.position, 4, 0x1406, 0, 0, square.as_ptr().cast());
        glEnableVertexAttribArray(self.position);
        glDrawArrays(6, 0, 4);
        glDisableVertexAttribArray(self.position);
        glUseProgram(0);
        clean("Media3 reference draw");
        (self.presentation_time)(ctx.display(), surface, desired);
        ctx.swap(surface);
        ctx.make_current(ptr::null_mut());
    }
}

struct Reader {
    reader: *mut c_void,
    window: *mut c_void,
}
impl Reader {
    unsafe fn new(w: u32, h: u32) -> Self {
        let mut reader = ptr::null_mut();
        assert_eq!(
            AImageReader_newWithUsage(w as i32, h as i32, 1, 3, 3, &mut reader),
            0,
            "AImageReader RGBA_8888 CPU_READ_OFTEN {w}x{h}"
        );
        let mut window = ptr::null_mut();
        assert_eq!(AImageReader_getWindow(reader, &mut window), 0);
        Reader { reader, window }
    }
    /// Next image as tight RGBA rows (row 0 = top), its size and timestamp; None after `wait`.
    unsafe fn take(&self, wait: Duration) -> Option<(Vec<u8>, (u32, u32), i64)> {
        let start = Instant::now();
        let mut image = ptr::null_mut();
        loop {
            let rc = AImageReader_acquireNextImage(self.reader, &mut image);
            if rc == 0 {
                break;
            }
            if start.elapsed() > wait {
                return None;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let (mut w, mut h, mut stride, mut ts, mut len, mut data) =
            (0, 0, 0, 0i64, 0, ptr::null_mut());
        AImage_getWidth(image, &mut w);
        AImage_getHeight(image, &mut h);
        AImage_getTimestamp(image, &mut ts);
        AImage_getPlaneRowStride(image, 0, &mut stride);
        AImage_getPlaneData(image, 0, &mut data, &mut len);
        let (w, h) = (w as usize, h as usize);
        let mut out = vec![0u8; w * h * 4];
        assert!(
            stride as usize >= w * 4 && len as usize >= stride as usize * (h - 1) + w * 4,
            "plane {len} bytes stride {stride} for {w}x{h}"
        );
        for y in 0..h {
            out[y * w * 4..(y + 1) * w * 4].copy_from_slice(std::slice::from_raw_parts(
                data.add(y * stride as usize),
                w * 4,
            ));
        }
        AImage_delete(image);
        Some((out, (w as u32, h as u32), ts))
    }
}
impl Drop for Reader {
    fn drop(&mut self) {
        unsafe { AImageReader_delete(self.reader) }
    }
}

fn fnv(p: &[u8]) -> u64 {
    p.iter().fold(0xcbf29ce484222325u64, |a, &b| {
        (a ^ b as u64).wrapping_mul(0x100000001b3)
    })
}
/// A swapchain image pre-rotated clockwise by `pre` back to logical orientation (`size` is the image size).
fn unrotate(img: &[u8], size: (u32, u32), pre: u32) -> (Vec<u8>, (u32, u32)) {
    if pre == 0 {
        return (img.to_vec(), size);
    }
    let (bw, bh) = (size.0 as usize, size.1 as usize);
    let (lw, lh) = if pre % 180 == 90 { (bh, bw) } else { (bw, bh) };
    let mut out = vec![0u8; img.len()];
    for ly in 0..lh {
        for lx in 0..lw {
            let (bx, by) = match pre {
                90 => (lh - 1 - ly, lx),
                180 => (lw - 1 - lx, lh - 1 - ly),
                _ => (ly, lw - 1 - lx),
            };
            out[(ly * lw + lx) * 4..][..4].copy_from_slice(&img[(by * bw + bx) * 4..][..4]);
        }
    }
    (out, (lw as u32, lh as u32))
}

#[derive(Default)]
struct Stats {
    frames: usize,
    identical_frames: usize,
    bytes: u64,
    same_bytes: u64,
    max: u8,
    hist: [u64; 4],
    coverage: u64,
    present_us: f64,
}
impl Stats {
    fn add(&mut self, vk: &[u8], gl: &[u8]) -> (u8, f64) {
        let mut max = 0u8;
        let mut same = 0u64;
        for (p, q) in vk
            .as_chunks::<4>()
            .0
            .iter()
            .zip(gl.as_chunks::<4>().0.iter())
        {
            let mut pmax = 0u8;
            for c in 0..4 {
                let d = p[c].abs_diff(q[c]);
                pmax = pmax.max(d);
                if d == 0 {
                    same += 1;
                }
            }
            self.hist[(pmax as usize).min(3)] += 1;
            max = max.max(pmax);
            if (p[3] == 0) != (q[3] == 0) {
                self.coverage += 1;
            }
        }
        self.frames += 1;
        self.identical_frames += usize::from(max == 0);
        self.bytes += vk.len() as u64;
        self.same_bytes += same;
        self.max = self.max.max(max);
        (max, same as f64 * 100.0 / vk.len() as f64)
    }
}

struct Case {
    label: &'static str,
    size: (u32, u32),
    rotation: u32,
    pre: u32,
    event: Event,
}
#[derive(Clone, Copy)]
enum Event {
    None,
    Reattach(i32),
    Rotate(i32, u32),
    Resize(i32, (u32, u32)),
    ResizeSame(i32, (u32, u32)),
}
fn cases() -> Vec<Case> {
    let c = |label, w, h, rotation, pre, event| Case {
        label,
        size: (w, h),
        rotation,
        pre,
        event,
    };
    vec![
        c("same", 1920, 1080, 0, 0, Event::None),
        c("up", 2560, 1440, 0, 0, Event::None),
        c("down", 1280, 720, 0, 0, Event::None),
        c("letterbox", 1440, 1080, 0, 0, Event::None),
        c("pillarbox", 2400, 1080, 0, 0, Event::None),
        c("rot90", 1080, 2400, 90, 0, Event::None),
        c("rot180", 1920, 1080, 180, 0, Event::None),
        c("rot270", 1080, 1920, 270, 0, Event::None),
        c("pre90", 1920, 1080, 0, 90, Event::None),
        c("pre270_rot90", 1080, 2400, 90, 270, Event::None),
        c("reattach", 1920, 1080, 0, 0, Event::Reattach(4)),
        c("rotate_switch", 1920, 1080, 0, 0, Event::Rotate(4, 180)),
        c("resize", 1920, 1080, 0, 0, Event::Resize(4, (1280, 720))),
        c(
            "resize_same",
            1920,
            1080,
            0,
            0,
            Event::ResizeSame(4, (1600, 900)),
        ),
    ]
}

// Probe entry point: the arguments are the parsed command line and the decoded clip.
#[allow(clippy::too_many_arguments)]
pub fn run(
    ctx: &Context,
    dir: &str,
    data: &[u8],
    pts: &[i64],
    w: usize,
    h: usize,
    src: f64,
    target: f64,
) {
    let precision =
        std::env::var("OWNPROBE_PRESENT_PRECISION").unwrap_or_else(|_| "mediump".into());
    let inputs = std::env::var("OWNPROBE_FRAMES")
        .ok()
        .map_or(6, |s| s.parse::<usize>().unwrap())
        .min(pts.len());
    let only = std::env::var("OWNPROBE_PRESENT_CASES").ok();
    let crop = std::env::var("OWNPROBE_PRESENT_CROP").ok();
    let out = super::artifact_dir();
    fs::create_dir_all(&out).unwrap();
    let reference = unsafe { Reference::new(&precision) };
    let len = w * h * 4;
    let mut csv = String::from("case,index,desired_ns,vk_timestamp_ns,gl_timestamp_ns,vk_fnv1a64,gl_fnv1a64,max_lsb,identical_bytes_pct\n");
    println!("present_reference precision={precision} inputs={inputs} engine_output={w}x{h}");
    for case in cases() {
        if only
            .as_ref()
            .is_some_and(|o| !o.split(',').any(|l| l == case.label))
        {
            continue;
        }
        unsafe {
            let input = texture(w, h, None);
            let output = texture(w, h, None);
            // Media3's output textures: GL_LINEAR, CLAMP_TO_EDGE (GlUtil.createTexture).
            glActiveTexture(TEX0);
            glBindTexture(TEX, output);
            for p in [0x2802, 0x2803] {
                glTexParameteri(TEX, p, 0x812F);
            }
            let mut e = Interpolator::new(dir, w, h, src, target).unwrap();
            assert!(e.enable_texture_path());
            assert!(e.adopt_output_textures());
            let (mut size, mut rotation) = (case.size, case.rotation);
            let ext = |s: (u32, u32), pre: u32| if pre % 180 == 90 { (s.1, s.0) } else { s };
            let mut vk_reader = Reader::new(ext(size, case.pre).0, ext(size, case.pre).1);
            let mut gl_reader = Reader::new(size.0, size.1);
            let mut gl_surface = ctx
                .window_surface(gl_reader.window)
                .expect("EGL window surface on the reference reader");
            if case.pre != 0 {
                std::env::set_var("SMOOTH_PRESENT_PRETRANSFORM", case.pre.to_string());
            }
            // Kept for the whole case: a pre-rotation the surface does not ask for makes every present
            // SUBOPTIMAL, and each recreation reads the variable again.
            let description = e.attach_window(vk_reader.window, size.0, size.1, rotation);
            println!(
                "present_attach case={} {}",
                case.label,
                description
                    .as_ref()
                    .map_or_else(|e| format!("ERROR {e}"), |d| d.clone())
            );
            if description.is_err() {
                ctx.destroy_surface(gl_surface);
                drop(e);
                std::env::remove_var("SMOOTH_PRESENT_PRETRANSFORM");
                continue;
            }
            let mut stats = Stats::default();
            let mut index = 0i32;
            let mut events = String::new();
            let mut emit = |e: &mut Interpolator,
                            index: i32,
                            size: &mut (u32, u32),
                            rotation: &mut u32,
                            vk_reader: &mut Reader,
                            gl_reader: &mut Reader,
                            gl_surface: &mut *mut c_void| {
                match case.event {
                    Event::Reattach(k) if k == index => {
                        let busy = ctx.window_surface(vk_reader.window);
                        if let Ok(s) = busy {
                            ctx.destroy_surface(s);
                        }
                        e.detach_window();
                        let r = e.present(index as i64, monotonic_ns() + 50_000_000);
                        let late = vk_reader.take(Duration::from_millis(200)).is_some();
                        let free = ctx.window_surface(vk_reader.window);
                        if let Ok(s) = free {
                            ctx.destroy_surface(s);
                        }
                        let again = e
                            .attach_window(vk_reader.window, size.0, size.1, *rotation)
                            .map(|_| ());
                        events.push_str(&format!(" reattach@{index}: egl_while_attached={} present_after_detach={r:?} image_after_detach={late} egl_after_detach={} reattach={again:?}",
                            busy.map_or_else(|e| format!("refused(0x{e:x})"), |_| "connected".into()), free.map_or_else(|e| format!("refused(0x{e:x})"), |_| "connected".into())));
                        return;
                    }
                    Event::Rotate(k, r) if k == index => {
                        *rotation = r;
                        let a = e.attach_window(vk_reader.window, size.0, size.1, r);
                        events.push_str(&format!(" rotate@{index}->{r}: {:?}", a.map(|_| ())));
                    }
                    Event::Resize(k, s) if k == index => {
                        *size = s;
                        let v = Reader::new(s.0, s.1);
                        let g = Reader::new(s.0, s.1);
                        let a = e.attach_window(v.window, s.0, s.1, *rotation);
                        ctx.destroy_surface(*gl_surface);
                        *gl_reader = g;
                        *gl_surface = ctx.window_surface(gl_reader.window).unwrap();
                        *vk_reader = v;
                        events.push_str(&format!(
                            " resize@{index}->{}x{} new window: {:?}",
                            s.0,
                            s.1,
                            a.map(|_| ())
                        ));
                    }
                    Event::ResizeSame(k, s) if k == index => {
                        *size = s;
                        let g = Reader::new(s.0, s.1);
                        let a = e.attach_window(vk_reader.window, s.0, s.1, *rotation);
                        ctx.destroy_surface(*gl_surface);
                        *gl_reader = g;
                        *gl_surface = ctx.window_surface(gl_reader.window).unwrap();
                        events.push_str(&format!(
                            " resize_same@{index}->{}x{} same window: {:?}",
                            s.0,
                            s.1,
                            a.map(|_| ())
                        ));
                    }
                    _ => {}
                }
                let desired = monotonic_ns() + 50_000_000;
                let t = Instant::now();
                let r = e.present(index as i64, desired);
                stats.present_us += t.elapsed().as_secs_f64() * 1e6;
                if r != Ok(Presented::Queued) {
                    events.push_str(&format!(" present@{index}={r:?}"));
                }
                reference.draw(
                    ctx,
                    *gl_surface,
                    output,
                    (w as u32, h as u32),
                    *rotation,
                    *size,
                    desired,
                );
                let vk = vk_reader.take(Duration::from_secs(2));
                let gl = gl_reader.take(Duration::from_secs(2));
                let (Some((vk, vs, vts)), Some((gl, gs, gts))) = (vk, gl) else {
                    events.push_str(&format!(" missing_image@{index}"));
                    return;
                };
                let (vk, vs) = unrotate(&vk, vs, case.pre);
                if vs != gs {
                    events.push_str(&format!(" size_mismatch@{index} vk={vs:?} gl={gs:?}"));
                    return;
                }
                let (max, same) = stats.add(&vk, &gl);
                if index == 0 && size.0 as usize == w && size.1 as usize == h && *rotation == 0 {
                    // 1:1 at texel centres: the presented image must be the output itself, rows flipped (GL order -> top row first).
                    let tex = read_texture(output, w, h);
                    let flipped: Vec<u8> =
                        tex.chunks_exact(w * 4).rev().flatten().copied().collect();
                    events.push_str(&format!(
                        " exact_copy_vk={} exact_copy_gl={}",
                        flipped == vk,
                        flipped == gl
                    ));
                }
                if let Some(c) = &crop {
                    let f: Vec<&str> = c.split(',').collect();
                    if f[0] == case.label && f[1].parse::<i32>().unwrap() == index {
                        let n: Vec<usize> = f[2..6].iter().map(|v| v.parse().unwrap()).collect();
                        let sw = gs.0 as usize;
                        for (name, img) in [("vk", &vk), ("gl", &gl)] {
                            let bytes: Vec<u8> = (n[1]..n[1] + n[3])
                                .flat_map(|y| {
                                    img[(y * sw + n[0]) * 4..(y * sw + n[0] + n[2]) * 4].to_vec()
                                })
                                .collect();
                            fs::write(
                                out.join(format!(
                                    "crop-{}-{index}-{name}-{}x{}.rgba",
                                    case.label, n[2], n[3]
                                )),
                                bytes,
                            )
                            .unwrap();
                        }
                    }
                }
                csv.push_str(&format!(
                    "{},{index},{desired},{vts},{gts},{:016x},{:016x},{max},{same:.4}\n",
                    case.label,
                    fnv(&vk),
                    fnv(&gl)
                ));
            };
            for (frame, &timestamp) in data.chunks_exact(len).take(inputs).zip(pts) {
                upload(input, frame, w, h);
                e.queue_texture(input, timestamp).unwrap();
                while e.render_texture(index, output).unwrap() {
                    glFinish();
                    emit(
                        &mut e,
                        index,
                        &mut size,
                        &mut rotation,
                        &mut vk_reader,
                        &mut gl_reader,
                        &mut gl_surface,
                    );
                    index += 1;
                }
            }
            e.end();
            while e.render_texture(index, output).unwrap() {
                glFinish();
                emit(
                    &mut e,
                    index,
                    &mut size,
                    &mut rotation,
                    &mut vk_reader,
                    &mut gl_reader,
                    &mut gl_surface,
                );
                index += 1;
            }
            e.detach_window();
            ctx.destroy_surface(gl_surface);
            drop(e);
            clean("present case drop");
            std::env::remove_var("SMOOTH_PRESENT_PRETRANSFORM");
            let n = stats.frames.max(1) as f64;
            println!("present_case case={} window={}x{} rotation={} pre={} outputs={index} compared={} identical_frames={} max_lsb={} identical_bytes_pct={:.4} pixels_by_max_diff[0,1,2,>2]={:?} coverage_mismatch_px={} present_mean_us={:.0}{events}",
                case.label, case.size.0, case.size.1, case.rotation, case.pre, stats.frames, stats.identical_frames, stats.max, stats.same_bytes as f64 * 100.0 / stats.bytes.max(1) as f64, stats.hist, stats.coverage, stats.present_us / n);
        }
    }
    fs::write(out.join("present.csv"), csv).unwrap();
    println!("present_done directory={}", Path::new(&out).display());
}
