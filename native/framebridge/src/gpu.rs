//! GLES fragment-shader colour bridge between RGBA8 textures and 8-bit YUV 4:2:0.
//!
//! The shader arithmetic reproduces `color.rs` bit for bit. Bytes are rebuilt
//! as `floor(unorm * 255 + 0.5)`, and every intermediate after that is an
//! integer-valued highp float below 2^24. The `>> 14` and `>> 8` shifts become
//! multiplications by 2^-14 and 2^-8 followed by `floor`, which is exact.
//!
//! * [`GpuConverter::read_nv12`] packs four NV12 bytes per RGBA8 fragment and
//!   reads them with `glReadPixels`. Rows stay in raw GL (bottom-up) order,
//!   the same as the CPU path, so no flip is added.
//!
//! Every GL call requires the context that was current when the converter was
//! built. The type is `!Send`. All bound state the converter touches is
//! captured by a [`StateGuard`] and restored when it drops, including on error
//! paths.

use std::ffi::{c_char, c_void, CStr};
use std::marker::PhantomData;
use std::ptr;

/// Texture units used by the shaders (decode samples Y, U, V on 0, 1, 2).
const UNITS: usize = 4;

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
const VERTEX_SHADER: &str = "\
attribute vec2 a_position;
void main() {
    gl_Position = vec4(a_position, 0.0, 1.0);
}
";

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
const ENCODE_SHADER: &str = "\
precision highp float;
uniform sampler2D u_source;
uniform vec2 u_texel;
uniform float u_luma_rows;

vec3 rgb_at(vec2 p) {
    return floor(texture2D(u_source, (p + 0.5) * u_texel).rgb * 255.0 + 0.5);
}

float luma(vec2 p) {
    vec3 c = rgb_at(p);
    float y = 16.0 + floor((2991.0 * c.r + 10064.0 * c.g + 1016.0 * c.b + 8192.0) * 0.00006103515625);
    return clamp(y, 16.0, 235.0);
}

// (U, V) of the 2x2 block whose lowest-addressed texel is p.
vec2 chroma(vec2 p) {
    vec3 sum = rgb_at(p) + rgb_at(p + vec2(1.0, 0.0)) + rgb_at(p + vec2(0.0, 1.0)) + rgb_at(p + vec2(1.0, 1.0));
    vec3 c = floor((sum + 2.0) * 0.25);
    float u = 128.0 + floor((-1649.0 * c.r - 5547.0 * c.g + 7196.0 * c.b + 8192.0) * 0.00006103515625);
    float v = 128.0 + floor((7196.0 * c.r - 6536.0 * c.g - 660.0 * c.b + 8192.0) * 0.00006103515625);
    return clamp(vec2(u, v), 16.0, 240.0);
}

void main() {
    vec2 f = floor(gl_FragCoord.xy);
    vec4 bytes;
    if (f.y < u_luma_rows) {
        vec2 p = vec2(f.x * 4.0, f.y);
        bytes = vec4(luma(p), luma(p + vec2(1.0, 0.0)), luma(p + vec2(2.0, 0.0)), luma(p + vec2(3.0, 0.0)));
    } else {
        // Chroma pairs 2x and 2x+1 of chroma row (y - rows): source x = 4x and 4x + 2.
        vec2 p = vec2(f.x * 4.0, (f.y - u_luma_rows) * 2.0);
        bytes = vec4(chroma(p), chroma(p + vec2(2.0, 0.0)));
    }
    gl_FragColor = bytes / 255.0;
}
";

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
const DECODE_SHADER: &str = "\
precision highp float;
uniform sampler2D u_y;
uniform sampler2D u_u;
uniform sampler2D u_v;
uniform vec2 u_luma_texel;
uniform vec2 u_chroma_texel;

float byte_at(sampler2D plane, vec2 p, vec2 texel) {
    return floor(texture2D(plane, (p + 0.5) * texel).r * 255.0 + 0.5);
}

void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec2 cp = floor(p * 0.5);
    float c = byte_at(u_y, p, u_luma_texel) - 16.0;
    float u = byte_at(u_u, cp, u_chroma_texel) - 128.0;
    float v = byte_at(u_v, cp, u_chroma_texel) - 128.0;
    vec3 sums = vec3(298.0 * c + 459.0 * v, 298.0 * c - 55.0 * u - 136.0 * v, 298.0 * c + 541.0 * u);
    vec3 rgb = clamp(floor((sums + 128.0) * 0.00390625), 0.0, 255.0);
    gl_FragColor = vec4(rgb / 255.0, 1.0);
}
";

/// One oversized triangle covering the whole viewport (no diagonal seam).
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
const TRIANGLE: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];

/// Converts RGBA8 textures to NV12 bytes and I420 planes to RGBA8 textures.
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
pub struct GpuConverter {
    width: usize,
    height: usize,
    es3: bool,
    encode_program: u32,
    decode_program: u32,
    vbo: u32,
    vao: u32,
    packed_fbo: u32,
    output_fbo: u32,
    packed_texture: u32,
    plane_textures: [u32; UNITS],
    readback: Vec<u8>,
    scratch: Vec<u8>,
    _gl_thread: PhantomData<*const ()>,
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
impl GpuConverter {
    /// Builds programs and buffers in the current GLES 2/3 context.
    ///
    /// `width` must be a positive multiple of 4 and `height` positive and even.
    /// Fails cleanly if there is no current context, if the sizes exceed
    /// `GL_MAX_TEXTURE_SIZE` (packed height `height * 3 / 2` included), or if
    /// fragment highp float has fewer than 23 bits of precision.
    pub fn new(width: usize, height: usize) -> Result<Self, String> {
        let major = gles_major_version()?;
        if major < 2 {
            return Err(format!("GLES {major} context; GLES 2 or newer required"));
        }
        check_pending("GpuConverter::new")?;
        if width == 0 || height == 0 || !width.is_multiple_of(4) || !height.is_multiple_of(2) {
            return Err(format!(
                "unsupported size {width}x{height}: width must be a positive multiple of 4, height positive and even"
            ));
        }
        let packed_height = height
            .checked_add(height / 2)
            .ok_or("packed height overflows usize")?;
        let readback_len = width
            .checked_mul(packed_height)
            .ok_or("NV12 size overflows usize")?;
        let max = get_int(gl::MAX_TEXTURE_SIZE);
        check("query GL_MAX_TEXTURE_SIZE")?;
        let max = usize::try_from(max).unwrap_or(0);
        if width > max || packed_height > max {
            return Err(format!(
                "{width}x{height} (packed height {packed_height}) exceeds GL_MAX_TEXTURE_SIZE {max}"
            ));
        }
        require_fragment_highp()?;

        let mut this = Self {
            width,
            height,
            es3: major >= 3,
            encode_program: 0,
            decode_program: 0,
            vbo: 0,
            vao: 0,
            packed_fbo: 0,
            output_fbo: 0,
            packed_texture: 0,
            plane_textures: [0; UNITS],
            readback: vec![0; readback_len],
            scratch: Vec::new(),
            _gl_thread: PhantomData,
        };
        // Declared after `this`, so on error the state is restored before
        // `this` drops and deletes whatever was created so far.
        let guard = StateGuard::enter(this.es3);
        this.create_objects()?;
        drop(guard);
        Ok(this)
    }

    /// Converts `input_texture` (GL_TEXTURE_2D, RGBA8, `width x height`) to NV12.
    ///
    /// Returns `width * height` Y bytes followed by `width * height / 2`
    /// interleaved UV bytes. Rows are in raw `glReadPixels` (bottom-up) order.
    /// The input texture's filter and wrap modes are switched to
    /// NEAREST/CLAMP_TO_EDGE for the draw and then restored.
    pub fn read_nv12(&mut self, input_texture: u32) -> Result<&[u8], String> {
        check_pending("read_nv12")?;
        // SAFETY: plain query on the current context.
        if input_texture == 0 || unsafe { gl::glIsTexture(input_texture) } == 0 {
            return Err(format!("read_nv12: {input_texture} is not a texture"));
        }
        let packed_width = (self.width / 4) as i32;
        let packed_height = (self.height + self.height / 2) as i32;
        {
            let mut guard = StateGuard::enter(self.es3);
            guard.sample_nearest(input_texture);
            check("read_nv12: bind input texture")?;
            self.draw(
                self.encode_program,
                self.packed_fbo,
                packed_width,
                packed_height,
            );
            check("read_nv12: draw packed NV12")?;
            prepare_pack(self.es3);
            // SAFETY: readback holds exactly packed_width * 4 * packed_height
            // bytes. PACK_ALIGNMENT is 4, there is no row length or skip, and
            // no pack buffer is bound.
            unsafe {
                gl::glReadPixels(
                    0,
                    0,
                    packed_width,
                    packed_height,
                    gl::RGBA,
                    gl::UNSIGNED_BYTE,
                    self.readback.as_mut_ptr().cast(),
                );
            }
            check("read_nv12: glReadPixels")?;
        }
        Ok(&self.readback)
    }

    /// Decodes I420 planes into `output_texture` (GL_TEXTURE_2D, RGBA8,
    /// `width x height`, level 0) using the exact `color.rs` arithmetic.
    ///
    /// Each plane needs `stride >= active width` and at least
    /// `stride * (rows - 1) + active width` bytes. Padded planes are first
    /// copied into a reused scratch buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_i420(
        &mut self,
        y: &[u8],
        y_stride: usize,
        u: &[u8],
        u_stride: usize,
        v: &[u8],
        v_stride: usize,
        output_texture: u32,
    ) -> Result<(), String> {
        let (w, h) = (self.width, self.height);
        let (cw, ch) = (w / 2, h / 2);
        check_plane("Y", y, y_stride, w, h)?;
        check_plane("U", u, u_stride, cw, ch)?;
        check_plane("V", v, v_stride, cw, ch)?;
        check_pending("draw_i420")?;
        // SAFETY: plain query on the current context.
        if output_texture == 0 || unsafe { gl::glIsTexture(output_texture) } == 0 {
            return Err(format!("draw_i420: {output_texture} is not a texture"));
        }

        let _guard = StateGuard::enter(self.es3);
        prepare_unpack(self.es3);
        let planes = [
            (y, y_stride, w, h),
            (u, u_stride, cw, ch),
            (v, v_stride, cw, ch),
        ];
        for (unit, &(data, stride, pw, ph)) in planes.iter().enumerate() {
            let pixels = tight_rows(&mut self.scratch, w * h, data, stride, pw, ph);
            // SAFETY: `pixels` holds at least pw * ph tightly packed bytes
            // (UNPACK_ALIGNMENT 1, no row length or skip, no unpack buffer).
            // It stays borrowed until glTexSubImage2D returns, and GL copies
            // client memory before returning.
            unsafe {
                gl::glActiveTexture(gl::TEXTURE0 + unit as u32);
                gl::glBindTexture(gl::TEXTURE_2D, self.plane_textures[unit]);
                gl::glTexSubImage2D(
                    gl::TEXTURE_2D,
                    0,
                    0,
                    0,
                    pw as i32,
                    ph as i32,
                    gl::LUMINANCE,
                    gl::UNSIGNED_BYTE,
                    pixels.as_ptr().cast(),
                );
            }
        }
        check("draw_i420: upload planes")?;

        // SAFETY: own framebuffer; attachment validity is checked below.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.output_fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                output_texture,
                0,
            );
        }
        let result = self.render_output();
        // Detach so the FBO does not keep the caller's texture alive. draw()
        // left output_fbo bound, so this targets it.
        // SAFETY: own framebuffer is bound.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.output_fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                0,
                0,
            );
        }
        result?;
        check("draw_i420: detach output texture")
    }

    fn render_output(&self) -> Result<(), String> {
        check("draw_i420: attach output texture")?;
        // SAFETY: plain query on the bound framebuffer.
        let status = unsafe { gl::glCheckFramebufferStatus(gl::FRAMEBUFFER) };
        if status != gl::FRAMEBUFFER_COMPLETE {
            return Err(format!(
                "draw_i420: output framebuffer incomplete (status 0x{status:04X}); output must be an RGBA8 {}x{} texture",
                self.width, self.height
            ));
        }
        self.draw(
            self.decode_program,
            self.output_fbo,
            self.width as i32,
            self.height as i32,
        );
        check("draw_i420: draw output")
    }

    /// Draws the full-viewport triangle with `program` into `fbo`. Must run
    /// inside a [`StateGuard`].
    fn draw(&self, program: u32, fbo: u32, width: i32, height: i32) {
        // SAFETY: own objects; the vertex source is the own VBO (or VAO on ES3).
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, fbo);
            gl::glViewport(0, 0, width, height);
            for &cap in caps(self.es3) {
                gl::glDisable(cap);
            }
            gl::glColorMask(1, 1, 1, 1);
            gl::glUseProgram(program);
            if self.es3 {
                gl::glBindVertexArray(self.vao);
            } else {
                gl::glBindBuffer(gl::ARRAY_BUFFER, self.vbo);
                gl::glVertexAttribPointer(0, 2, gl::FLOAT, 0, 0, ptr::null());
                gl::glEnableVertexAttribArray(0);
            }
            gl::glDrawArrays(gl::TRIANGLES, 0, 3);
        }
    }

    fn create_objects(&mut self) -> Result<(), String> {
        let (w, h) = (self.width as f32, self.height as f32);
        self.encode_program = link_program(ENCODE_SHADER, "encode")?;
        self.decode_program = link_program(DECODE_SHADER, "decode")?;
        let source = uniform(self.encode_program, c"u_source")?;
        let texel = uniform(self.encode_program, c"u_texel")?;
        let luma_rows = uniform(self.encode_program, c"u_luma_rows")?;
        let planes = [
            uniform(self.decode_program, c"u_y")?,
            uniform(self.decode_program, c"u_u")?,
            uniform(self.decode_program, c"u_v")?,
        ];
        let luma_texel = uniform(self.decode_program, c"u_luma_texel")?;
        let chroma_texel = uniform(self.decode_program, c"u_chroma_texel")?;

        // SAFETY: own programs and freshly generated names. Every pointer
        // passed is valid for the stated size. The state guard in `new`
        // restores every binding changed here.
        unsafe {
            gl::glUseProgram(self.encode_program);
            gl::glUniform1i(source, 0);
            gl::glUniform2f(texel, 1.0 / w, 1.0 / h);
            gl::glUniform1f(luma_rows, h);
            gl::glUseProgram(self.decode_program);
            for (unit, &location) in planes.iter().enumerate() {
                gl::glUniform1i(location, unit as i32);
            }
            gl::glUniform2f(luma_texel, 1.0 / w, 1.0 / h);
            gl::glUniform2f(chroma_texel, 2.0 / w, 2.0 / h);
            check("set uniforms")?;

            gl::glGenBuffers(1, &mut self.vbo);
            gl::glBindBuffer(gl::ARRAY_BUFFER, self.vbo);
            gl::glBufferData(
                gl::ARRAY_BUFFER,
                std::mem::size_of_val(&TRIANGLE) as isize,
                TRIANGLE.as_ptr().cast(),
                gl::STATIC_DRAW,
            );
            if self.es3 {
                gl::glGenVertexArrays(1, &mut self.vao);
                gl::glBindVertexArray(self.vao);
                gl::glVertexAttribPointer(0, 2, gl::FLOAT, 0, 0, ptr::null());
                gl::glEnableVertexAttribArray(0);
            }
            check("create vertex buffer")?;

            prepare_unpack(self.es3);
            gl::glActiveTexture(gl::TEXTURE0);
            let (pw, ph) = (
                self.width as i32 / 4,
                (self.height + self.height / 2) as i32,
            );
            self.packed_texture = new_texture(gl::RGBA, pw, ph);
            let (yw, yh) = (self.width as i32, self.height as i32);
            self.plane_textures[0] = new_texture(gl::LUMINANCE, yw, yh);
            self.plane_textures[1] = new_texture(gl::LUMINANCE, yw / 2, yh / 2);
            self.plane_textures[2] = new_texture(gl::LUMINANCE, yw / 2, yh / 2);
            check("create textures")?;

            gl::glGenFramebuffers(1, &mut self.packed_fbo);
            gl::glGenFramebuffers(1, &mut self.output_fbo);
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.packed_fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                self.packed_texture,
                0,
            );
            check("create packed framebuffer")?;
            let status = gl::glCheckFramebufferStatus(gl::FRAMEBUFFER);
            if status != gl::FRAMEBUFFER_COMPLETE {
                return Err(format!(
                    "packed NV12 framebuffer incomplete (status 0x{status:04X})"
                ));
            }
        }
        Ok(())
    }
}

impl Drop for GpuConverter {
    fn drop(&mut self) {
        // SAFETY: deleting own names on the constructing context. Deleting
        // name 0 is ignored by GL. None of these objects are still bound,
        // because every operation restores the caller's bindings.
        unsafe {
            gl::glDeleteFramebuffers(1, &self.packed_fbo);
            gl::glDeleteFramebuffers(1, &self.output_fbo);
            gl::glDeleteTextures(1, &self.packed_texture);
            gl::glDeleteTextures(UNITS as i32, self.plane_textures.as_ptr());
            if self.vao != 0 {
                gl::glDeleteVertexArrays(1, &self.vao);
            }
            gl::glDeleteBuffers(1, &self.vbo);
            gl::glDeleteProgram(self.encode_program);
            gl::glDeleteProgram(self.decode_program);
        }
    }
}

/// Snapshot of the GL state the converter may change, restored on drop.
///
/// On ES3, `enter` also unbinds sampler objects from units 0..3 so they
/// cannot override the NEAREST texture parameters.
pub(crate) struct StateGuard {
    es3: bool,
    draw_framebuffer: i32,
    read_framebuffer: i32,
    viewport: [i32; 4],
    program: i32,
    active_texture: i32,
    textures: [i32; UNITS],
    samplers: [i32; UNITS],
    array_buffer: i32,
    vertex_array: i32,
    attr0: Option<Attr0>,
    caps: [bool; CAPS.len()],
    color_mask: [u8; 4],
    pixel_store: [i32; PIXEL_STORE.len()],
    pack_buffer: i32,
    unpack_buffer: i32,
    /// Input texture and its original MIN/MAG filter and WRAP_S/T.
    input: Option<(u32, [i32; 4])>,
}

const CAPS: [u32; 7] = [
    gl::BLEND,
    gl::DEPTH_TEST,
    gl::STENCIL_TEST,
    gl::SCISSOR_TEST,
    gl::CULL_FACE,
    gl::DITHER,
    gl::RASTERIZER_DISCARD, // ES3 only
];

const PIXEL_STORE: [u32; 8] = [
    gl::PACK_ALIGNMENT,
    gl::UNPACK_ALIGNMENT,
    // ES3 only:
    gl::PACK_ROW_LENGTH,
    gl::PACK_SKIP_ROWS,
    gl::PACK_SKIP_PIXELS,
    gl::UNPACK_ROW_LENGTH,
    gl::UNPACK_SKIP_ROWS,
    gl::UNPACK_SKIP_PIXELS,
];

const INPUT_PARAMS: [(u32, i32); 4] = [
    (gl::TEXTURE_MIN_FILTER, gl::NEAREST),
    (gl::TEXTURE_MAG_FILTER, gl::NEAREST),
    (gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE),
    (gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE),
];

fn caps(es3: bool) -> &'static [u32] {
    if es3 {
        &CAPS[..]
    } else {
        &CAPS[..6]
    }
}

fn pixel_store(es3: bool) -> &'static [u32] {
    if es3 {
        &PIXEL_STORE[..]
    } else {
        &PIXEL_STORE[..2]
    }
}

impl StateGuard {
    pub(crate) fn enter(es3: bool) -> Self {
        let mut s = StateGuard {
            es3,
            draw_framebuffer: get_int(gl::FRAMEBUFFER_BINDING),
            read_framebuffer: if es3 {
                get_int(gl::READ_FRAMEBUFFER_BINDING)
            } else {
                0
            },
            viewport: [0; 4],
            program: get_int(gl::CURRENT_PROGRAM),
            active_texture: get_int(gl::ACTIVE_TEXTURE),
            textures: [0; UNITS],
            samplers: [0; UNITS],
            array_buffer: get_int(gl::ARRAY_BUFFER_BINDING),
            vertex_array: if es3 {
                get_int(gl::VERTEX_ARRAY_BINDING)
            } else {
                0
            },
            attr0: if es3 { None } else { Some(Attr0::capture()) },
            caps: [false; CAPS.len()],
            color_mask: [1; 4],
            pixel_store: [0; PIXEL_STORE.len()],
            pack_buffer: if es3 {
                get_int(gl::PIXEL_PACK_BUFFER_BINDING)
            } else {
                0
            },
            unpack_buffer: if es3 {
                get_int(gl::PIXEL_UNPACK_BUFFER_BINDING)
            } else {
                0
            },
            input: None,
        };
        // SAFETY: queries into correctly sized local arrays; sampler unbinding
        // is undone in drop.
        unsafe {
            gl::glGetIntegerv(gl::VIEWPORT, s.viewport.as_mut_ptr());
            gl::glGetBooleanv(gl::COLOR_WRITEMASK, s.color_mask.as_mut_ptr());
            for unit in 0..UNITS {
                gl::glActiveTexture(gl::TEXTURE0 + unit as u32);
                s.textures[unit] = get_int(gl::TEXTURE_BINDING_2D);
                if es3 {
                    s.samplers[unit] = get_int(gl::SAMPLER_BINDING);
                    gl::glBindSampler(unit as u32, 0);
                }
            }
            for (i, &cap) in caps(es3).iter().enumerate() {
                s.caps[i] = gl::glIsEnabled(cap) != 0;
            }
        }
        for (i, &name) in pixel_store(es3).iter().enumerate() {
            s.pixel_store[i] = get_int(name);
        }
        s
    }

    /// Binds `texture` on unit 0 with NEAREST filtering and CLAMP_TO_EDGE,
    /// remembering original parameters for restore.
    #[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
    fn sample_nearest(&mut self, texture: u32) {
        let mut saved = [0; 4];
        // SAFETY: `texture` was checked with glIsTexture; params are restored in drop.
        unsafe {
            gl::glActiveTexture(gl::TEXTURE0);
            gl::glBindTexture(gl::TEXTURE_2D, texture);
            for (slot, &(name, want)) in saved.iter_mut().zip(&INPUT_PARAMS) {
                gl::glGetTexParameteriv(gl::TEXTURE_2D, name, slot);
                if *slot != want {
                    gl::glTexParameteri(gl::TEXTURE_2D, name, want);
                }
            }
        }
        self.input = Some((texture, saved));
    }
}

impl Drop for StateGuard {
    fn drop(&mut self) {
        // SAFETY: re-applies values queried from this context in `enter`.
        unsafe {
            if let Some((texture, saved)) = self.input {
                gl::glActiveTexture(gl::TEXTURE0);
                gl::glBindTexture(gl::TEXTURE_2D, texture);
                for (&old, &(name, want)) in saved.iter().zip(&INPUT_PARAMS) {
                    if old != want {
                        gl::glTexParameteri(gl::TEXTURE_2D, name, old);
                    }
                }
            }
            for unit in 0..UNITS {
                gl::glActiveTexture(gl::TEXTURE0 + unit as u32);
                gl::glBindTexture(gl::TEXTURE_2D, self.textures[unit] as u32);
                if self.es3 {
                    gl::glBindSampler(unit as u32, self.samplers[unit] as u32);
                }
            }
            gl::glActiveTexture(self.active_texture as u32);
            gl::glUseProgram(self.program as u32);
            if self.es3 {
                gl::glBindFramebuffer(gl::READ_FRAMEBUFFER, self.read_framebuffer as u32);
                gl::glBindFramebuffer(gl::DRAW_FRAMEBUFFER, self.draw_framebuffer as u32);
            } else {
                gl::glBindFramebuffer(gl::FRAMEBUFFER, self.draw_framebuffer as u32);
            }
            let [x, y, w, h] = self.viewport;
            gl::glViewport(x, y, w, h);
            if self.es3 {
                gl::glBindVertexArray(self.vertex_array as u32);
            }
            if let Some(attr0) = &self.attr0 {
                attr0.restore();
            }
            gl::glBindBuffer(gl::ARRAY_BUFFER, self.array_buffer as u32);
            for (i, &cap) in caps(self.es3).iter().enumerate() {
                if self.caps[i] {
                    gl::glEnable(cap);
                }
            }
            let [r, g, b, a] = self.color_mask;
            gl::glColorMask(r, g, b, a);
            for (i, &name) in pixel_store(self.es3).iter().enumerate() {
                gl::glPixelStorei(name, self.pixel_store[i]);
            }
            if self.es3 {
                gl::glBindBuffer(gl::PIXEL_PACK_BUFFER, self.pack_buffer as u32);
                gl::glBindBuffer(gl::PIXEL_UNPACK_BUFFER, self.unpack_buffer as u32);
            }
        }
    }
}

/// ES2 vertex attribute 0 array state (ES3 uses an own VAO instead).
struct Attr0 {
    enabled: i32,
    size: i32,
    kind: i32,
    normalized: i32,
    stride: i32,
    buffer: i32,
    pointer: *mut c_void,
}

impl Attr0 {
    fn capture() -> Self {
        let get = |name| {
            let mut v = 0;
            // SAFETY: single-int query of attribute 0.
            unsafe { gl::glGetVertexAttribiv(0, name, &mut v) };
            v
        };
        let mut pointer = ptr::null_mut();
        // SAFETY: writes one pointer.
        unsafe { gl::glGetVertexAttribPointerv(0, gl::VERTEX_ATTRIB_ARRAY_POINTER, &mut pointer) };
        Attr0 {
            enabled: get(gl::VERTEX_ATTRIB_ARRAY_ENABLED),
            size: get(gl::VERTEX_ATTRIB_ARRAY_SIZE),
            kind: get(gl::VERTEX_ATTRIB_ARRAY_TYPE),
            normalized: get(gl::VERTEX_ATTRIB_ARRAY_NORMALIZED),
            stride: get(gl::VERTEX_ATTRIB_ARRAY_STRIDE),
            buffer: get(gl::VERTEX_ATTRIB_ARRAY_BUFFER_BINDING),
            pointer,
        }
    }

    /// Restores attribute 0 and leaves its buffer bound to ARRAY_BUFFER (the
    /// caller then restores ARRAY_BUFFER).
    fn restore(&self) {
        // SAFETY: re-applies the queried pointer/format; nothing is dereferenced here.
        unsafe {
            gl::glBindBuffer(gl::ARRAY_BUFFER, self.buffer as u32);
            gl::glVertexAttribPointer(
                0,
                self.size,
                self.kind as u32,
                (self.normalized != 0) as u8,
                self.stride,
                self.pointer,
            );
            if self.enabled != 0 {
                gl::glEnableVertexAttribArray(0);
            } else {
                gl::glDisableVertexAttribArray(0);
            }
        }
    }
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn gles_major_version() -> Result<u32, String> {
    // SAFETY: glGetString returns null or a static NUL-terminated string.
    let version = unsafe { gl::glGetString(gl::VERSION) };
    if version.is_null() {
        return Err("glGetString(GL_VERSION) returned null: no current GLES context".into());
    }
    // SAFETY: non-null result is NUL-terminated and owned by the driver.
    let version = unsafe { CStr::from_ptr(version.cast()) }.to_string_lossy();
    version
        .strip_prefix("OpenGL ES ")
        .and_then(|rest| rest.split('.').next())
        .and_then(|major| major.trim().parse().ok())
        .ok_or_else(|| format!("unrecognised GL_VERSION {version:?}"))
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn require_fragment_highp() -> Result<(), String> {
    let (mut range, mut precision) = ([0i32; 2], 0i32);
    // SAFETY: writes two range ints and one precision int.
    unsafe {
        gl::glGetShaderPrecisionFormat(
            gl::FRAGMENT_SHADER,
            gl::HIGH_FLOAT,
            range.as_mut_ptr(),
            &mut precision,
        );
    }
    check("query fragment highp precision")?;
    if precision < 23 || range[1] < 24 {
        return Err(format!(
            "fragment highp float insufficient (precision {precision} bits, range {range:?}); need 23 bits"
        ));
    }
    Ok(())
}

fn get_int(name: u32) -> i32 {
    let mut value = 0;
    // SAFETY: every name queried here returns a single integer.
    unsafe { gl::glGetIntegerv(name, &mut value) };
    value
}

/// Reports one error flag raised by this module's own `stage`.
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn check(stage: &str) -> Result<(), String> {
    // SAFETY: plain query.
    match unsafe { gl::glGetError() } {
        gl::NO_ERROR => Ok(()),
        e => Err(format!("{stage}: GL error 0x{e:04X}")),
    }
}

/// Refuses to run on top of an error flag raised before this call, so
/// that error is not attributed to the converter. The queried flag is consumed and reported.
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn check_pending(op: &str) -> Result<(), String> {
    // SAFETY: plain query.
    match unsafe { gl::glGetError() } {
        gl::NO_ERROR => Ok(()),
        e => Err(format!("GL error 0x{e:04X} already pending before {op}")),
    }
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn check_plane(
    name: &str,
    data: &[u8],
    stride: usize,
    active: usize,
    rows: usize,
) -> Result<(), String> {
    if stride < active {
        return Err(format!(
            "{name} stride {stride} below active width {active}"
        ));
    }
    let need = stride
        .checked_mul(rows - 1)
        .and_then(|n| n.checked_add(active))
        .ok_or_else(|| format!("{name} plane size overflows usize"))?;
    if data.len() < need {
        return Err(format!(
            "{name} plane has {} bytes, needs {need}",
            data.len()
        ));
    }
    Ok(())
}

/// Returns `rows` tight rows of `active` bytes: `data` itself when already
/// tight, otherwise a copy in `scratch` (grown once to `capacity`).
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn tight_rows<'a>(
    scratch: &'a mut Vec<u8>,
    capacity: usize,
    data: &'a [u8],
    stride: usize,
    active: usize,
    rows: usize,
) -> &'a [u8] {
    if stride == active {
        return &data[..active * rows];
    }
    if scratch.len() < capacity {
        scratch.resize(capacity, 0);
    }
    for row in 0..rows {
        scratch[row * active..][..active].copy_from_slice(&data[row * stride..][..active]);
    }
    &scratch[..active * rows]
}

/// Tight byte rows from client memory: alignment 1, no row length or skips,
/// no pixel unpack buffer.
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn prepare_unpack(es3: bool) {
    // SAFETY: pixel-store state, restored by the guard.
    unsafe {
        gl::glPixelStorei(gl::UNPACK_ALIGNMENT, 1);
        if es3 {
            gl::glPixelStorei(gl::UNPACK_ROW_LENGTH, 0);
            gl::glPixelStorei(gl::UNPACK_SKIP_ROWS, 0);
            gl::glPixelStorei(gl::UNPACK_SKIP_PIXELS, 0);
            gl::glBindBuffer(gl::PIXEL_UNPACK_BUFFER, 0);
        }
    }
}

/// Tight RGBA rows into client memory, no pixel pack buffer.
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn prepare_pack(es3: bool) {
    // SAFETY: pixel-store state, restored by the guard.
    unsafe {
        gl::glPixelStorei(gl::PACK_ALIGNMENT, 4);
        if es3 {
            gl::glPixelStorei(gl::PACK_ROW_LENGTH, 0);
            gl::glPixelStorei(gl::PACK_SKIP_ROWS, 0);
            gl::glPixelStorei(gl::PACK_SKIP_PIXELS, 0);
            gl::glBindBuffer(gl::PIXEL_PACK_BUFFER, 0);
        }
    }
}

/// Allocates a NEAREST/CLAMP texture bound on the active unit. Needs
/// [`prepare_unpack`] first so a null pointer is not read as a PBO offset.
#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
unsafe fn new_texture(format: u32, width: i32, height: i32) -> u32 {
    let mut texture = 0;
    gl::glGenTextures(1, &mut texture);
    gl::glBindTexture(gl::TEXTURE_2D, texture);
    for &(name, value) in &INPUT_PARAMS {
        gl::glTexParameteri(gl::TEXTURE_2D, name, value);
    }
    gl::glTexImage2D(
        gl::TEXTURE_2D,
        0,
        format as i32,
        width,
        height,
        0,
        format,
        gl::UNSIGNED_BYTE,
        ptr::null(),
    );
    texture
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn uniform(program: u32, name: &CStr) -> Result<i32, String> {
    // SAFETY: `name` is NUL-terminated; `program` is linked.
    let location = unsafe { gl::glGetUniformLocation(program, name.as_ptr()) };
    if location < 0 {
        return Err(format!("uniform {name:?} missing from linked program"));
    }
    Ok(location)
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn link_program(fragment: &str, label: &str) -> Result<u32, String> {
    let vertex = compile_shader(gl::VERTEX_SHADER, VERTEX_SHADER, label)?;
    let fragment = match compile_shader(gl::FRAGMENT_SHADER, fragment, label) {
        Ok(shader) => shader,
        Err(e) => {
            // SAFETY: own shader name.
            unsafe { gl::glDeleteShader(vertex) };
            return Err(e);
        }
    };
    // SAFETY: own shader/program names; the attribute name is NUL-terminated.
    unsafe {
        let program = gl::glCreateProgram();
        if program != 0 {
            gl::glAttachShader(program, vertex);
            gl::glAttachShader(program, fragment);
            gl::glBindAttribLocation(program, 0, c"a_position".as_ptr());
            gl::glLinkProgram(program);
        }
        // Attached shaders are freed together with the program.
        gl::glDeleteShader(vertex);
        gl::glDeleteShader(fragment);
        if program == 0 {
            return Err(format!("{label}: glCreateProgram failed"));
        }
        let mut status = 0;
        gl::glGetProgramiv(program, gl::LINK_STATUS, &mut status);
        if status == 0 {
            let log = info_log(program, true);
            gl::glDeleteProgram(program);
            return Err(format!("{label} program link failed: {log}"));
        }
        if let Err(e) = check(&format!("{label}: link program")) {
            gl::glDeleteProgram(program);
            return Err(e);
        }
        Ok(program)
    }
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
fn compile_shader(kind: u32, source: &str, label: &str) -> Result<u32, String> {
    let stage = if kind == gl::VERTEX_SHADER {
        "vertex"
    } else {
        "fragment"
    };
    // SAFETY: the source pointer/length pair is valid for the call.
    unsafe {
        let shader = gl::glCreateShader(kind);
        if shader == 0 {
            return Err(format!("{label}: glCreateShader({stage}) failed"));
        }
        let ptr = source.as_ptr() as *const c_char;
        let len = source.len() as i32;
        gl::glShaderSource(shader, 1, &ptr, &len);
        gl::glCompileShader(shader);
        let mut status = 0;
        gl::glGetShaderiv(shader, gl::COMPILE_STATUS, &mut status);
        if status == 0 {
            let log = info_log(shader, false);
            gl::glDeleteShader(shader);
            return Err(format!("{label} {stage} shader compile failed: {log}"));
        }
        Ok(shader)
    }
}

#[allow(dead_code)] // Used only by the glprobe bin, which includes this file.
unsafe fn info_log(object: u32, program: bool) -> String {
    let mut len = 0;
    if program {
        gl::glGetProgramiv(object, gl::INFO_LOG_LENGTH, &mut len);
    } else {
        gl::glGetShaderiv(object, gl::INFO_LOG_LENGTH, &mut len);
    }
    let mut buf = vec![0u8; len.max(1) as usize];
    let mut written = 0;
    if program {
        gl::glGetProgramInfoLog(
            object,
            buf.len() as i32,
            &mut written,
            buf.as_mut_ptr().cast(),
        );
    } else {
        gl::glGetShaderInfoLog(
            object,
            buf.len() as i32,
            &mut written,
            buf.as_mut_ptr().cast(),
        );
    }
    buf.truncate(written.max(0) as usize);
    String::from_utf8_lossy(&buf).trim().to_owned()
}

/// Minimal GLES 2/3 bindings for this module.
#[allow(non_snake_case, dead_code)]
pub(crate) mod gl {
    use std::ffi::{c_char, c_void};

    pub const NO_ERROR: u32 = 0;
    pub const TRIANGLES: u32 = 0x0004;
    pub const CULL_FACE: u32 = 0x0B44;
    pub const DEPTH_TEST: u32 = 0x0B71;
    pub const STENCIL_TEST: u32 = 0x0B90;
    pub const VIEWPORT: u32 = 0x0BA2;
    pub const DITHER: u32 = 0x0BD0;
    pub const BLEND: u32 = 0x0BE2;
    pub const SCISSOR_TEST: u32 = 0x0C11;
    pub const COLOR_WRITEMASK: u32 = 0x0C23;
    pub const UNPACK_ROW_LENGTH: u32 = 0x0CF2;
    pub const UNPACK_SKIP_ROWS: u32 = 0x0CF3;
    pub const UNPACK_SKIP_PIXELS: u32 = 0x0CF4;
    pub const UNPACK_ALIGNMENT: u32 = 0x0CF5;
    pub const PACK_ROW_LENGTH: u32 = 0x0D02;
    pub const PACK_SKIP_ROWS: u32 = 0x0D03;
    pub const PACK_SKIP_PIXELS: u32 = 0x0D04;
    pub const PACK_ALIGNMENT: u32 = 0x0D05;
    pub const MAX_TEXTURE_SIZE: u32 = 0x0D33;
    pub const TEXTURE_2D: u32 = 0x0DE1;
    pub const UNSIGNED_BYTE: u32 = 0x1401;
    pub const FLOAT: u32 = 0x1406;
    pub const RGBA: u32 = 0x1908;
    pub const LUMINANCE: u32 = 0x1909;
    pub const VERSION: u32 = 0x1F02;
    pub const NEAREST: i32 = 0x2600;
    pub const TEXTURE_MAG_FILTER: u32 = 0x2800;
    pub const TEXTURE_MIN_FILTER: u32 = 0x2801;
    pub const TEXTURE_WRAP_S: u32 = 0x2802;
    pub const TEXTURE_WRAP_T: u32 = 0x2803;
    pub const TEXTURE_BINDING_2D: u32 = 0x8069;
    pub const CLAMP_TO_EDGE: i32 = 0x812F;
    pub const TEXTURE0: u32 = 0x84C0;
    pub const ACTIVE_TEXTURE: u32 = 0x84E0;
    pub const VERTEX_ARRAY_BINDING: u32 = 0x85B5;
    pub const VERTEX_ATTRIB_ARRAY_ENABLED: u32 = 0x8622;
    pub const VERTEX_ATTRIB_ARRAY_SIZE: u32 = 0x8623;
    pub const VERTEX_ATTRIB_ARRAY_STRIDE: u32 = 0x8624;
    pub const VERTEX_ATTRIB_ARRAY_TYPE: u32 = 0x8625;
    pub const VERTEX_ATTRIB_ARRAY_POINTER: u32 = 0x8645;
    pub const VERTEX_ATTRIB_ARRAY_NORMALIZED: u32 = 0x886A;
    pub const ARRAY_BUFFER: u32 = 0x8892;
    pub const ARRAY_BUFFER_BINDING: u32 = 0x8894;
    pub const VERTEX_ATTRIB_ARRAY_BUFFER_BINDING: u32 = 0x889F;
    pub const STATIC_DRAW: u32 = 0x88E4;
    pub const PIXEL_PACK_BUFFER: u32 = 0x88EB;
    pub const PIXEL_UNPACK_BUFFER: u32 = 0x88EC;
    pub const PIXEL_PACK_BUFFER_BINDING: u32 = 0x88ED;
    pub const PIXEL_UNPACK_BUFFER_BINDING: u32 = 0x88EF;
    pub const SAMPLER_BINDING: u32 = 0x8919;
    pub const FRAGMENT_SHADER: u32 = 0x8B30;
    pub const VERTEX_SHADER: u32 = 0x8B31;
    pub const COMPILE_STATUS: u32 = 0x8B81;
    pub const LINK_STATUS: u32 = 0x8B82;
    pub const INFO_LOG_LENGTH: u32 = 0x8B84;
    pub const CURRENT_PROGRAM: u32 = 0x8B8D;
    pub const RASTERIZER_DISCARD: u32 = 0x8C89;
    pub const READ_FRAMEBUFFER: u32 = 0x8CA8;
    pub const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
    pub const READ_FRAMEBUFFER_BINDING: u32 = 0x8CAA;
    /// Same value as GL_DRAW_FRAMEBUFFER_BINDING on ES3.
    pub const FRAMEBUFFER_BINDING: u32 = 0x8CA6;
    pub const FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
    pub const COLOR_ATTACHMENT0: u32 = 0x8CE0;
    pub const FRAMEBUFFER: u32 = 0x8D40;
    pub const HIGH_FLOAT: u32 = 0x8DF2;

    #[link(name = "GLESv2")]
    extern "C" {
        pub fn glGetError() -> u32;
        pub fn glGetString(name: u32) -> *const u8;
        pub fn glGetIntegerv(name: u32, data: *mut i32);
        pub fn glGetBooleanv(name: u32, data: *mut u8);
        pub fn glIsEnabled(cap: u32) -> u8;
        pub fn glEnable(cap: u32);
        pub fn glDisable(cap: u32);
        pub fn glColorMask(r: u8, g: u8, b: u8, a: u8);
        pub fn glViewport(x: i32, y: i32, width: i32, height: i32);
        pub fn glPixelStorei(name: u32, value: i32);
        pub fn glGetShaderPrecisionFormat(
            shader: u32,
            precision: u32,
            range: *mut i32,
            bits: *mut i32,
        );

        pub fn glCreateShader(kind: u32) -> u32;
        pub fn glShaderSource(
            shader: u32,
            count: i32,
            sources: *const *const c_char,
            lengths: *const i32,
        );
        pub fn glCompileShader(shader: u32);
        pub fn glGetShaderiv(shader: u32, name: u32, value: *mut i32);
        pub fn glGetShaderInfoLog(shader: u32, size: i32, len: *mut i32, log: *mut c_char);
        pub fn glDeleteShader(shader: u32);
        pub fn glCreateProgram() -> u32;
        pub fn glAttachShader(program: u32, shader: u32);
        pub fn glBindAttribLocation(program: u32, index: u32, name: *const c_char);
        pub fn glLinkProgram(program: u32);
        pub fn glGetProgramiv(program: u32, name: u32, value: *mut i32);
        pub fn glGetProgramInfoLog(program: u32, size: i32, len: *mut i32, log: *mut c_char);
        pub fn glDeleteProgram(program: u32);
        pub fn glUseProgram(program: u32);
        pub fn glGetUniformLocation(program: u32, name: *const c_char) -> i32;
        pub fn glUniform1i(location: i32, value: i32);
        pub fn glUniform1f(location: i32, value: f32);
        pub fn glUniform2f(location: i32, x: f32, y: f32);

        pub fn glGenBuffers(n: i32, buffers: *mut u32);
        pub fn glBindBuffer(target: u32, buffer: u32);
        pub fn glBufferData(target: u32, size: isize, data: *const c_void, usage: u32);
        pub fn glDeleteBuffers(n: i32, buffers: *const u32);
        pub fn glVertexAttribPointer(
            index: u32,
            size: i32,
            kind: u32,
            normalized: u8,
            stride: i32,
            pointer: *const c_void,
        );
        pub fn glEnableVertexAttribArray(index: u32);
        pub fn glDisableVertexAttribArray(index: u32);
        pub fn glGetVertexAttribiv(index: u32, name: u32, value: *mut i32);
        pub fn glGetVertexAttribPointerv(index: u32, name: u32, pointer: *mut *mut c_void);
        pub fn glDrawArrays(mode: u32, first: i32, count: i32);

        pub fn glGenTextures(n: i32, textures: *mut u32);
        pub fn glBindTexture(target: u32, texture: u32);
        pub fn glActiveTexture(unit: u32);
        pub fn glIsTexture(texture: u32) -> u8;
        pub fn glTexParameteri(target: u32, name: u32, value: i32);
        pub fn glGetTexParameteriv(target: u32, name: u32, value: *mut i32);
        pub fn glTexImage2D(
            target: u32,
            level: i32,
            internal: i32,
            width: i32,
            height: i32,
            border: i32,
            format: u32,
            kind: u32,
            pixels: *const c_void,
        );
        pub fn glTexSubImage2D(
            target: u32,
            level: i32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            format: u32,
            kind: u32,
            pixels: *const c_void,
        );
        pub fn glDeleteTextures(n: i32, textures: *const u32);

        pub fn glGenFramebuffers(n: i32, framebuffers: *mut u32);
        pub fn glBindFramebuffer(target: u32, framebuffer: u32);
        pub fn glFramebufferTexture2D(
            target: u32,
            attachment: u32,
            textarget: u32,
            texture: u32,
            level: i32,
        );
        pub fn glCheckFramebufferStatus(target: u32) -> u32;
        pub fn glDeleteFramebuffers(n: i32, framebuffers: *const u32);
        pub fn glReadPixels(
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            format: u32,
            kind: u32,
            pixels: *mut c_void,
        );
    }

    // The NDK exposes ES3 entry points only through the libGLESv3 stub. On
    // Android it is the same system library. Call these only on an ES3 context.
    #[cfg_attr(target_os = "android", link(name = "GLESv3"))]
    #[cfg_attr(not(target_os = "android"), link(name = "GLESv2"))]
    extern "C" {
        pub fn glGenVertexArrays(n: i32, arrays: *mut u32);
        pub fn glBindVertexArray(array: u32);
        pub fn glDeleteVertexArrays(n: i32, arrays: *const u32);
        pub fn glBindSampler(unit: u32, sampler: u32);
    }
}
