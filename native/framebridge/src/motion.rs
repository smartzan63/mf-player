//! Motion-compensated frame-rate conversion in GLES 2/3 fragment shaders on the
//! caller's context: no worker threads and no per-pixel CPU work.
//!
//! Flow is block-matched coarse to fine on a luma pyramid. The zero vector is
//! tried first with strict `<`, so flat and static content keeps zero motion.
//! Sources live in a bounded 16-slot ring, and `queue*` fails instead of
//! overwriting a frame a later output still needs. Rows stay in raw GL order
//! (buffer row 0 is texture row 0), no flip.

use std::ffi::{c_char, CStr};
use std::marker::PhantomData;
use std::ptr;

use crate::gpu::{gl, StateGuard};
// Shader sources are shared with the Vulkan backend (see `shaders.rs`).
use crate::shaders::{
    CUT_SHADER, DOWN_SHADER, FINE_DEFINES, FLOW_SHADER, HEADER, LUMA_SHADER, MID_SHADER,
    WARP_SHADER,
};
use crate::SearchQuality;

/// Bounded source ring.
const RING: usize = 16;
/// Analysis pyramid levels: 1/4, 1/8, 1/16.
const LEVELS: usize = 3;
/// Texture units the passes use (all restored by [`StateGuard`]).
const UNITS: usize = 4;
const MAX_DIMENSION: usize = 16384;
/// Outputs closer than this (in source frames) to a source time are copies.
const EXACT_EPSILON: f64 = 1e-6;

const TRIANGLE: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];

const CAPS: [u32; 7] = [
    gl::BLEND,
    gl::DEPTH_TEST,
    gl::STENCIL_TEST,
    gl::SCISSOR_TEST,
    gl::CULL_FACE,
    gl::DITHER,
    gl::RASTERIZER_DISCARD, // ES3 only
];

const VERTEX_SHADER: &str = "\
attribute vec2 a_position;
void main() {
    gl_Position = vec4(a_position, 0.0, 1.0);
}
";

#[derive(Default)]
struct Prog {
    id: u32,
    /// Non-sampler uniform locations in declaration order (-1 if optimised out).
    loc: Vec<i32>,
}

#[derive(Clone, Copy)]
enum Value {
    F1(f32),
    F2(f32, f32),
}

#[derive(Default)]
struct Slot {
    rgba: u32,
    luma: [u32; LEVELS],
    frame: Option<u64>,
    pyramid: bool,
}

impl Slot {
    /// # Safety
    /// Own names on the constructing context; name 0 is ignored by GL.
    unsafe fn delete(&self) {
        gl::glDeleteTextures(1, &self.rgba);
        gl::glDeleteTextures(LEVELS as i32, self.luma.as_ptr());
    }
}

/// Motion-compensated interpolator bound to one GLES context and thread.
pub struct MotionEngine {
    width: usize,
    height: usize,
    es3: bool,
    source_fps: f64,
    target_fps: f64,
    levels: [(usize, usize); LEVELS],
    vbo: u32,
    vao: u32,
    fbo: u32,
    read_fbo: u32,
    luma: Prog,
    down: Prog,
    coarse: Prog,
    fine: Prog,
    cut: Prog,
    mid: Prog,
    warp: Prog,
    slots: Vec<Slot>,
    fwd: [u32; LEVELS],
    bwd: [u32; LEVELS],
    cut_tex: u32,
    mid_tex: u32,
    /// Source index A of the pair whose flows and cut flag are current.
    pair: Option<u64>,
    diag: u32,
    queued: u64,
    first_pts: Option<i64>,
    last_pts: Option<i64>,
    ended: bool,
    next_output: i64,
    _gl_thread: PhantomData<*const ()>,
}

impl MotionEngine {
    /// Builds programs and analysis textures in the current GLES 2/3 context.
    ///
    /// Requires finite positive rates with `target_fps >= source_fps`,
    /// `1..=16384` dimensions within `GL_MAX_TEXTURE_SIZE` and fragment highp
    /// float with at least 23 bits. Source textures are allocated lazily, up
    /// to 16.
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
        if major < 2 {
            return Err(format!("GLES {major} context; GLES 2 or newer required"));
        }
        check_pending("MotionEngine::new")?;
        let max = get_int(gl::MAX_TEXTURE_SIZE);
        check("query GL_MAX_TEXTURE_SIZE")?;
        let max = usize::try_from(max).unwrap_or(0);
        if width > max || height > max {
            return Err(format!(
                "{width}x{height} exceeds GL_MAX_TEXTURE_SIZE {max}"
            ));
        }
        require_fragment_highp()?;

        let mut levels = [(0, 0); LEVELS];
        let mut size = (width.div_ceil(4), height.div_ceil(4));
        for level in &mut levels {
            *level = size;
            size = (size.0.div_ceil(2), size.1.div_ceil(2));
        }
        let mut this = Self {
            width,
            height,
            es3: major >= 3,
            source_fps,
            target_fps,
            levels,
            vbo: 0,
            vao: 0,
            fbo: 0,
            read_fbo: 0,
            luma: Prog::default(),
            down: Prog::default(),
            coarse: Prog::default(),
            fine: Prog::default(),
            cut: Prog::default(),
            mid: Prog::default(),
            warp: Prog::default(),
            slots: Vec::with_capacity(RING),
            fwd: [0; LEVELS],
            bwd: [0; LEVELS],
            cut_tex: 0,
            mid_tex: 0,
            pair: None,
            diag: 0,
            queued: 0,
            first_pts: None,
            last_pts: None,
            ended: false,
            next_output: 0,
            _gl_thread: PhantomData,
        };
        // Declared after `this`: on error the caller state is restored first,
        // then `this` drops and deletes whatever was created.
        let guard = StateGuard::enter(this.es3);
        this.create_objects(quality)?;
        drop(guard);
        check("MotionEngine::new: restore GL state")?;
        Ok(this)
    }

    /// Uploads tight RGBA8 rows (row 0 = texture row 0) into an owned source.
    /// Startup/diagnostic path.
    pub fn queue(&mut self, rgba: &[u8], pts: i64) -> Result<(), String> {
        let expected = self.width * self.height * 4;
        if rgba.len() != expected {
            return Err(format!(
                "RGBA input size={} expected={expected}",
                rgba.len()
            ));
        }
        self.validate_input(pts)?;
        require_context("queue")?;
        let slot = {
            let _guard = StateGuard::enter(self.es3);
            let slot = self.acquire_slot()?;
            // SAFETY: own texture of exactly width x height; `rgba` holds
            // width * height * 4 tight bytes (alignment 1, no row length or
            // skips, no unpack buffer) and GL copies before returning.
            unsafe {
                prepare_unpack(self.es3);
                gl::glActiveTexture(gl::TEXTURE0);
                gl::glBindTexture(gl::TEXTURE_2D, self.slots[slot].rgba);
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
            slot
        };
        check("queue: restore GL state")?;
        self.commit(slot, pts);
        Ok(())
    }

    /// Copies `texture` (GL_TEXTURE_2D, RGBA8, level 0, width x height) into
    /// an owned source before returning. The input is attached to an own
    /// read framebuffer and detached again; its parameters are not touched.
    pub fn queue_texture(&mut self, texture: u32, pts: i64) -> Result<(), String> {
        self.validate_input(pts)?;
        require_context("queue_texture")?;
        // SAFETY: plain query on the current context.
        if texture == 0 || unsafe { gl::glIsTexture(texture) } == 0 {
            return Err(format!("queue_texture: {texture} is not a texture"));
        }
        let slot = {
            let _guard = StateGuard::enter(self.es3);
            let slot = self.acquire_slot()?;
            self.copy_texture(texture, self.slots[slot].rgba, "queue_texture: copy input")?;
            slot
        };
        check("queue_texture: restore GL state")?;
        self.commit(slot, pts);
        Ok(())
    }

    /// Renders output `index` (must equal the number of outputs produced so
    /// far) into `texture` (GL_TEXTURE_2D, RGBA8, width x height). Returns
    /// `false`, without side effects, until every source it needs is queued.
    /// After [`end`](Self::end), outputs past the last source time stay `false`.
    pub fn render_texture(&mut self, index: i32, texture: u32) -> Result<bool, String> {
        require_context("render_texture")?;
        self.produce(index, texture, None)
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
        require_context("render")?;
        if self.diag == 0 {
            let guard = StateGuard::enter(self.es3);
            // SAFETY: allocates an own texture; bindings are restored by the guard.
            unsafe {
                prepare_unpack(self.es3);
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
        self.produce(index, diag, Some(rgba))
    }

    /// Marks end of stream. The last queued source is the final output time;
    /// nothing is generated beyond it.
    pub fn end(&mut self) {
        self.ended = true;
    }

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
        let pos = index as f64 * self.source_fps / self.target_fps;
        let nearest = pos.round();
        if (pos - nearest).abs() <= EXACT_EPSILON {
            return (nearest as u64, 0.0);
        }
        let base = pos.floor();
        (base as u64, pos - base)
    }

    fn slot_of(&self, frame: u64) -> Result<usize, String> {
        self.slots
            .iter()
            .position(|s| s.frame == Some(frame))
            .ok_or_else(|| format!("source {frame} is not retained (queued {})", self.queued))
    }

    /// Returns a slot whose frame is no longer needed, allocating up to
    /// [`RING`] slots. Must run inside a [`StateGuard`]. The slot's previous
    /// frame is forgotten.
    fn acquire_slot(&mut self) -> Result<usize, String> {
        let low = self.position(self.next_output).0;
        if let Some(i) = self
            .slots
            .iter()
            .position(|s| s.frame.is_none_or(|f| f < low))
        {
            self.slots[i].frame = None;
            self.slots[i].pyramid = false;
            return Ok(i);
        }
        if self.slots.len() >= RING {
            return Err(format!(
                "source ring full: all {RING} retained sources are still needed (next output {} needs source {low}); render before queueing more",
                self.next_output
            ));
        }
        let mut slot = Slot::default();
        // SAFETY: fresh own textures on the active unit; bindings are restored
        // by the caller's guard.
        unsafe {
            prepare_unpack(self.es3);
            gl::glActiveTexture(gl::TEXTURE0);
            slot.rgba = new_texture(self.width, self.height, gl::NEAREST);
            for (texture, &(w, h)) in slot.luma.iter_mut().zip(&self.levels) {
                *texture = new_texture(w, h, LINEAR);
            }
        }
        if let Err(e) = check("allocate source slot") {
            // SAFETY: own names, unbound when the guard restores.
            unsafe { slot.delete() };
            return Err(e);
        }
        self.slots.push(slot);
        Ok(self.slots.len() - 1)
    }

    fn produce(
        &mut self,
        index: i32,
        output: u32,
        readback: Option<&mut [u8]>,
    ) -> Result<bool, String> {
        let tail = index == crate::FINAL_SOURCE && self.ended;
        if !tail && i64::from(index) != self.next_output {
            return Err(format!(
                "output requested out of sequence: requested={index} next={}",
                self.next_output
            ));
        }
        // SAFETY: plain query on the current context.
        if output == 0 || unsafe { gl::glIsTexture(output) } == 0 {
            return Err(format!("render: output {output} is not a texture"));
        }
        // Media3's output bound uses actual source PTS, which can differ slightly from
        // the nominal source clock. After end, clamp future sampling to the final frame
        // while still refusing target timestamps beyond the actual final source PTS.
        let (Some(first_pts), Some(last_pts)) = (self.first_pts, self.last_pts) else {
            return Ok(false);
        };
        let output_us = (self.next_output as f64 * 1_000_000.0 / self.target_fps).round();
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
        {
            let _guard = StateGuard::enter(self.es3);
            match b {
                None => {
                    self.copy_texture(self.slots[a].rgba, output, "render: copy source frame")?
                }
                Some(b) => {
                    self.ensure_pair(base, a, b)?;
                    self.interpolate(a, b, frac as f32, output)?;
                }
            }
            if let Some(rgba) = readback {
                self.read_back(output, rgba)?;
            }
        }
        check("render: restore GL state")?;
        self.next_output += 1;
        Ok(true)
    }

    fn ensure_pyramid(&mut self, slot: usize) -> Result<(), String> {
        if self.slots[slot].pyramid {
            return Ok(());
        }
        let (rgba, luma) = (self.slots[slot].rgba, self.slots[slot].luma);
        let full = (self.width, self.height);
        self.pass(
            &self.luma,
            luma[0],
            self.levels[0],
            &[rgba],
            &[inv(full)],
            false,
            "luma pyramid level 0",
        )?;
        for level in 1..LEVELS {
            let values = [inv(self.levels[level - 1])];
            self.pass(
                &self.down,
                luma[level],
                self.levels[level],
                &[luma[level - 1]],
                &values,
                false,
                "luma pyramid",
            )?;
        }
        self.slots[slot].pyramid = true;
        Ok(())
    }

    /// Forward/backward flow pyramids and the cut flag for sources `base` and
    /// `base + 1` (slots `a`, `b`), cached until the pair changes.
    fn ensure_pair(&mut self, base: u64, a: usize, b: usize) -> Result<(), String> {
        if self.pair == Some(base) {
            return Ok(());
        }
        self.pair = None;
        self.ensure_pyramid(a)?;
        self.ensure_pyramid(b)?;
        let (la, lb) = (self.slots[a].luma, self.slots[b].luma);
        for level in (0..LEVELS).rev() {
            let coarsest = level + 1 == LEVELS;
            let prog = if coarsest { &self.coarse } else { &self.fine };
            let size = self.levels[level];
            let prev = if coarsest {
                (1, 1)
            } else {
                self.levels[level + 1]
            };
            let values = [dims(size), inv(size), inv(prev)];
            for (flows, from, to) in [(&self.fwd, &la, &lb), (&self.bwd, &lb, &la)] {
                let prev_tex = if coarsest { 0 } else { flows[level + 1] };
                let inputs = [from[level], to[level], prev_tex];
                self.pass(
                    prog,
                    flows[level],
                    size,
                    &inputs,
                    &values,
                    false,
                    "block-matching flow",
                )?;
            }
        }
        let q = self.levels[0];
        let inputs = [self.fwd[0], self.slots[a].rgba, self.slots[b].rgba];
        self.pass(
            &self.cut,
            self.cut_tex,
            (1, 1),
            &inputs,
            &[dims(q), inv(q)],
            false,
            "scene-cut test",
        )?;
        self.pair = Some(base);
        Ok(())
    }

    fn interpolate(&self, a: usize, b: usize, t: f32, output: u32) -> Result<(), String> {
        let (sa, sb) = (&self.slots[a], &self.slots[b]);
        let q = self.levels[0];
        let full = (self.width, self.height);
        let inputs = [self.fwd[0], self.bwd[0], sa.luma[0], sb.luma[0]];
        let values = [dims(q), inv(q), Value::F1(t)];
        self.pass(
            &self.mid,
            self.mid_tex,
            q,
            &inputs,
            &values,
            false,
            "mid-time motion field",
        )?;
        let inputs = [self.mid_tex, sa.rgba, sb.rgba, self.cut_tex];
        let values = [dims(full), inv(full), dims(q), inv(q), Value::F1(t)];
        let result = self.pass(
            &self.warp,
            output,
            full,
            &inputs,
            &values,
            true,
            "motion-compensated warp",
        );
        // Detach the caller's texture on every path.
        // SAFETY: own framebuffer.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                0,
                0,
            );
        }
        result?;
        check("render: detach output texture")
    }

    /// Byte-exact width x height copy of `source` into `destination` through
    /// the own read framebuffer. `source` is detached on every path. Must run
    /// inside a [`StateGuard`].
    fn copy_texture(&self, source: u32, destination: u32, stage: &str) -> Result<(), String> {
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
            prepare_pack(self.es3);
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

    /// Draws the full-viewport triangle with `prog` into `target` (level 0)
    /// with `inputs` on units 0.., `values` in `prog.loc` order. `external`
    /// targets are checked for completeness. Must run inside a [`StateGuard`].
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        prog: &Prog,
        target: u32,
        size: (usize, usize),
        inputs: &[u32],
        values: &[Value],
        external: bool,
        stage: &str,
    ) -> Result<(), String> {
        if values.len() != prog.loc.len() || inputs.len() > UNITS {
            return Err(format!("{stage}: internal pass binding mismatch"));
        }
        // SAFETY: own framebuffer; the target is own or checked by the caller.
        unsafe {
            gl::glBindFramebuffer(gl::FRAMEBUFFER, self.fbo);
            gl::glFramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                target,
                0,
            );
        }
        if external {
            check(stage)?;
            require_complete(stage)?;
        }
        // SAFETY: own program, VBO/VAO and textures; every binding changed
        // here is captured by the caller's guard. The triangle covers the
        // whole viewport, so discarding old contents is safe.
        unsafe {
            if self.es3 {
                let attachment = gl::COLOR_ATTACHMENT0;
                glx::glInvalidateFramebuffer(gl::FRAMEBUFFER, 1, &attachment);
            }
            gl::glViewport(0, 0, size.0 as i32, size.1 as i32);
            for &cap in caps(self.es3) {
                gl::glDisable(cap);
            }
            gl::glColorMask(1, 1, 1, 1);
            for (unit, &texture) in inputs.iter().enumerate() {
                gl::glActiveTexture(gl::TEXTURE0 + unit as u32);
                gl::glBindTexture(gl::TEXTURE_2D, texture);
            }
            gl::glUseProgram(prog.id);
            for (&location, value) in prog.loc.iter().zip(values) {
                match *value {
                    Value::F1(x) => gl::glUniform1f(location, x),
                    Value::F2(x, y) => gl::glUniform2f(location, x, y),
                }
            }
            if self.es3 {
                gl::glBindVertexArray(self.vao);
            } else {
                gl::glBindBuffer(gl::ARRAY_BUFFER, self.vbo);
                gl::glVertexAttribPointer(0, 2, gl::FLOAT, 0, 0, ptr::null());
                gl::glEnableVertexAttribArray(0);
            }
            gl::glDrawArrays(gl::TRIANGLES, 0, 3);
        }
        check(stage)
    }

    /// Only the coarse flow variant of `quality` is compiled.
    fn create_objects(&mut self, quality: SearchQuality) -> Result<(), String> {
        let src = [c"u_src"];
        self.luma = build(&fragment("", LUMA_SHADER), "motion luma", &src, &[c"u_inv"])?;
        self.down = build(
            &fragment("", DOWN_SHADER),
            "motion pyramid",
            &src,
            &[c"u_inv"],
        )?;
        let flow_samplers = [c"u_ref", c"u_tgt", c"u_prev"];
        let flow_uniforms = [c"u_size", c"u_inv", c"u_prev_inv"];
        self.coarse = build(
            &fragment(quality.coarse_defines(), FLOW_SHADER),
            "motion coarse flow",
            &flow_samplers,
            &flow_uniforms,
        )?;
        self.fine = build(
            &fragment(FINE_DEFINES, FLOW_SHADER),
            "motion fine flow",
            &flow_samplers,
            &flow_uniforms,
        )?;
        self.cut = build(
            &fragment("", CUT_SHADER),
            "motion scene cut",
            &[c"u_flow", c"u_la", c"u_lb"],
            &[c"u_size", c"u_inv"],
        )?;
        self.mid = build(
            &fragment("", MID_SHADER),
            "motion mid field",
            &[c"u_f", c"u_g", c"u_la", c"u_lb"],
            &[c"u_size", c"u_inv", c"u_t"],
        )?;
        self.warp = build(
            &fragment("", WARP_SHADER),
            "motion warp",
            &[c"u_mid", c"u_a", c"u_b", c"u_cut"],
            &[c"u_size", c"u_inv", c"u_qsize", c"u_qinv", c"u_t"],
        )?;

        // SAFETY: fresh own names; pointers are valid for the stated sizes.
        // The constructor's guard restores every binding changed here.
        unsafe {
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
            check("motion: create vertex buffer")?;
            gl::glGenFramebuffers(1, &mut self.fbo);
            gl::glGenFramebuffers(1, &mut self.read_fbo);
            check("motion: create framebuffers")?;

            prepare_unpack(self.es3);
            gl::glActiveTexture(gl::TEXTURE0);
            for level in 0..LEVELS {
                let (w, h) = self.levels[level];
                self.fwd[level] = new_texture(w, h, gl::NEAREST);
                self.bwd[level] = new_texture(w, h, gl::NEAREST);
            }
            let (w, h) = self.levels[0];
            self.mid_tex = new_texture(w, h, gl::NEAREST);
            self.cut_tex = new_texture(1, 1, gl::NEAREST);
        }
        check("motion: create analysis textures")
    }
}

impl Drop for MotionEngine {
    fn drop(&mut self) {
        // SAFETY: deleting own names on the constructing context, which must
        // still be current. Name 0 is ignored. None of these objects is still
        // bound, because every operation restores the caller's bindings.
        unsafe {
            gl::glDeleteFramebuffers(1, &self.fbo);
            gl::glDeleteFramebuffers(1, &self.read_fbo);
            for slot in &self.slots {
                slot.delete();
            }
            gl::glDeleteTextures(LEVELS as i32, self.fwd.as_ptr());
            gl::glDeleteTextures(LEVELS as i32, self.bwd.as_ptr());
            gl::glDeleteTextures(1, &self.cut_tex);
            gl::glDeleteTextures(1, &self.mid_tex);
            gl::glDeleteTextures(1, &self.diag);
            if self.vao != 0 {
                gl::glDeleteVertexArrays(1, &self.vao);
            }
            gl::glDeleteBuffers(1, &self.vbo);
            for prog in [
                &self.luma,
                &self.down,
                &self.coarse,
                &self.fine,
                &self.cut,
                &self.mid,
                &self.warp,
            ] {
                gl::glDeleteProgram(prog.id);
            }
        }
    }
}

const LINEAR: i32 = glx::LINEAR;

fn dims(size: (usize, usize)) -> Value {
    Value::F2(size.0 as f32, size.1 as f32)
}

fn inv(size: (usize, usize)) -> Value {
    Value::F2(1.0 / size.0 as f32, 1.0 / size.1 as f32)
}

fn caps(es3: bool) -> &'static [u32] {
    if es3 {
        &CAPS[..]
    } else {
        &CAPS[..6]
    }
}

fn fragment(defines: &str, body: &str) -> String {
    format!("{defines}{HEADER}{body}")
}

pub(crate) fn get_int(name: u32) -> i32 {
    let mut value = 0;
    // SAFETY: every name queried here returns a single integer.
    unsafe { gl::glGetIntegerv(name, &mut value) };
    value
}

pub(crate) fn check(stage: &str) -> Result<(), String> {
    // SAFETY: plain query.
    match unsafe { gl::glGetError() } {
        gl::NO_ERROR => Ok(()),
        e => Err(format!("{stage}: GL error 0x{e:04X}")),
    }
}

/// Refuses to run on top of an error raised before this call; the
/// consumed flag is reported, not swallowed.
pub(crate) fn check_pending(op: &str) -> Result<(), String> {
    // SAFETY: plain query.
    match unsafe { gl::glGetError() } {
        gl::NO_ERROR => Ok(()),
        e => Err(format!("GL error 0x{e:04X} already pending before {op}")),
    }
}

fn require_context(op: &str) -> Result<(), String> {
    // SAFETY: glGetString returns null or a static string.
    if unsafe { gl::glGetString(gl::VERSION) }.is_null() {
        return Err(format!("{op}: no current GLES context"));
    }
    check_pending(op)
}

pub(crate) fn require_complete(stage: &str) -> Result<(), String> {
    // SAFETY: plain query on the bound framebuffer.
    let status = unsafe { gl::glCheckFramebufferStatus(gl::FRAMEBUFFER) };
    if status != gl::FRAMEBUFFER_COMPLETE {
        return Err(format!(
            "{stage}: framebuffer incomplete (status 0x{status:04X}); texture must be a level-0 RGBA8 2D texture"
        ));
    }
    Ok(())
}

pub(crate) fn gles_major_version() -> Result<u32, String> {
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

/// Tight byte rows from client memory, no unpack buffer (so a null pointer
/// is not an offset).
pub(crate) fn prepare_unpack(es3: bool) {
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

pub(crate) fn prepare_pack(es3: bool) {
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

/// Allocates an RGBA8 CLAMP_TO_EDGE texture with `filter`, bound on the
/// active unit. Needs [`prepare_unpack`] first.
pub(crate) unsafe fn new_texture(width: usize, height: usize, filter: i32) -> u32 {
    let mut texture = 0;
    gl::glGenTextures(1, &mut texture);
    gl::glBindTexture(gl::TEXTURE_2D, texture);
    gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, filter);
    gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, filter);
    gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE);
    gl::glTexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE);
    gl::glTexImage2D(
        gl::TEXTURE_2D,
        0,
        gl::RGBA as i32,
        width as i32,
        height as i32,
        0,
        gl::RGBA,
        gl::UNSIGNED_BYTE,
        ptr::null(),
    );
    texture
}

/// Links a program, assigns `samplers` to units 0.. and caches `uniforms`.
/// Must run inside a [`StateGuard`] (changes the current program).
fn build(
    fragment: &str,
    label: &str,
    samplers: &[&CStr],
    uniforms: &[&CStr],
) -> Result<Prog, String> {
    let id = link_program(fragment, label)?;
    // SAFETY: `id` is a linked own program; names are NUL-terminated.
    unsafe {
        gl::glUseProgram(id);
        for (unit, name) in samplers.iter().enumerate() {
            let location = gl::glGetUniformLocation(id, name.as_ptr());
            if location >= 0 {
                gl::glUniform1i(location, unit as i32);
            }
        }
        let loc = uniforms
            .iter()
            .map(|name| gl::glGetUniformLocation(id, name.as_ptr()))
            .collect();
        if let Err(e) = check(&format!("{label}: set uniforms")) {
            gl::glDeleteProgram(id);
            return Err(e);
        }
        Ok(Prog { id, loc })
    }
}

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

/// Entry points and constants beyond `gpu::gl`.
#[allow(non_snake_case)]
pub(crate) mod glx {
    pub const LINEAR: i32 = 0x2601;

    #[link(name = "GLESv2")]
    extern "C" {
        pub fn glCopyTexSubImage2D(
            target: u32,
            level: i32,
            xoffset: i32,
            yoffset: i32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
        );
    }

    // ES3 only, like the VAO entry points in gpu::gl.
    #[cfg_attr(target_os = "android", link(name = "GLESv3"))]
    #[cfg_attr(not(target_os = "android"), link(name = "GLESv2"))]
    extern "C" {
        pub fn glInvalidateFramebuffer(target: u32, count: i32, attachments: *const u32);
    }
}
