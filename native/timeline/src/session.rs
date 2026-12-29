//! The [`Program`] behind Media3's `VideoFrameProcessor` contract on the Vulkan
//! frame path. Pure logic: the JNI layer forwards each processor call here.
//!
//! Invariants the session adds to the program:
//! - An input image stays held while the program needs it; the newest one is
//!   also kept for the end-of-stream tail.
//! - Every output gets its own image, so a late `renderOutputFrame` still
//!   shows the right frame.
//! - Media3 ends playback only after an output at or after the last input PTS.
//!   An interpolated segment rarely hits that PTS, so the last input itself is
//!   shown before [`Notice::Ended`].
//! - A backend error outside the program's calls fails the session once; later
//!   inputs are returned unused.

use std::collections::{BTreeMap, VecDeque};

use crate::program::{
    Action, Config, Content, CreateError, Event, Frame, Hold, Host, Program, Texture,
};

/// Image reader capacity (`maxImages`) the admission check assumes.
pub const MAX_IMAGES: usize = 10;

/// `VideoFrameProcessor.DROP_OUTPUT_FRAME`.
pub const DROP_OUTPUT_FRAME: i64 = -2;

/// Listener calls for the processor's caller, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Notice {
    /// `onOutputFrameAvailableForRendering(ptsUs, false)`.
    OutputAvailable(i64),
    /// `onOutputSizeChanged`.
    OutputSize(i32, i32),
    /// `onOutputFrameRateChanged`.
    OutputFrameRate(f32),
    /// `onEnded`.
    Ended,
    /// `onError`; the input PTS when known.
    Error {
        message: String,
        pts_us: Option<i64>,
    },
    /// Status listener: `onStatusChanged`.
    Status { text: String, bypassed: bool },
    /// Status listener: `onSourceFrameRateDetected` (NaN: unknown).
    SourceRate(f64),
    /// Status listener: `onOutputRateChanged` (the ladder).
    OutputRate(f64),
    /// Status listener: `onBackendChanged` (from the backend only).
    Backend(String),
}

/// The GPU side. Ids are opaque: inputs are the caller's frame ids, images
/// are output image ids the backend hands out.
pub trait Backend {
    fn create_engine(
        &mut self,
        width: i32,
        height: i32,
        source_fps: f64,
        target_fps: f64,
        generated_level: i32,
    ) -> Result<(), String>;
    fn end_engine(&mut self);
    fn destroy_engine(&mut self);
    fn queue(&mut self, input: u64, pts_us: i64) -> Result<(), String>;
    /// Renders engine output `index` into `image`; false: not ready (nothing written).
    fn render(&mut self, index: i32, image: usize) -> Result<bool, String>;
    /// The engine's new rate origin in microseconds, or NaN if it cannot.
    fn retarget(&mut self, fps: f64, index: i32) -> Result<f64, String>;
    fn create_image(&mut self, width: i32, height: i32) -> Result<usize, String>;
    fn destroy_image(&mut self, image: usize);
    fn convert(&mut self, input: u64, image: usize) -> Result<(), String>;
    fn release_input(&mut self, input: u64);
    /// Shows `image` at `desired_ns` (CLOCK_MONOTONIC; 0: as soon as possible).
    fn present(&mut self, image: usize, desired_ns: i64) -> Result<(), String>;
    fn notify(&mut self, notice: Notice);
    /// A decision of the rate ladder, for the log.
    fn log(&mut self, _line: &str) {}
    /// The engine's predicted time per source pair at output rate `fps` and the
    /// source interval, both in microseconds; `None` while unmeasured.
    fn pair_cost(&mut self, _fps: f64) -> Option<(f64, f64)> {
        None
    }
    /// [`pair_cost`](Self::pair_cost) with the reduced motion search; `None` when
    /// not offered or unmeasured.
    fn low_search_cost(&mut self, _fps: f64) -> Option<(f64, f64)> {
        None
    }
    /// Switches the engine to the reduced motion search; false: not offered.
    fn enable_low_search(&mut self) -> Result<bool, String> {
        Ok(false)
    }
    /// Performance hint rule of the ladder (`Host::cost_limited`).
    fn cost_limited(&mut self, _limited: bool, _reason: &str) {}
    /// A ladder window of the debug rung hold ended (`Host::hold_window`).
    fn hold_window(&mut self, _label: &str) {}
    /// The performance test's prediction while the engine is unmeasured (`Host::prior_cost`).
    fn prior_cost(&mut self, _fps: f64) -> Option<(f64, f64)> {
        None
    }
    /// Where `prior_cost` comes from, for the log (`Host::prior_note`).
    fn prior_note(&mut self) -> String {
        String::from("performance test")
    }
    /// The cost retry skip cutoff (`Host::retry_skip_share`).
    fn retry_skip_share(&mut self) -> f64 {
        crate::rate::LADDER_COST_RETRY_SKIP_SHARE
    }
    /// The engine's governor average per source pair (`Host::governor_cost`).
    fn governor_cost(&mut self) -> Option<(f64, f64)> {
        None
    }
}

#[derive(Clone, Copy, Debug)]
struct Image {
    width: i32,
    height: i32,
    free: bool,
}

#[derive(Clone, Copy, Debug)]
struct Available {
    /// The program's texture to release; None for the end-of-stream tail.
    texture: Option<Texture>,
    image: usize,
}

struct Glue<B: Backend> {
    backend: B,
    /// Held inputs: id -> (width, height).
    held: BTreeMap<u64, (i32, i32)>,
    /// The accepted input with the highest PTS: (id, pts, width, height).
    newest: Option<(u64, i64, i32, i32)>,
    images: BTreeMap<usize, Image>,
    available: VecDeque<Available>,
    /// Image of the output the program's last successful `render` wrote.
    rendered: Option<usize>,
    engine_size: (i32, i32),
    credits: i32,
    drops: i64,
    max_output_pts: Option<i64>,
    end_signalled: bool,
    /// A backend failure outside the program's calls, to report after it returns.
    error: Option<(String, Option<i64>)>,
    failed: bool,
}

pub struct Session<B: Backend> {
    program: Program,
    glue: Glue<B>,
    stream_registered: bool,
    /// Frames registered with `register_frame` that have not arrived.
    registered: usize,
    output_size: Option<(i32, i32)>,
}

impl<B: Backend> Session<B> {
    pub fn new(config: Config, backend: B) -> Self {
        let mut glue = Glue {
            backend,
            held: BTreeMap::new(),
            newest: None,
            images: BTreeMap::new(),
            available: VecDeque::new(),
            rendered: None,
            engine_size: (0, 0),
            credits: 0,
            drops: 0,
            max_output_pts: None,
            end_signalled: false,
            error: None,
            failed: false,
        };
        let program = Program::new(config, &mut glue);
        Session {
            program,
            glue,
            stream_registered: false,
            registered: 0,
            output_size: None,
        }
    }

    /// The debug rung hold ([`Program::set_hold`]); before the first input.
    pub fn set_hold(&mut self, hold: Option<Hold>) {
        self.program.set_hold(&mut self.glue, hold);
    }

    pub fn backend(&self) -> &B {
        &self.glue.backend
    }
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.glue.backend
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// Outputs announced and not yet rendered or dropped.
    pub fn available_outputs(&self) -> usize {
        self.glue.available.len()
    }
    pub fn held_inputs(&self) -> usize {
        self.glue.held.len()
    }
    pub fn output_images(&self) -> usize {
        self.glue.images.len()
    }

    /// `registerInputStream`: reports the output size (on change) and the
    /// stream's frame rate as the output rate, as Media3's own processor
    /// does. The first registration grants the program's input credits.
    pub fn register_stream(&mut self, width: i32, height: i32, frame_rate: f32, drops: i64) {
        self.glue.drops = drops;
        if self.output_size != Some((width, height)) {
            self.output_size = Some((width, height));
            self.glue.backend.notify(Notice::OutputSize(width, height));
        }
        self.glue
            .backend
            .notify(Notice::OutputFrameRate(frame_rate));
        if !self.stream_registered {
            self.stream_registered = true;
            self.handle(Event::InputListenerSet);
        }
    }

    /// `registerInputFrame`.
    pub fn register_frame(&mut self) -> bool {
        let room = self.glue.held.len() + self.registered + 1 < MAX_IMAGES;
        if !self.stream_registered
            || self.glue.failed
            || !room
            || self.registered as i32 >= self.glue.credits
        {
            return false;
        }
        self.registered += 1;
        true
    }

    /// `getPendingInputFrameCount`.
    pub fn pending_frames(&self) -> i32 {
        self.registered as i32
    }

    /// A decoder frame arrived as held input `id`, `width` x `height` (its crop).
    pub fn input(&mut self, id: u64, pts_us: i64, width: i32, height: i32, drops: i64) {
        self.registered = self.registered.saturating_sub(1);
        self.glue.drops = drops;
        if self.glue.failed {
            self.glue.backend.release_input(id);
            return;
        }
        self.glue.held.insert(id, (width, height));
        if self.glue.newest.is_none_or(|(_, last, _, _)| pts_us > last) {
            self.glue.newest = Some((id, pts_us, width, height));
        }
        self.glue.credits = (self.glue.credits - 1).max(0);
        self.handle(Event::Input(Frame {
            id,
            pts_us,
            width,
            height,
        }));
    }

    /// `renderOutputFrame`: shows (or with [`DROP_OUTPUT_FRAME`] drops) the
    /// oldest available output, then gives its program texture back.
    /// Returns false when no output was available (a caller error).
    pub fn render_output(&mut self, render_time_ns: i64, drops: i64) -> bool {
        self.glue.drops = drops;
        let Some(out) = self.glue.available.pop_front() else {
            return false;
        };
        if render_time_ns != DROP_OUTPUT_FRAME && !self.glue.failed {
            if let Err(e) = self.glue.backend.present(out.image, render_time_ns.max(0)) {
                self.glue
                    .error
                    .get_or_insert((format!("present: {e}"), None));
            }
        }
        self.glue.free_image(out.image);
        match out.texture {
            Some(texture) => self.handle(Event::ReleaseOutput(texture)),
            None => self.after_program(),
        }
        true
    }

    /// `signalEndOfInput`.
    pub fn end_of_input(&mut self, drops: i64) {
        self.glue.drops = drops;
        self.glue.end_signalled = true;
        self.handle(Event::EndOfInput);
    }

    /// `flush`: drops every available output without a callback and
    /// returns every held input; the program restarts detection.
    pub fn flush(&mut self) {
        self.registered = 0;
        self.glue.rendered = None;
        while let Some(out) = self.glue.available.pop_front() {
            self.glue.free_image(out.image);
        }
        self.glue.max_output_pts = None;
        self.glue.newest = None;
        self.glue.end_signalled = false;
        self.handle(Event::Flush);
    }

    /// `release`: the program and engine stop, inputs and images go.
    pub fn release(&mut self) {
        self.handle(Event::Release);
        self.glue.available.clear();
        self.glue.newest = None;
        let held: Vec<u64> = self.glue.held.keys().copied().collect();
        for id in held {
            self.glue.held.remove(&id);
            self.glue.backend.release_input(id);
        }
        let images: Vec<usize> = self.glue.images.keys().copied().collect();
        for image in images {
            self.glue.images.remove(&image);
            self.glue.backend.destroy_image(image);
        }
    }

    fn handle(&mut self, event: Event) {
        self.program.handle(&mut self.glue, event);
        self.after_program();
    }

    fn after_program(&mut self) {
        if let Some((message, pts_us)) = self.glue.error.take() {
            if !self.glue.failed {
                self.glue.failed = true;
                // As the program's own failure (FISP `fail`): the status first.
                self.glue.backend.notify(Notice::Status {
                    text: format!("Interpolation error: {message}"),
                    bypassed: true,
                });
                self.glue.backend.notify(Notice::Error { message, pts_us });
            }
        }
        let program = &self.program;
        let failed = self.glue.failed;
        let newest = self.glue.newest.map(|n| n.0).filter(|_| !failed);
        let done: Vec<u64> = self
            .glue
            .held
            .keys()
            .copied()
            .filter(|&id| failed || (!program.holds(id) && Some(id) != newest))
            .collect();
        for id in done {
            self.glue.held.remove(&id);
            self.glue.backend.release_input(id);
        }
    }
}

impl<B: Backend> Glue<B> {
    /// A free output image of this size, creating one when none is free;
    /// free images of another size are destroyed first.
    fn acquire_image(&mut self, width: i32, height: i32) -> Result<usize, String> {
        let stale: Vec<usize> = self
            .images
            .iter()
            .filter(|(_, i)| i.free && (i.width, i.height) != (width, height))
            .map(|(&id, _)| id)
            .collect();
        for id in stale {
            self.images.remove(&id);
            self.backend.destroy_image(id);
        }
        if let Some((&id, image)) = self.images.iter_mut().find(|(_, i)| i.free) {
            image.free = false;
            return Ok(id);
        }
        let id = self.backend.create_image(width, height)?;
        self.images.insert(
            id,
            Image {
                width,
                height,
                free: false,
            },
        );
        Ok(id)
    }

    fn free_image(&mut self, id: usize) {
        if let Some(image) = self.images.get_mut(&id) {
            image.free = true;
        }
    }

    fn convert_into(&mut self, id: u64, width: i32, height: i32) -> Result<usize, String> {
        let image = self.acquire_image(width, height)?;
        if let Err(e) = self.backend.convert(id, image) {
            self.free_image(image);
            return Err(e);
        }
        Ok(image)
    }

    fn announce(&mut self, texture: Option<Texture>, image: usize, pts_us: i64) {
        self.available.push_back(Available { texture, image });
        self.max_output_pts = Some(self.max_output_pts.map_or(pts_us, |m| m.max(pts_us)));
        self.backend.notify(Notice::OutputAvailable(pts_us));
    }

    fn fail_later(&mut self, message: String, pts_us: Option<i64>) {
        self.error.get_or_insert((message, pts_us));
    }

    fn show_source(&mut self, texture: Texture, id: u64, pts_us: i64) {
        let Some(&(width, height)) = self.held.get(&id) else {
            return self.fail_later(format!("source frame {id} is no longer held"), Some(pts_us));
        };
        let result = self.convert_into(id, width, height);
        match result {
            // The program still waits for this output's release.
            Ok(image) => self.announce(Some(texture), image, pts_us),
            Err(e) => self.fail_later(format!("show source frame: {e}"), Some(pts_us)),
        }
    }

    /// End of stream: the last input as the final output when the outputs
    /// stopped before it.
    fn end_tail(&mut self) {
        let Some((id, pts_us, width, height)) = self.newest.take() else {
            return;
        };
        if self.max_output_pts.is_some_and(|m| m >= pts_us) || !self.held.contains_key(&id) {
            return;
        }
        let result = self.convert_into(id, width, height);
        match result {
            Ok(image) => self.announce(None, image, pts_us),
            Err(e) => self.fail_later(format!("show the last frame: {e}"), Some(pts_us)),
        }
    }
}

impl<B: Backend> Host for Glue<B> {
    fn emit(&mut self, action: Action) {
        if self.failed && action != Action::DestroyEngine {
            return;
        }
        match action {
            Action::ReadyForInput => self.credits += 1,
            Action::Flushed => self.credits = 0,
            // Lifetime follows the program's use, not this call (pending copies).
            Action::InputProcessed(_) => {}
            Action::Output {
                pts_us,
                texture,
                content,
            } => match content {
                Content::Interpolated(_) => match self.rendered.take() {
                    Some(image) => self.announce(Some(texture), image, pts_us),
                    None => {
                        self.fail_later("interpolated output without a rendered image".into(), None)
                    }
                },
                Content::Source(id) => self.show_source(texture, id, pts_us),
            },
            Action::EndOfOutputStream => {
                if self.end_signalled {
                    self.end_tail();
                    self.backend.notify(Notice::Ended);
                }
            }
            Action::QueueToEngine { id, pts_us } => {
                if let Err(e) = self.backend.queue(id, pts_us) {
                    self.fail_later(format!("queue frame: {e}"), Some(pts_us));
                }
            }
            Action::EndEngine(_) => self.backend.end_engine(),
            Action::DestroyEngine => {
                self.backend.destroy_engine();
                if let Some(image) = self.rendered.take() {
                    self.free_image(image);
                }
            }
            Action::SourceRate(fps) => self.backend.notify(Notice::SourceRate(fps)),
            Action::OutputRate(fps) => self.backend.notify(Notice::OutputRate(fps)),
            Action::Status { text, bypassed } => {
                self.backend.notify(Notice::Status { text, bypassed })
            }
            Action::Error { message, pts_us } => {
                self.failed = true;
                self.backend.notify(Notice::Error { message, pts_us });
            }
        }
    }

    fn create_engine(
        &mut self,
        width: i32,
        height: i32,
        source_fps: f64,
        target_fps: f64,
        generated_level: i32,
    ) -> Result<bool, CreateError> {
        self.engine_size = (width, height);
        // Inputs are always queued by image (the texture-path action order).
        self.backend
            .create_engine(width, height, source_fps, target_fps, generated_level)
            .map(|()| true)
            .map_err(CreateError::Threw)
    }

    fn render(&mut self, index: i32) -> Result<bool, String> {
        let (width, height) = self.engine_size;
        let image = self.acquire_image(width, height)?;
        match self.backend.render(index, image) {
            Ok(true) => {
                if let Some(old) = self.rendered.replace(image) {
                    self.free_image(old);
                }
                Ok(true)
            }
            other => {
                self.free_image(image);
                other
            }
        }
    }

    fn retarget(&mut self, fps: f64, index: i32) -> Result<f64, String> {
        self.backend.retarget(fps, index)
    }

    fn drops(&mut self) -> i64 {
        self.drops
    }

    fn log(&mut self, line: &str) {
        self.backend.log(line);
    }

    fn pair_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        self.backend.pair_cost(fps)
    }

    fn low_search_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        self.backend.low_search_cost(fps)
    }

    fn enable_low_search(&mut self) -> Result<bool, String> {
        self.backend.enable_low_search()
    }

    fn cost_limited(&mut self, limited: bool, reason: &str) {
        self.backend.cost_limited(limited, reason)
    }

    fn hold_window(&mut self, label: &str) {
        self.backend.hold_window(label)
    }

    fn prior_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        self.backend.prior_cost(fps)
    }

    fn prior_note(&mut self) -> String {
        self.backend.prior_note()
    }

    fn retry_skip_share(&mut self) -> f64 {
        self.backend.retry_skip_share()
    }

    fn governor_cost(&mut self) -> Option<(f64, f64)> {
        self.backend.governor_cost()
    }
}
