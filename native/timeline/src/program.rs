//! The stream state machine of `FrameInterpolationShaderProgram` (FISP below;
//! line numbers refer to that file) without GL, Media3 or JNI.
//!
//! [`Program`] consumes [`Event`]s, one per FISP entry point, and reports
//! side effects as [`Action`]s through [`Host::emit`] in the order FISP
//! performs them. Calls whose result FISP needs immediately (engine creation,
//! render readiness, `retarget`, the renderer's drop counter) are [`Host`]
//! methods. FISP reads no clock: ladder time is output PTS.
//!
//! Textures are opaque ids. Input frames carry the caller's id; output
//! textures are slot ids of a modelled pool of [`OUTPUT_POOL_SIZE`] per size,
//! because a held pool stalls the pump and so changes when inputs are
//! credited and when the ladder reads drops.

use std::collections::VecDeque;

use crate::java;
use crate::limit;
use crate::rate::*;

/// One decoded input frame (`GlTextureInfo` plus its PTS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub id: u64,
    pub pts_us: i64,
    pub width: i32,
    pub height: i32,
}

/// A texture sent downstream: an owned pool slot or a forwarded input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texture {
    Slot(u32),
    Input(u64),
}

/// What an output shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    /// An unchanged source frame (passthrough or bypass).
    Source(u64),
    /// Engine output `k` of the current segment.
    Interpolated(i32),
}

/// Why an interpolating segment ended early (FISP 821-848).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BreakReason {
    Resolution {
        width: i32,
        height: i32,
    },
    NonIncreasing {
        delta_us: i64,
    },
    Interval {
        delta_us: i64,
    },
    /// `refined`: the segment was long enough to refine the source interval
    /// instead of counting an irregularity.
    Drift {
        drift_us: f64,
        refined: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// `inputListener.onReadyToAcceptInputFrame()`, one per credit.
    ReadyForInput,
    /// `inputListener.onInputFrameProcessed(texture)`: the input is returned.
    InputProcessed(u64),
    /// `inputListener.onFlush()`.
    Flushed,
    /// `outputListener.onOutputFrameAvailable`.
    Output {
        pts_us: i64,
        texture: Texture,
        content: Content,
    },
    /// `outputListener.onCurrentOutputStreamEnded()`.
    EndOfOutputStream,
    /// `NativeInterpolator.queueTexture` (FISP 802-817, 981-988).
    QueueToEngine { id: u64, pts_us: i64 },
    /// `NativeInterpolator.end`; the reason when a segment break caused it.
    EndEngine(Option<BreakReason>),
    /// `NativeInterpolator.destroy`.
    DestroyEngine,
    /// `statusListener.onSourceFrameRateDetected` (NaN: unknown).
    SourceRate(f64),
    /// `statusListener.onOutputRateChanged`.
    OutputRate(f64),
    /// `statusListener.onStatusChanged`, only when the text changed.
    Status { text: String, bypassed: bool },
    /// `fail()`: the `ErrorListener` receives this message, with the input PTS
    /// when the failure happened while queueing an input (FISP 380), else
    /// `C.TIME_UNSET` (`None`, FISP 425, 530).
    Error {
        message: String,
        pts_us: Option<i64>,
    },
}

/// Why `createWithBackend` produced no engine (FISP 937-948).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateError {
    /// It threw; Java's `getMessage()` (the text "null" for a null message).
    Threw(String),
    /// It returned handle 0.
    NoGraph,
}

/// The world outside the state machine.
pub trait Host {
    /// Receives every side effect, in order.
    fn emit(&mut self, action: Action);
    /// `NativeInterpolator.createWithBackend` for one segment; on success FISP
    /// then calls `setGeneratedLevel(generated_level)` when it is non-zero.
    /// `Ok` carries `enableTexturePath` (FISP 969): true queues live frames by
    /// texture, false through a CPU buffer, which changes the action order.
    fn create_engine(
        &mut self,
        width: i32,
        height: i32,
        source_fps: f64,
        target_fps: f64,
        generated_level: i32,
    ) -> Result<bool, CreateError>;
    /// `renderTexture`/`render(index)`: whether output `index` is ready (FISP
    /// 598-600). `Err` is a `RuntimeException` (its `getMessage()`), which
    /// fails the program (FISP 529, 1047).
    fn render(&mut self, index: i32) -> Result<bool, String>;
    /// `NativeInterpolator.retarget`: the new origin in microseconds after the
    /// segment's first source, or NaN if the engine cannot change rate. `Err`
    /// is a thrown exception and fails the program like `render`.
    fn retarget(&mut self, fps: f64, index: i32) -> Result<f64, String>;
    /// `renderedDrops.get()`; only called when [`Config::drops_counted`].
    fn drops(&mut self) -> i64;
    /// `Log.i` of the ladder's decisions. No side effect on the timeline.
    fn log(&mut self, _line: &str) {}
    /// The engine's predicted time per source pair at output rate `fps` and the
    /// source interval, both in microseconds; `None` while unmeasured or for an
    /// engine without a cost model (see [`LADDER_COST_MARGIN`]).
    fn pair_cost(&mut self, _fps: f64) -> Option<(f64, f64)> {
        None
    }
    /// [`pair_cost`](Self::pair_cost) with the engine's reduced motion search
    /// (analysis one octave lower); `None` when the engine does not
    /// offer it (GLES, NPU) or has no measurement.
    fn low_search_cost(&mut self, _fps: f64) -> Option<(f64, f64)> {
        None
    }
    /// Switches the engine to the reduced motion search; `Ok(false)`: not offered.
    fn enable_low_search(&mut self) -> Result<bool, String> {
        Ok(false)
    }
    /// Performance hint rule ([`limit::perf_hint_rule`]) at each ladder evaluation
    /// (segment start, every ladder window): `limited` with its reason. The engine latches the
    /// first `true` and opens its hint session. No side effect on the timeline.
    fn cost_limited(&mut self, _limited: bool, _reason: &str) {}
    /// One ladder window of a debug rung hold ([`Hold`]) ended; `label` names it
    /// (`hold_t=S`, seconds into the hold). The Vulkan frame path logs the per-pass GPU times
    /// of the window there. No side effect on the timeline.
    fn hold_window(&mut self, _label: &str) {}
    /// The ladder memory for stream `key` ([`Learned`]); the default is the
    /// process-wide store, so a new program (new surface, activity back from the background)
    /// starts from what an earlier one learned.
    fn learned(&mut self, key: LearnedKey) -> Learned {
        learned_get(key)
    }
    /// Stores the ladder memory for stream `key`.
    fn learn(&mut self, key: LearnedKey, value: &Learned) {
        learned_put(key, value);
    }
    /// The performance test's prediction for a rung while the engine has no measurement:
    /// pair and interval in microseconds as [`pair_cost`](Self::pair_cost), `None` without a
    /// stored result for this engine. Used by the cost cap only where `pair_cost` is `None`.
    fn prior_cost(&mut self, _fps: f64) -> Option<(f64, f64)> {
        None
    }
    /// Where [`prior_cost`](Self::prior_cost) comes from, for the log.
    fn prior_note(&mut self) -> String {
        String::from("performance test")
    }
    /// The predicted busy share over which a cost retry is skipped: FISP's
    /// [`LADDER_COST_RETRY_SKIP_SHARE`] by default, [`LADDER_COST_RETRY_SKIP_SHARE_WORKER`] where
    /// the prediction is the whole worker's (Vulkan frame path).
    fn retry_skip_share(&mut self) -> f64 {
        LADDER_COST_RETRY_SKIP_SHARE
    }
    /// The engine's cost governor: its average wall time per source pair at the
    /// current output rate and the source interval, both in microseconds; `None` without a governor
    /// (GLES engine) or before its first pair. Read only by the drop rule's one-stall hold, the one
    /// cost the NPU path has.
    fn governor_cost(&mut self) -> Option<(f64, f64)> {
        None
    }
}

/// Where a rung's cost in the cost cap came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CostSource {
    /// The engine's measured cost model (`Host::pair_cost`).
    Engine,
    /// The performance test (`Host::prior_cost`): the engine has no measurement yet.
    Prior,
    /// The worst ramp window kept when the drop rule left the rung (raised the other two).
    RampBound,
    /// The busy share measured at that rate earlier in this app process
    /// ([`Learned::measured`]): the engine has no measurement yet, read before the performance test.
    Measured,
}

/// Key of the ladder memory: what the engine cost depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LearnedKey {
    pub width: i32,
    pub height: i32,
    /// Source rate in millihertz (rounded).
    pub source_mhz: i64,
    pub generated_level: i32,
    pub reduced_search: bool,
}

/// What the ladder learned earlier in this playback, kept across segments and
/// programs of the same [`LearnedKey`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Learned {
    /// Cost rise per rung rate, `(fps, factor)`: the cost measured while the output ran at that
    /// rate over the cost measured at the rung below just before a clean-time step up to it.
    /// The cost model predicts every rate from what it measured at the current one (at Saver
    /// one generated output per pair, so the same cost at 60 as at 30 fps), and it rose when
    /// the output really ran there.
    pub rises: Vec<(f64, f64)>,
    /// The last interpolating rung rate that held [`LADDER_PROBATION_US`] without a rate change.
    pub stable_fps: Option<f64>,
    /// The busy share the engine measured at a rung rate, `(fps, share)`, when a cost
    /// retry or the cost verdict ended there (the worst ramp window kept as a bound, or the verdict
    /// median). The cost cap reads it in place of the performance test while the engine of a new
    /// segment has no measurement yet.
    pub measured: Vec<(f64, f64)>,
    /// Rung rates where the one cost retry against an unmeasured prediction ran.
    pub unmeasured_tries: Vec<f64>,
}

impl Learned {
    pub fn measured(&self, fps: f64) -> Option<f64> {
        self.measured
            .iter()
            .find(|m| (m.0 - fps).abs() < 0.01)
            .map(|m| m.1)
    }
    pub fn set_measured(&mut self, fps: f64, share: f64) {
        self.measured.retain(|m| (m.0 - fps).abs() >= 0.01);
        self.measured.push((fps, share));
    }
    pub fn tried_unmeasured(&self, fps: f64) -> bool {
        self.unmeasured_tries.iter().any(|f| (f - fps).abs() < 0.01)
    }
    pub fn rise(&self, fps: f64) -> f64 {
        self.rises
            .iter()
            .find(|r| (r.0 - fps).abs() < 0.01)
            .map_or(1.0, |r| r.1)
    }
    /// Sets the rise at `fps`; a factor of at most 1.0 removes it.
    pub fn set_rise(&mut self, fps: f64, factor: f64) {
        self.rises.retain(|r| (r.0 - fps).abs() >= 0.01);
        if factor > 1.0 {
            self.rises.push((fps, factor));
        }
    }
    fn describe(&self) -> String {
        let rises: Vec<String> = self
            .rises
            .iter()
            .map(|r| format!("{:.3} fps x{:.2}", r.0, r.1))
            .collect();
        let measured: Vec<String> = self
            .measured
            .iter()
            .map(|m| format!("{:.3} fps {:.2}", m.0, m.1))
            .collect();
        let tries: Vec<String> = self
            .unmeasured_tries
            .iter()
            .map(|f| format!("{f:.3} fps"))
            .collect();
        format!(
            "stable {}, cost rise [{}], measured busy share [{}], unmeasured try made [{}]",
            self.stable_fps
                .map_or_else(|| "none".to_string(), |f| format!("{f:.3} fps")),
            rises.join(", "),
            measured.join(", "),
            tries.join(", ")
        )
    }
}

static LEARNED: std::sync::Mutex<Vec<(LearnedKey, Learned)>> = std::sync::Mutex::new(Vec::new());

pub fn learned_get(key: LearnedKey) -> Learned {
    LEARNED
        .lock()
        .ok()
        .and_then(|m| m.iter().find(|e| e.0 == key).map(|e| e.1.clone()))
        .unwrap_or_default()
}

pub fn learned_put(key: LearnedKey, value: &Learned) {
    if let Ok(mut m) = LEARNED.lock() {
        match m.iter_mut().find(|e| e.0 == key) {
            Some(e) => e.1 = value.clone(),
            None => m.push((key, value.clone())),
        }
    }
}

/// Debug rung hold (`debug.smooth.hold_rung`, Vulkan frame path only): once the
/// output rate reaches `fps`, the ladder stays there for `duration_us` of output time, ignoring
/// every drop and cost step; once per program. `from_start` also starts each segment at that rung.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hold {
    pub fps: f64,
    pub duration_us: i64,
    pub from_start: bool,
}

impl Hold {
    /// `"<fps>,<seconds>"` or `"<fps>,<seconds>,start"`, both numbers positive; `None` otherwise
    /// (empty: the normal ladder).
    pub fn parse(value: &str) -> Option<Hold> {
        let parts: Vec<&str> = value.split(',').map(str::trim).collect();
        let (fps, seconds, from_start) = match parts.as_slice() {
            [fps, seconds] => (fps, seconds, false),
            [fps, seconds, "start"] => (fps, seconds, true),
            _ => return None,
        };
        let fps: f64 = fps
            .parse()
            .ok()
            .filter(|f: &f64| f.is_finite() && *f > 0.0)?;
        let seconds: f64 = seconds
            .parse()
            .ok()
            .filter(|s: &f64| s.is_finite() && *s > 0.0 && *s < 1e6)?;
        Some(Hold {
            fps,
            duration_us: (seconds * 1e6).round() as i64,
            from_start,
        })
    }
}

/// Constructor arguments of FISP (282-303) that affect timing.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub target_fps: f64,
    pub hdr: bool,
    /// Descending ladder rates; empty means `[target_fps]` (FISP 288).
    pub ladder_rates: Vec<f64>,
    /// `renderedDrops != null`: without it the ladder never ticks.
    pub drops_counted: bool,
    /// `InterpolationQuality.generatedLevel(quality)`, passed to the engine.
    pub generated_level: i32,
    /// `InterpolationQuality.reducedSearch(quality)` (Saver): every engine starts
    /// in the reduced motion search.
    pub reduced_search: bool,
}

/// FISP 121.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Detecting,
    Interpolating,
    Draining,
    Bypass,
}

/// One FISP entry point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// `setInputListener` (FISP 308-312): resets and re-grants credits.
    InputListenerSet,
    /// `queueInputFrame` (FISP 326-384).
    Input(Frame),
    /// `releaseOutputFrame` (FISP 387-403).
    ReleaseOutput(Texture),
    /// `signalEndOfCurrentInputStream` (FISP 406-429).
    EndOfInput,
    /// `flush` (FISP 432-460).
    Flush,
    /// `release` (FISP 463-503).
    Release,
}

/// FISP 137-156: a frame waiting to be emitted unchanged.
#[derive(Clone, Copy, Debug)]
enum Passthrough {
    /// Copied while pending; needs a free pool slot.
    Copy(Frame),
    /// A live input texture (bypass), forwarded as is.
    Input(Frame),
}

/// FISP 158-167 without GL storage. Retirement after a failure with adopted
/// outputs (FISP 1050-1058) is not modelled: it changes texture storage only.
#[derive(Clone, Copy, Debug)]
struct Slot {
    id: u32,
    width: i32,
    height: i32,
    in_use: bool,
}

pub struct Program {
    target_fps: f64,
    hdr: bool,
    ladder_rates: Vec<f64>,
    drops_counted: bool,
    generated_level: i32,
    reduced_search: bool,

    // Ladder (FISP 187-202).
    rungs: Vec<f64>,
    rung: usize,
    output_fps: f64,
    origin_index: i32,
    origin_us: f64,
    ladder_window_end_us: i64,
    ladder_settle_until_us: i64,
    ladder_start_settle: bool,
    /// The source rate is the output rate for any reason: a plain status is shown.
    plain_shown: bool,
    /// Cost verdict at the lowest interpolating rung: windows since the last rate
    /// change or segment start, and the predicted cost ratios (pair / interval) after the ramp.
    cost_windows: u32,
    cost_samples: Vec<f64>,
    /// Cost retry: windows at the source rate held by the cost, the current wait,
    /// failed retries, and whether the current rung is a retry still waiting for its verdict.
    cost_plain_windows: u32,
    cost_retry_wait_us: i64,
    cost_retry_failures: u32,
    cost_retry_active: bool,
    /// Reduced motion search: the stream size it was chosen for
    /// (kept across segments, so every new engine of that size starts in it),
    /// and whether the current engine runs it.
    low_search_size: Option<(i32, i32)>,
    low_search: bool,
    /// The current segment started after a segment break.
    start_after_break: bool,
    ladder_clean_since_us: i64,
    /// `C.TIME_UNSET` is `None`.
    ladder_up_at_us: Option<i64>,
    ladder_up_wait_us: i64,
    /// Consecutive windows over the drop limit, and those of them also heavy.
    ladder_bad_windows: u32,
    ladder_heavy_windows: u32,
    /// Output time of the last rate change or window with any drop (the wait's decay).
    ladder_quiet_since_us: i64,
    drops_seen: i64,
    /// Debug rung hold: its setting, its start and end output time while it
    /// runs, and whether it already ran.
    hold: Option<Hold>,
    hold_span_us: Option<(i64, i64)>,
    /// Output time of the hold's start or its last window (a segment start rebases the span on it).
    hold_last_us: i64,
    hold_done: bool,
    /// Ladder memory: the current stream's key and memory, the output time of the
    /// last rate change or segment start, and the last clean-time step up (its output time, the
    /// rung it came from and that rung's cost ratio then) until it passes or fails probation.
    learned_key: Option<LearnedKey>,
    learned: Learned,
    rate_since_us: i64,
    ladder_up_from: Option<(i64, usize, f64)>,
    /// The worst cost ratio of the ramp windows at the current rung (lowest
    /// interpolating rung, no window after the ramp yet), and the bound kept from it when the drop
    /// rule left that rung: `(fps, ratio)`, until the output runs at that rate again.
    ramp_worst: Option<f64>,
    ramp_bound: Option<(f64, f64)>,
    /// Source of the cost the last [`Program::cost_cap`] returned.
    cap_source: CostSource,

    // Pool (FISP 226-228).
    slots: Vec<Slot>,
    pool_width: i32,
    pool_height: i32,
    next_slot_id: u32,

    // Stream state (FISP 238-254).
    mode: Mode,
    pending: VecDeque<Frame>,
    passthrough: VecDeque<Passthrough>,
    forwarded_inputs: Vec<u64>,
    input_credits: i32,
    input_ended: bool,
    has_accepted_input: bool,
    last_accepted_input_pts_us: i64,
    irregularities: i32,
    refined_interval_us: f64,
    refinement_frames: i32,

    // Segment state (FISP 257-270).
    engine_live: bool,
    /// `gpuTexturePath` (FISP 258).
    texture_path: bool,
    source_fps: f64,
    source_interval_us: f64,
    segment_width: i32,
    segment_height: i32,
    segment_first_pts_us: i64,
    segment_frame_count: i32,
    last_queued_pts_us: i64,
    next_output_index: i32,
    frames_ahead: VecDeque<i64>,

    last_status: Option<String>,
    failed: bool,
    released: bool,
}

impl Program {
    /// FISP 282-303. Emits `SourceRate(NaN)` and the first status.
    pub fn new(config: Config, host: &mut impl Host) -> Self {
        let ladder_rates = if config.ladder_rates.is_empty() {
            vec![config.target_fps]
        } else {
            config.ladder_rates
        };
        let mut p = Program {
            target_fps: config.target_fps,
            hdr: config.hdr,
            ladder_rates,
            drops_counted: config.drops_counted,
            generated_level: config.generated_level,
            reduced_search: config.reduced_search,
            rungs: Vec::new(),
            rung: 0,
            output_fps: config.target_fps,
            origin_index: 0,
            origin_us: 0.0,
            ladder_window_end_us: 0,
            ladder_settle_until_us: 0,
            ladder_start_settle: false,
            plain_shown: false,
            cost_windows: 0,
            cost_samples: Vec::new(),
            cost_plain_windows: 0,
            cost_retry_wait_us: LADDER_COST_RETRY_US,
            cost_retry_failures: 0,
            cost_retry_active: false,
            low_search_size: None,
            low_search: false,
            start_after_break: false,
            ladder_clean_since_us: 0,
            ladder_up_at_us: None,
            ladder_up_wait_us: LADDER_UP_WAIT_US,
            ladder_bad_windows: 0,
            ladder_heavy_windows: 0,
            ladder_quiet_since_us: 0,
            drops_seen: 0,
            hold: None,
            hold_span_us: None,
            hold_last_us: 0,
            hold_done: false,
            learned_key: None,
            learned: Learned::default(),
            rate_since_us: 0,
            ladder_up_from: None,
            ramp_worst: None,
            ramp_bound: None,
            cap_source: CostSource::Engine,
            slots: Vec::new(),
            pool_width: 0,
            pool_height: 0,
            next_slot_id: 0,
            mode: Mode::Detecting,
            pending: VecDeque::new(),
            passthrough: VecDeque::new(),
            forwarded_inputs: Vec::new(),
            input_credits: 0,
            input_ended: false,
            has_accepted_input: false,
            last_accepted_input_pts_us: 0,
            irregularities: 0,
            refined_interval_us: f64::NAN,
            refinement_frames: 0,
            engine_live: false,
            texture_path: false,
            source_fps: 0.0,
            source_interval_us: 0.0,
            segment_width: 0,
            segment_height: 0,
            segment_first_pts_us: 0,
            segment_frame_count: 0,
            last_queued_pts_us: 0,
            next_output_index: 0,
            frames_ahead: VecDeque::new(),
            last_status: None,
            failed: false,
            released: false,
        };
        p.reset_stream_state(host);
        if p.hdr {
            p.set_status(
                host,
                "HDR video: interpolation bypassed, playing unchanged".into(),
                true,
            );
        } else {
            p.set_status(host, "Waiting for video".into(), false);
        }
        p
    }

    pub fn handle(&mut self, host: &mut impl Host, event: Event) {
        match event {
            Event::InputListenerSet => {
                self.input_credits = 0;
                self.grant_input_credits(host);
            }
            Event::Input(frame) => self.queue_input_frame(host, frame),
            Event::ReleaseOutput(texture) => self.release_output_frame(host, texture),
            Event::EndOfInput => self.signal_end_of_input(host),
            Event::Flush => self.flush(host),
            Event::Release => self.release(host),
        }
    }

    /// Sets the debug rung hold ([`Hold`]); `None`: the normal ladder. Call before the
    /// first input.
    pub fn set_hold(&mut self, host: &mut impl Host, hold: Option<Hold>) {
        self.hold = hold;
        if let Some(h) = hold {
            host.log(&format!(
                "Rung hold set (debug.smooth.hold_rung): {:.3} fps for {} ms once reached{}, drop and cost steps ignored meanwhile",
                h.fps,
                h.duration_us / 1000,
                if h.from_start { ", every segment starts at that rung" } else { "" }
            ));
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn rung(&self) -> usize {
        self.rung
    }
    pub fn rungs(&self) -> &[f64] {
        &self.rungs
    }
    pub fn output_fps(&self) -> f64 {
        self.output_fps
    }
    pub fn source_fps(&self) -> f64 {
        self.source_fps
    }
    pub fn ladder_up_wait_us(&self) -> i64 {
        self.ladder_up_wait_us
    }
    pub fn irregularities(&self) -> i32 {
        self.irregularities
    }
    pub fn refined_interval_us(&self) -> f64 {
        self.refined_interval_us
    }
    pub fn refinement_frames(&self) -> i32 {
        self.refinement_frames
    }
    pub fn input_credits(&self) -> i32 {
        self.input_credits
    }
    pub fn next_output_index(&self) -> i32 {
        self.next_output_index
    }
    pub fn segment_first_pts_us(&self) -> i64 {
        self.segment_first_pts_us
    }
    pub fn is_failed(&self) -> bool {
        self.failed
    }
    /// Whether input `id` still waits here (pending detection or
    /// passthrough), so a later action will queue or show it.
    pub fn holds(&self, id: u64) -> bool {
        self.pending.iter().any(|f| f.id == id)
            || self
                .passthrough
                .iter()
                .any(|p| matches!(p, Passthrough::Copy(f) | Passthrough::Input(f) if f.id == id))
    }

    /// FISP 648-650: segment start plus the rate origin plus a rounded multiple
    /// of the output frame duration. The rounded value is non-negative in
    /// practice, where `Math.round` and Rust's `round` agree; [`java::round`]
    /// keeps negative ties exact too.
    pub fn output_pts_us(&self, output_index: i32) -> i64 {
        self.segment_first_pts_us.wrapping_add(java::round(
            self.origin_us
                + output_index.wrapping_sub(self.origin_index) as f64 * 1_000_000.0
                    / self.output_fps,
        ))
    }

    /// FISP 629-631: the next output would pass the last real input.
    pub fn is_segment_drained(&self) -> bool {
        self.output_pts_us(self.next_output_index) > self.last_queued_pts_us
    }

    // Entry points

    /// FISP 326-384.
    fn queue_input_frame(&mut self, host: &mut impl Host, frame: Frame) {
        if self.input_credits > 0 {
            self.input_credits -= 1;
        } // else FISP logs "Input queued without capacity" and goes on.
        if self.released || self.failed || self.input_ended {
            host.emit(Action::InputProcessed(frame.id));
            return;
        }
        if self.has_accepted_input && frame.pts_us <= self.last_accepted_input_pts_us {
            host.emit(Action::InputProcessed(frame.id));
            self.grant_input_credits(host);
            return;
        }
        self.has_accepted_input = true;
        self.last_accepted_input_pts_us = frame.pts_us;
        let result = match self.mode {
            Mode::Bypass => {
                self.passthrough.push_back(Passthrough::Input(frame));
                Ok(())
            }
            Mode::Interpolating => match self.segment_break_reason(&frame) {
                None => {
                    self.queue_to_engine(host, frame);
                    Ok(())
                }
                Some(reason) => {
                    host.emit(Action::EndEngine(Some(reason)));
                    self.mode = Mode::Draining;
                    self.add_pending(host, frame);
                    Ok(())
                }
            },
            Mode::Draining => {
                self.add_pending(host, frame);
                Ok(())
            }
            Mode::Detecting => {
                self.add_pending(host, frame);
                if self.pending.len() >= MAX_PENDING_FRAMES {
                    self.try_start_segment(host, false)
                } else {
                    Ok(())
                }
            }
        };
        // FISP 379-382: fail with the input PTS, no pump.
        if let Err(message) = result {
            return self.fail(host, message, Some(frame.pts_us));
        }
        self.pump(host);
    }

    /// FISP 387-403. An unknown texture is ignored (FISP logs it).
    fn release_output_frame(&mut self, host: &mut impl Host, texture: Texture) {
        if self.released {
            return;
        }
        match texture {
            Texture::Slot(id) => {
                if let Some(i) = self.slots.iter().position(|s| s.id == id) {
                    self.slots[i].in_use = false;
                    if self.stale(&self.slots[i]) {
                        self.slots.remove(i);
                    }
                }
            }
            Texture::Input(id) => {
                if let Some(i) = self.forwarded_inputs.iter().position(|&f| f == id) {
                    self.forwarded_inputs.remove(i);
                    host.emit(Action::InputProcessed(id));
                }
            }
        }
        self.pump(host);
    }

    /// FISP 406-429.
    fn signal_end_of_input(&mut self, host: &mut impl Host) {
        if self.released || self.failed {
            return;
        }
        self.input_ended = true;
        match self.mode {
            Mode::Detecting => {
                if let Err(message) = self.finalize_pending(host) {
                    return self.fail(host, message, None);
                }
            }
            Mode::Interpolating => {
                host.emit(Action::EndEngine(None));
                self.mode = Mode::Draining;
            }
            Mode::Draining | Mode::Bypass => {}
        }
        self.pump(host);
    }

    /// FISP 432-460. Keeps the rung, the up wait, the refinement, the last
    /// status and the last segment's rungs/output rate/origin (the next
    /// segment start resets those three). Emits no output.
    fn flush(&mut self, host: &mut impl Host) {
        self.start_after_break = false;
        if self.released {
            return;
        }
        self.destroy_engine(host);
        self.pending.clear();
        self.passthrough.clear();
        self.forwarded_inputs.clear();
        let (w, h) = (self.pool_width, self.pool_height);
        self.slots.retain_mut(|s| {
            s.in_use = false;
            s.width == w && s.height == h
        });
        self.reset_stream_state(host);
        self.failed = false;
        self.input_credits = 0;
        host.emit(Action::Flushed);
        self.grant_input_credits(host);
    }

    /// FISP 463-503.
    fn release(&mut self, host: &mut impl Host) {
        if self.released {
            return;
        }
        self.released = true;
        self.destroy_engine(host);
        self.pending.clear();
        self.passthrough.clear();
        self.forwarded_inputs.clear();
        self.slots.clear();
    }

    // Output pump

    /// FISP 508-544: passthrough frames first (they precede any active
    /// segment in time), then segment outputs; a drained segment is finished
    /// and the loop goes on. A failure ends the pump without granting credits.
    fn pump(&mut self, host: &mut impl Host) {
        if self.released || self.failed {
            return;
        }
        let mut progress = true;
        while progress {
            if !self.passthrough.is_empty() {
                progress = self.emit_passthrough_frame(host);
            } else if matches!(self.mode, Mode::Interpolating | Mode::Draining) {
                progress = match self.emit_interpolated_frame(host) {
                    Ok(progress) => progress,
                    Err(message) => return self.fail(host, message, None),
                };
                if !progress && self.mode == Mode::Draining && self.is_segment_drained() {
                    if let Err(message) = self.finish_segment(host) {
                        return self.fail(host, message, None);
                    }
                    progress = true;
                }
            } else {
                progress = false;
            }
        }
        self.maybe_end_output_stream(host);
        self.grant_input_credits(host);
    }

    /// FISP 551-571.
    fn emit_passthrough_frame(&mut self, host: &mut impl Host) -> bool {
        match *self.passthrough.front().expect("pump checked") {
            Passthrough::Input(frame) => {
                self.passthrough.pop_front();
                self.forwarded_inputs.push(frame.id);
                host.emit(Action::Output {
                    pts_us: frame.pts_us,
                    texture: Texture::Input(frame.id),
                    content: Content::Source(frame.id),
                });
                true
            }
            Passthrough::Copy(frame) => {
                self.ensure_output_pool(frame.width, frame.height);
                let Some(i) = self.find_free_slot() else {
                    return false;
                };
                self.passthrough.pop_front();
                self.slots[i].in_use = true;
                host.emit(Action::Output {
                    pts_us: frame.pts_us,
                    texture: Texture::Slot(self.slots[i].id),
                    content: Content::Source(frame.id),
                });
                true
            }
        }
    }

    /// FISP 573-627. `Err` is an exception: the host's (render, retarget) or
    /// FISP's own `IllegalStateException` (FISP 605, 608).
    /// NPU backend polling (FISP 618-620) is not modelled.
    fn emit_interpolated_frame(&mut self, host: &mut impl Host) -> Result<bool, String> {
        let mut pts_us = self.output_pts_us(self.next_output_index);
        // Never extrapolate beyond the last real input frame.
        if pts_us > self.last_queued_pts_us {
            return Ok(false);
        }
        if self.mode == Mode::Interpolating && self.ladder_tick(host, pts_us)? {
            // The step moved this output to the next source frame.
            pts_us = self.output_pts_us(self.next_output_index);
            if pts_us > self.last_queued_pts_us {
                return Ok(false);
            }
        }
        self.ensure_output_pool(self.segment_width, self.segment_height);
        let Some(i) = self.find_free_slot() else {
            return Ok(false);
        };
        if !host.render(self.next_output_index)? {
            if self.mode == Mode::Draining {
                return Err(format!(
                    "Native render failed after end at output {}",
                    self.next_output_index
                ));
            }
            if self.frames_ahead.len() >= MAX_FRAMES_AHEAD {
                return Err(format!(
                    "Native render needs more than {MAX_FRAMES_AHEAD} future frames"
                ));
            }
            return Ok(false);
        }
        self.slots[i].in_use = true;
        let index = self.next_output_index;
        self.next_output_index = self.next_output_index.wrapping_add(1);
        let next_pts_us = self.output_pts_us(self.next_output_index);
        while self
            .frames_ahead
            .front()
            .is_some_and(|&pts| pts < next_pts_us)
        {
            self.frames_ahead.pop_front();
        }
        host.emit(Action::Output {
            pts_us,
            texture: Texture::Slot(self.slots[i].id),
            content: Content::Interpolated(index),
        });
        Ok(true)
    }

    /// FISP 633-642: once everything is emitted after end of input, ends the
    /// output stream and resets for the next one, clearing the refinement.
    fn maybe_end_output_stream(&mut self, host: &mut impl Host) {
        if self.input_ended
            && !matches!(self.mode, Mode::Interpolating | Mode::Draining)
            && self.pending.is_empty()
            && self.passthrough.is_empty()
        {
            host.emit(Action::EndOfOutputStream);
            self.reset_stream_state(host);
            self.refined_interval_us = f64::NAN;
            self.refinement_frames = 0;
        }
    }

    // Frame rate ladder

    /// FISP 674-691: the new segment starts at the stream's current rung. The
    /// output rate starts at the target even when rung 0 is a snapped multiple
    /// (59.94 for 29.97): the engine was created at the target.
    fn start_ladder(&mut self, host: &mut impl Host, fps: f64) -> Result<(), String> {
        self.rungs = rungs_for(&self.ladder_rates, fps);
        self.origin_index = 0;
        self.origin_us = 0.0;
        self.output_fps = self.target_fps;
        self.ladder_window_end_us = self.segment_first_pts_us;
        self.ladder_settle_until_us = self.segment_first_pts_us.wrapping_add(LADDER_SETTLE_US);
        self.ladder_clean_since_us = self.ladder_settle_until_us;
        self.ladder_quiet_since_us = self.ladder_settle_until_us;
        self.ladder_up_at_us = None;
        // The cost verdict starts again: a new engine ramps up like a rate change.
        self.cost_windows = 0;
        self.cost_samples.clear();
        // The bad and heavy windows in a row are kept across a segment restart: on an
        // overloaded device the stream restarts every few seconds, and
        // a count that restarts with it would never reach the source rate.
        self.drops_seen = if self.drops_counted { host.drops() } else { 0 };
        self.rung = self.rung.min(self.rungs.len() - 1);
        self.rate_since_us = self.segment_first_pts_us;
        self.ladder_up_from = None;
        let laddered = self.drops_counted && self.rungs.len() >= 2;
        self.learned = match self.learned_key {
            Some(key) if laddered => host.learned(key),
            _ => Learned::default(),
        };
        host.log(&format!(
            "Frame rate ladder {:?} (display rates {:?}, drops {}), rung {}",
            self.rungs,
            self.ladder_rates,
            if self.drops_counted {
                "counted"
            } else {
                "not counted"
            },
            self.rung
        ));
        if laddered && self.learned != Learned::default() {
            host.log(&format!(
                "Ladder memory of this playback: {}",
                self.learned.describe()
            ));
        }
        self.ramp_worst = None;
        let mut reason = String::from("kept from the previous segment");
        // The log line of the start rung names where it came from.
        let mut source = String::from(if self.rung == 0 {
            "top rung"
        } else {
            "kept from the previous segment"
        });
        // A hold running across a segment start (seek, segment break) keeps the time it had left
        // at its last window, counted from the new segment's first output.
        if let Some((start_us, end_us)) = self.hold_span_us {
            let first = self.segment_first_pts_us;
            let done_us = self.hold_last_us.wrapping_sub(start_us);
            let left_us = end_us.wrapping_sub(self.hold_last_us).max(0);
            self.hold_span_us = Some((first.wrapping_sub(done_us), first.wrapping_add(left_us)));
            self.hold_last_us = first;
            host.log(&format!(
                "Rung hold continues from {first} us: {} ms left",
                left_us / 1000
            ));
        }
        if let Some(step) = self.hold_start_rung() {
            reason = String::from("rung hold (debug.smooth.hold_rung)");
            source = reason.clone();
            self.rung = step;
        } else if laddered {
            // A segment starts at the last stable rung learned in this
            // playback when it is lower than the kept rung (a new program starts at rung 0).
            let last = self.rungs.len() - 1;
            if let Some((i, fps)) = self
                .learned
                .stable_fps
                .and_then(|f| self.rung_of(f).map(|i| (i, f)))
            {
                if i > self.rung && i < last {
                    reason = format!(
                        "learned earlier in this playback: {fps:.3} fps held {} ms",
                        LADDER_PROBATION_US / 1000
                    );
                    source = format!("ladder memory ({reason})");
                    self.rung = i;
                }
            }
            // The cost cap uses the learned rises above the start rung, the
            // performance test while the engine has no measurement and a kept ramp bound.
            match self.cost_cap(host, self.rung) {
                Some((cap, pair_us, interval_us)) => {
                    let what = self.cost_source_text(host);
                    if cap >= self.rung && cap > 0 {
                        reason = self.cap_reason(host, cap, pair_us, interval_us);
                        source = format!("{what}: {:.1} ms per source pair, busy share {:.2}", pair_us / 1000.0, limit::busy_share(pair_us, interval_us));
                        self.rung = cap;
                    } else {
                        source = format!("{source}, fits by {what} ({:.1} ms per source pair at rung {cap})", pair_us / 1000.0);
                    }
                }
                None => source = format!("{source}, no cost known yet (engine unmeasured, no performance test prediction)"),
            }
        }
        // A segment start that restores the source rate during a cost retry ends it as failed:
        // set_rate sees no rate change then.
        if self.cost_retry_active && self.rung + 1 == self.rungs.len() {
            self.cost_retry_active = false;
            self.cost_retry_failed(host);
        }
        // Restoring a kept rung is not a rate change: the windows in a row stay.
        let counts = (self.ladder_bad_windows, self.ladder_heavy_windows);
        if self.rung > 0 && !self.set_rate(host, self.rung, self.segment_first_pts_us, &reason)? {
            self.rung = 0;
        }
        (self.ladder_bad_windows, self.ladder_heavy_windows) = counts;
        self.ladder_start_settle = true;
        if laddered {
            host.log(&format!(
                "Segment start rung {} ({:.3} fps) of {:?}: {source}",
                self.rung,
                self.rungs
                    .get(self.rung)
                    .copied()
                    .unwrap_or(self.output_fps),
                self.rungs
            ));
        }
        self.maybe_start_hold(host, self.segment_first_pts_us);
        self.report_cost_limit(host);
        Ok(())
    }

    /// A rung's cost for the cost cap: the engine's measured prediction, else the
    /// performance test's, raised to the ramp bound kept at that rate. `None` when neither exists
    /// and no bound is kept. Sets [`Self::cap_source`] for the caller's log.
    fn rung_cost(&mut self, host: &mut impl Host, fps: f64) -> Option<(f64, f64)> {
        let (cost, mut source) = match host.pair_cost(fps) {
            Some(c) => (Some(c), CostSource::Engine),
            // A busy share measured at this rate earlier in this app process comes
            // before the performance test, and one measured at a lower rate is a floor here. Only
            // where the host has a prediction: a backend without one (NPU) shares the memory key but
            // not the GPU's costs.
            None => {
                let interval_us = self.source_interval_us;
                let prior = host.prior_cost(fps);
                let floor = self
                    .learned
                    .measured
                    .iter()
                    .filter(|m| m.0 <= fps + 0.01)
                    .map(|m| m.1)
                    .fold(None, |a: Option<f64>, s| Some(a.map_or(s, |a| a.max(s))));
                match (prior, self.learned.measured(fps), floor) {
                    (None, _, _) => (None, CostSource::Prior),
                    _ if interval_us <= 0.0 => (prior, CostSource::Prior),
                    (Some(_), Some(share), _) => (
                        Some((share * interval_us, interval_us)),
                        CostSource::Measured,
                    ),
                    (Some(p), None, Some(share)) if p.0 < share * p.1 => (
                        Some((share * interval_us, interval_us)),
                        CostSource::Measured,
                    ),
                    _ => (prior, CostSource::Prior),
                }
            }
        };
        // The bound also holds every higher rate: a rate that dropped at its ramp cost makes a
        // higher one cost at least as much, whatever the engine model predicts there now.
        // Otherwise a model that fits a higher rate lets the cap skip over the bounded rung.
        let cost = match self.ramp_bound.filter(|b| b.0 <= fps + 0.01) {
            Some((_, ratio)) => {
                let (pair_us, interval_us) = cost.unwrap_or((0.0, self.source_interval_us));
                if ratio * interval_us > pair_us {
                    source = CostSource::RampBound;
                }
                Some((pair_us.max(ratio * interval_us), interval_us))
            }
            None => cost,
        };
        self.cap_source = source;
        cost
    }

    /// What [`Self::cap_source`] names, for the log.
    fn cost_source_text(&mut self, host: &mut impl Host) -> String {
        match self.cap_source {
            CostSource::Engine => String::from("engine cost model"),
            CostSource::Prior => format!("performance test prediction ({})", host.prior_note()),
            CostSource::RampBound => {
                String::from("worst ramp window kept when the drop rule left that rate")
            }
            CostSource::Measured => {
                String::from("cost measured earlier in this app process, ladder memory")
            }
        }
    }

    /// [`cost_reason`] plus the cost's source when it is not the engine's model.
    fn cap_reason(
        &mut self,
        host: &mut impl Host,
        step: usize,
        pair_us: f64,
        interval_us: f64,
    ) -> String {
        let reason = cost_reason(step, self.rungs.len(), pair_us, interval_us);
        match self.cap_source {
            CostSource::Engine => reason,
            _ => format!("{reason} ({})", self.cost_source_text(host)),
        }
    }

    /// The drop rule leaves the lowest interpolating rung: when only ramp windows
    /// measured it, the worst of them is kept as that rate's cost bound, so a clean-time step up
    /// back there is held until a cost retry measures it again.
    fn keep_ramp_bound(&mut self, host: &mut impl Host, pts_us: i64) {
        let last = self.rungs.len().saturating_sub(1);
        if last == 0 || self.rung + 1 != last || !self.cost_samples.is_empty() {
            return;
        }
        let Some(ratio) = self.ramp_worst else { return };
        self.ramp_bound = Some((self.output_fps, ratio));
        let interval_ms = self.source_interval_us / 1000.0;
        host.log(&format!(
            "Ladder keeps the worst ramp window as the cost at {:.3} fps at {pts_us} us: {:.1} ms per source pair (busy share {ratio:.2}), no window after the ramp measured it; a step up there waits for a cost retry",
            self.output_fps,
            ratio * interval_ms
        ));
        self.remember_measured(host, ratio);
    }

    /// Keeps the busy share the engine measured at the current rate in the ladder memory, so a
    /// later segment or video of this stream reads it before the performance test.
    fn remember_measured(&mut self, host: &mut impl Host, share: f64) {
        if self.learned_key.is_none()
            || self
                .learned
                .measured(self.output_fps)
                .is_some_and(|m| (m - share).abs() < 1e-9)
        {
            return;
        }
        self.learned.set_measured(self.output_fps, share);
        self.store_learned(host);
        host.log(&format!(
            "Ladder memory keeps the measured busy share {share:.2} at {:.3} fps ({:.1} ms per source pair) for this stream size",
            self.output_fps,
            share * self.source_interval_us / 1000.0
        ));
    }

    /// Index of the rung with rate `fps` (within 0.01).
    fn rung_of(&self, fps: f64) -> Option<usize> {
        self.rungs.iter().position(|&r| (r - fps).abs() < 0.01)
    }

    fn store_learned(&mut self, host: &mut impl Host) {
        if let Some(key) = self.learned_key {
            host.learn(key, &self.learned);
        }
    }

    /// The current rung's predicted cost ratio (pair over interval), `None` while unmeasured.
    fn own_cost_ratio(&mut self, host: &mut impl Host) -> Option<f64> {
        host.pair_cost(self.output_fps)
            .filter(|c| c.1 > 0.0)
            .map(|c| c.0 / c.1)
    }

    /// The current rung's costs for the drop rule's one-stall hold: whether one is over
    /// [`LADDER_COST_MARGIN`] of the source interval, whether any is known, and their text.
    /// Leaves [`Self::cap_source`] unchanged.
    fn stall_cost(&mut self, host: &mut impl Host) -> (bool, bool, String) {
        let saved = self.cap_source;
        let fps = self.output_fps;
        let mut over = false;
        let mut parts = Vec::new();
        if let Some((pair_us, interval_us)) = self.rung_cost(host, fps).filter(|c| c.1 > 0.0) {
            over |= pair_us > LADDER_COST_MARGIN * interval_us;
            parts.push(format!(
                "{:.1} ms per source pair at {fps:.3} fps by the {}, budget {:.1} ms",
                pair_us / 1000.0,
                self.cost_source_text(host),
                LADDER_COST_MARGIN * interval_us / 1000.0
            ));
        }
        self.cap_source = saved;
        if let Some((pair_us, interval_us)) = host.governor_cost().filter(|c| c.1 > 0.0) {
            over |= pair_us > LADDER_COST_MARGIN * interval_us;
            parts.push(format!(
                "governor average {:.1} ms per source pair at {fps:.3} fps, budget {:.1} ms",
                pair_us / 1000.0,
                LADDER_COST_MARGIN * interval_us / 1000.0
            ));
        }
        if parts.is_empty() {
            return (
                false,
                false,
                format!("no engine, memory, performance test or governor cost at {fps:.3} fps"),
            );
        }
        (over, true, parts.join("; "))
    }

    /// The rung a segment starts at for the debug hold: while the hold runs, or
    /// before it ran with `from_start`; `None` otherwise or when no rung has the hold's rate.
    fn hold_start_rung(&self) -> Option<usize> {
        let hold = self
            .hold
            .filter(|h| !self.hold_done && (self.hold_span_us.is_some() || h.from_start))?;
        if !self.drops_counted || self.rungs.len() < 2 {
            return None;
        }
        self.rungs.iter().position(|&r| (r - hold.fps).abs() < 0.01)
    }

    /// Starts the debug hold when the output rate is now the hold's, once.
    fn maybe_start_hold(&mut self, host: &mut impl Host, pts_us: i64) {
        let Some(hold) = self.hold else { return };
        if self.hold_done
            || self.hold_span_us.is_some()
            || !self.drops_counted
            || (self.output_fps - hold.fps).abs() >= 0.01
        {
            return;
        }
        let end_us = pts_us.wrapping_add(hold.duration_us);
        self.hold_span_us = Some((pts_us, end_us));
        self.hold_last_us = pts_us;
        host.log(&format!(
            "Rung hold start at {pts_us} us: {:.3} fps until {end_us} us ({} ms), drop and cost steps ignored",
            self.output_fps,
            hold.duration_us / 1000
        ));
    }

    /// Performance hint rule: reduced search active, or the top rung's measured
    /// cost over the budget; passed to the host after every cost evaluation of the ladder.
    fn report_cost_limit(&mut self, host: &mut impl Host) {
        let Some(&top) = self.rungs.first() else {
            return;
        };
        let cost = host.pair_cost(top);
        let limited = limit::perf_hint_rule(self.low_search, cost);
        let reason = match cost {
            _ if self.low_search => String::from("reduced motion search active"),
            Some((pair_us, interval_us)) => format!(
                "{:.1} ms per source pair at {top:.3} fps, budget {:.1} ms",
                pair_us / 1000.0,
                LADDER_COST_MARGIN * interval_us / 1000.0
            ),
            None => format!("no measured cost at {top:.3} fps yet"),
        };
        host.cost_limited(limited, &reason);
    }

    /// FISP 697-739: reads the drops of the last window at output `pts_us` and
    /// steps the rate down or up. Returns whether the rate changed.
    fn ladder_tick(&mut self, host: &mut impl Host, pts_us: i64) -> Result<bool, String> {
        if !self.drops_counted || self.rungs.len() < 2 || pts_us < self.ladder_window_end_us {
            return Ok(false);
        }
        let drops = host.drops();
        let delta = drops.wrapping_sub(self.drops_seen);
        self.drops_seen = drops;
        self.ladder_window_end_us = pts_us.wrapping_add(LADDER_WINDOW_US);
        let settling = pts_us < self.ladder_settle_until_us;
        host.log(&format!(
            "Ladder window at {pts_us} us: renderer drops={delta} (total {drops}), rung {} of {:?}, {:.3} fps{}",
            self.rung,
            self.rungs,
            self.output_fps,
            if settling { ", settling" } else { "" }
        ));
        // Measured cost first: no drops needed to leave a rung the
        // engine cannot sustain.
        let cap = self.cost_cap(host, self.rung);
        let cap_source = self.cap_source;
        self.report_cost_limit(host);
        // Debug rung hold: no step of any kind until it ends; each window logs its
        // drops and the predicted cost at the held rate, and the host its per-pass times.
        if let Some((start_us, end_us)) = self.hold_span_us {
            if pts_us < end_us {
                self.hold_last_us = pts_us;
                // Drops still restart the clean and quiet times, so no step up or wait decay
                // follows the hold sooner than it would without it.
                if delta > 0 {
                    self.ladder_clean_since_us = pts_us;
                    self.ladder_quiet_since_us = pts_us;
                }
                let into = format!("{:.1}", pts_us.wrapping_sub(start_us) as f64 / 1e6);
                let cost = match host.pair_cost(self.output_fps) {
                    Some((pair_us, interval_us)) => format!(
                        "{:.1} ms per source pair at {:.3} fps, budget {:.1} ms",
                        pair_us / 1000.0,
                        self.output_fps,
                        LADDER_COST_MARGIN * interval_us / 1000.0
                    ),
                    None => format!("no measured cost at {:.3} fps", self.output_fps),
                };
                host.log(&format!("Rung hold window at {pts_us} us ({into} s into the hold): renderer drops={delta}, {cost}"));
                host.hold_window(&format!("hold_t={into}"));
                return Ok(false);
            }
            self.hold_span_us = None;
            self.hold_done = true;
            host.log(&format!(
                "Rung hold end at {pts_us} us after {} ms at {:.3} fps: the ladder decides again from this window",
                pts_us.wrapping_sub(start_us) / 1000,
                self.output_fps
            ));
        }
        let last = self.rungs.len() - 1;
        self.learn_from_window(host, pts_us, last);
        let verdict = self.cost_verdict(host);
        // The worst ramp window at the lowest interpolating rung, kept as a bound if
        // the drop rule leaves it before a window after the ramp measured it.
        if self.rung + 1 == last && self.cost_samples.is_empty() {
            if let Some(ratio) = self.own_cost_ratio(host) {
                self.ramp_worst = Some(self.ramp_worst.map_or(ratio, |w| w.max(ratio)));
            }
        }
        self.cap_source = cap_source;
        if let Some((cap, pair_us, interval_us)) = cap {
            if cap > self.rung && cap < last {
                let reason = self.cap_reason(host, cap, pair_us, interval_us);
                self.ladder_up_at_us = None;
                return self.set_rate(host, cap, pts_us, &reason);
            }
            if cap > self.rung {
                // Ending interpolation is judged at the lowest interpolating rung itself, from
                // a window of measurements after the ramp, not from one reading.
                let budget_ms = LADDER_COST_MARGIN * interval_us / 1000.0;
                if self.rung + 1 < last {
                    let reason = format!(
                        "{COST_REASON} {:.1} ms per source pair at the lowest interpolating rung, budget {budget_ms:.1} ms: judged there",
                        pair_us / 1000.0
                    );
                    self.ladder_up_at_us = None;
                    return self.set_rate(host, last - 1, pts_us, &reason);
                }
                let samples_ms: Vec<String> = self
                    .cost_samples
                    .iter()
                    .map(|r| format!("{:.1}", r * interval_us / 1000.0))
                    .collect();
                match verdict {
                    Some(median) if median > LADDER_COST_MARGIN => {
                        let reason = format!(
                            "{COST_REASON} {:.1} ms per source pair at the lowest interpolating rung (median of [{}] ms), budget {budget_ms:.1} ms",
                            median * interval_us / 1000.0,
                            samples_ms.join(", ")
                        );
                        self.ladder_up_at_us = None;
                        self.remember_measured(host, median);
                        return self.set_rate(host, last, pts_us, &reason);
                    }
                    _ => host.log(&format!(
                        "Cost check at {pts_us} us: {:.1} ms per source pair at {:.3} fps (busy share {:.2}), budget {budget_ms:.1} ms, {}",
                        pair_us / 1000.0,
                        self.rungs[last - 1],
                        limit::busy_share(pair_us, interval_us),
                        match verdict {
                            Some(median) => format!("median {:.1} ms of [{}] fits", median * interval_us / 1000.0, samples_ms.join(", ")),
                            None if self.cost_windows <= LADDER_COST_RAMP_WINDOWS => {
                                format!("ramp window {} of {LADDER_COST_RAMP_WINDOWS} ignored", self.cost_windows)
                            }
                            None => format!("{} of {LADDER_COST_VERDICT_WINDOWS} windows measured", self.cost_samples.len()),
                        }
                    )),
                }
            }
        }
        if self.cost_retry_active {
            if let (Some(median), Some((_, interval_us))) =
                (verdict, host.pair_cost(self.rungs[last - 1]))
            {
                if median <= LADDER_COST_MARGIN {
                    self.cost_retry_active = false;
                    host.log(&format!(
                        "Cost retry {} held at {pts_us} us: median {:.1} ms per source pair over {LADDER_COST_VERDICT_WINDOWS} windows, budget {:.1} ms",
                        self.cost_retry_failures + 1,
                        median * interval_us / 1000.0,
                        LADDER_COST_MARGIN * interval_us / 1000.0
                    ));
                    self.remember_measured(host, median);
                }
            }
        }
        // The source rate held by the cost: the model does not change while plain, so the
        // lowest interpolating rung is tried again after a back-off.
        if self.rung == last {
            if let Some((_, pair_us, interval_us)) = cap.filter(|c| c.0 == last) {
                self.cost_plain_windows += 1;
                if self.cost_retry_failures < LADDER_COST_RETRIES
                    && i64::from(self.cost_plain_windows) * LADDER_WINDOW_US
                        >= self.cost_retry_wait_us
                {
                    // A retry predicted far over the margin is not tried; the back-off
                    // goes on as after a failed retry. The prediction is the rung's own cost (engine
                    // model with fixed work, else the performance test, raised to a kept ramp
                    // bound), without the learned rise the cap adds.
                    let (pair_us, interval_us) = self
                        .rung_cost(host, self.rungs[last - 1])
                        .unwrap_or((pair_us, interval_us));
                    let share = limit::busy_share(pair_us, interval_us);
                    // The cutoff is the host's (1.00 for the Vulkan path's worker share).
                    let cutoff = host.retry_skip_share();
                    let what = self.cost_source_text(host);
                    // One measured try. While this rate has only the performance test's
                    // prediction (no engine measurement in this app process for this stream size,
                    // rate, level and search), the first skip-worthy retry is made once, so the
                    // engine measures it; the ladder memory keeps that measurement for later ones.
                    let fps = self.rungs[last - 1];
                    let unmeasured_try = share > cutoff
                        && self.cap_source == CostSource::Prior
                        && self.learned_key.is_some()
                        && !self.learned.tried_unmeasured(fps);
                    if unmeasured_try {
                        self.learned.unmeasured_tries.push(fps);
                        self.store_learned(host);
                        host.log(&format!(
                            "Cost retry {} of {LADDER_COST_RETRIES} made at {pts_us} us although {fps:.3} fps is predicted {:.1} ms per source pair ({what}), busy share {share:.2} over the skip cutoff {cutoff:.2}: no engine measurement yet for this stream size, one measured try per app process",
                            self.cost_retry_failures + 1,
                            pair_us / 1000.0
                        ));
                    } else if share > cutoff {
                        host.log(&format!(
                            "Cost retry {} of {LADDER_COST_RETRIES} skipped at {pts_us} us: {:.3} fps predicted {:.1} ms per source pair ({what}), busy share {share:.2} over the skip cutoff {cutoff:.2}",
                            self.cost_retry_failures + 1,
                            self.rungs[last - 1],
                            pair_us / 1000.0
                        ));
                        self.cost_plain_windows = 0;
                        self.cost_retry_failed(host);
                        return Ok(false);
                    }
                    let reason = format!(
                        "cost retry {} of {LADDER_COST_RETRIES} after {} s at the source rate: {:.1} ms per source pair {}, budget {:.1} ms",
                        self.cost_retry_failures + 1,
                        self.cost_retry_wait_us / 1_000_000,
                        pair_us / 1000.0,
                        if unmeasured_try { "predicted, no engine measurement yet (one measured try)" } else { "measured before" },
                        LADDER_COST_MARGIN * interval_us / 1000.0
                    );
                    self.ladder_up_at_us = None;
                    if self.set_rate(host, last - 1, pts_us, &reason)? {
                        self.cost_retry_active = true;
                        return Ok(true);
                    }
                    return Ok(false);
                }
            }
        }
        let window_frames = self.output_fps * LADDER_WINDOW_US as f64 / 1_000_000.0;
        let heavy = delta as f64 >= LADDER_SETTLE_DROP_SHARE * window_frames;
        if delta > 0 {
            self.ladder_quiet_since_us = pts_us;
        }
        // A window in the settle after a segment start is ignored and leaves the
        // counts as they were.
        // After a segment break (not a seek or a new stream), a heavy settle window
        // counts toward the source-rate rule and may take the step the rule allows:
        // an overloaded device restarts its segments faster than the settle ends.
        if settling && self.ladder_start_settle {
            let counted = self.start_after_break
                && heavy
                && delta as f64
                    >= java::max(LADDER_MIN_DROPS as f64, LADDER_DROP_SHARE * window_frames);
            if !counted || self.ladder_heavy_windows + 1 < LADDER_SOURCE_HEAVY_WINDOWS {
                if counted {
                    self.ladder_bad_windows += 1;
                    self.ladder_heavy_windows += 1;
                }
                return Ok(false);
            }
        }
        if settling && !heavy {
            self.ladder_bad_windows = 0;
            self.ladder_heavy_windows = 0;
            return Ok(false);
        }
        if delta as f64 >= java::max(LADDER_MIN_DROPS as f64, LADDER_DROP_SHARE * window_frames) {
            self.ladder_bad_windows += 1;
            self.ladder_heavy_windows = if heavy {
                self.ladder_heavy_windows + 1
            } else {
                0
            };
            self.ladder_clean_since_us = pts_us;
            // Highest rung the shown frames could sustain, at least one down.
            let shown = self.output_fps - delta as f64 * 1_000_000.0 / LADDER_WINDOW_US as f64;
            let mut step = self.rung + 1;
            while step + 1 < self.rungs.len() && self.rungs[step] > shown {
                step += 1;
            }
            if step >= self.rungs.len() {
                return Ok(false);
            }
            // The source rate ends interpolation: one stall must not reach it.
            let last = self.rungs.len() - 1;
            if step == last
                && self.ladder_heavy_windows < LADDER_SOURCE_HEAVY_WINDOWS
                && self.ladder_bad_windows < LADDER_SOURCE_BAD_WINDOWS
            {
                if last - 1 <= self.rung {
                    host.log(&format!(
                        "Ladder hold at {pts_us} us: {delta} drops, {} bad and {} heavy windows in a row, source rate needs {} or {}",
                        self.ladder_bad_windows, self.ladder_heavy_windows, LADDER_SOURCE_BAD_WINDOWS, LADDER_SOURCE_HEAVY_WINDOWS
                    ));
                    return Ok(false);
                }
                step = last - 1;
            }
            // One stall must not take any step down either: on a ladder like
            // [60, 30, 23.976] it would halve the rate for a long time. Outside the
            // settle after a step, a step down needs the source rate's streak unless a cost says this
            // rung is over the budget. A held window is no step down: the up wait, its probation and
            // the ramp bound stay as they were; its drops restart the clean time like any drops.
            let after_step = settling && !self.ladder_start_settle;
            let streak = self.ladder_heavy_windows >= LADDER_SOURCE_HEAVY_WINDOWS
                || self.ladder_bad_windows >= LADDER_SOURCE_BAD_WINDOWS;
            let mut cost_note = String::new();
            if !after_step && !streak {
                let (over, known, basis) = self.stall_cost(host);
                if !over {
                    host.log(&format!(
                        "Ladder window at {pts_us} us held: one stall, cost {} ({basis}): {delta} drops, {shown:.1} fps shown at {:.3} fps, {} bad and {} heavy windows in a row, a step down needs {LADDER_SOURCE_BAD_WINDOWS} or {LADDER_SOURCE_HEAVY_WINDOWS}",
                        if known { "fits" } else { "unknown" },
                        self.output_fps,
                        self.ladder_bad_windows,
                        self.ladder_heavy_windows
                    ));
                    return Ok(false);
                }
                cost_note = format!(", one stall but the cost is over the budget ({basis})");
            }
            if self
                .ladder_up_at_us
                .is_some_and(|up| pts_us.wrapping_sub(up) < LADDER_PROBATION_US)
            {
                self.ladder_up_wait_us = self
                    .ladder_up_wait_us
                    .wrapping_mul(2)
                    .min(LADDER_MAX_UP_WAIT_US);
            }
            self.ladder_up_at_us = None;
            self.keep_ramp_bound(host, pts_us);
            let reason = format!(
                "{delta} frames dropped in the last window, {shown:.1} fps shown, up wait {} ms{cost_note}",
                self.ladder_up_wait_us / 1000
            );
            return self.set_rate(host, step, pts_us, &reason);
        }
        self.ladder_bad_windows = 0;
        self.ladder_heavy_windows = 0;
        if delta > 0 {
            self.ladder_clean_since_us = pts_us;
            return Ok(false);
        }
        // Not while waiting below the rate that failed: only a rate that held proves anything.
        if (self.rung == 0 || self.ladder_up_at_us.is_some())
            && self.ladder_up_wait_us > LADDER_UP_WAIT_US
            && pts_us.wrapping_sub(self.ladder_quiet_since_us) >= LADDER_WAIT_DECAY_US
        {
            self.ladder_up_wait_us = (self.ladder_up_wait_us / 2).max(LADDER_UP_WAIT_US);
            self.ladder_quiet_since_us = pts_us;
            host.log(&format!(
                "Ladder up wait now {} ms: no drops for {} ms",
                self.ladder_up_wait_us / 1000,
                LADDER_WAIT_DECAY_US / 1000
            ));
        }
        if self.rung > 0
            && pts_us.wrapping_sub(self.ladder_clean_since_us) >= self.ladder_up_wait_us
        {
            self.ladder_clean_since_us = pts_us;
            // The cap includes the cost rise learned at the rate above.
            if let Some((cap, pair_us, interval_us)) = cap.filter(|c| c.0 > self.rung - 1) {
                let up_fps = self.rungs[self.rung - 1];
                let rise = self.learned.rise(up_fps);
                let up_us = self.rung_cost(host, up_fps).map_or(pair_us, |c| c.0);
                let mut learned = if rise > 1.0 {
                    format!(" ({:.1} ms predicted x{rise:.2}, the rise measured at that rate earlier in this playback)", up_us / 1000.0)
                } else {
                    String::new()
                };
                if self.cap_source != CostSource::Engine {
                    learned = format!("{learned} ({})", self.cost_source_text(host));
                }
                host.log(&format!(
                    "Ladder up held at {pts_us} us: {up_fps:.3} fps needs {:.1} ms per pair{learned}, busy share {:.2} over the margin {LADDER_COST_MARGIN}, budget {:.1} ms (rung {cap} is the highest that fits)",
                    up_us * rise / 1000.0,
                    limit::busy_share(up_us * rise, interval_us),
                    LADDER_COST_MARGIN * interval_us / 1000.0
                ));
                return Ok(false);
            }
            let from = (self.rung, self.own_cost_ratio(host));
            let reason = format!("no drops for {} ms", self.ladder_up_wait_us / 1000);
            if self.set_rate(host, self.rung - 1, pts_us, &reason)? {
                self.ladder_up_at_us = Some(pts_us);
                self.ladder_up_from = from.1.map(|ratio| (pts_us, from.0, ratio));
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// FISP 745-765: output rate `rungs[step]` from the next output on. NaN
    /// from the engine turns the ladder off for this segment only (the rungs
    /// become `[output_fps]`, the rung is left as it was; the next segment
    /// rebuilds the rungs and retries a kept rung).
    fn set_rate(
        &mut self,
        host: &mut impl Host,
        step: usize,
        pts_us: i64,
        reason: &str,
    ) -> Result<bool, String> {
        let fps = self.rungs[step];
        // The cost at the rung being left, read before the engine changes its rate.
        let leaving_ratio = if step > self.rung && self.ladder_up_from.is_some() {
            self.own_cost_ratio(host)
        } else {
            None
        };
        let origin = host.retarget(fps, self.next_output_index)?;
        if origin.is_nan() {
            host.log("Frame rate ladder off: the native engine cannot change its output rate");
            self.rungs = vec![self.output_fps];
            return Ok(false);
        }
        host.log(&format!(
            "Output rate {:.3} -> {fps:.3} fps at {pts_us} us (rung {step} of {:?}): {reason}",
            self.output_fps, self.rungs
        ));
        let changed = self.rung != step;
        let plain = step + 1 == self.rungs.len();
        // A clean-time step up that fails its probation (any step down from
        // the rung it reached) with the cost there over the margin teaches that rung's rise.
        if let Some((up_at, from, before)) = self.ladder_up_from.take() {
            if step > self.rung
                && self.rung < from
                && pts_us.wrapping_sub(up_at) < LADDER_PROBATION_US
                && before > 0.0
            {
                if let Some(now) = leaving_ratio.filter(|&r| r > LADDER_COST_MARGIN) {
                    let factor = now / before;
                    self.learned.set_rise(self.output_fps, factor);
                    self.store_learned(host);
                    let interval_ms = self.source_interval_us / 1000.0;
                    host.log(&format!(
                        "Ladder learned cost rise x{factor:.2} at {:.3} fps: {:.1} ms per source pair measured there at {pts_us} us, {:.1} ms at {:.3} fps before the step up, budget {:.1} ms",
                        self.output_fps,
                        now * interval_ms,
                        before * interval_ms,
                        self.rungs[from.min(self.rungs.len() - 1)],
                        LADDER_COST_MARGIN * interval_ms
                    ));
                }
            }
        }
        self.rate_since_us = pts_us;
        if changed {
            self.cost_windows = 0;
            self.cost_samples.clear();
            self.cost_plain_windows = 0;
            self.ramp_worst = None;
        }
        // The output runs at a kept ramp bound's rate again, so it is measured again.
        if self.ramp_bound.is_some_and(|b| (b.0 - fps).abs() < 0.01) {
            self.ramp_bound = None;
            host.log(&format!("Ladder ramp bound at {fps:.3} fps dropped at {pts_us} us: the rate is measured again"));
        }
        if self.cost_retry_active && changed {
            self.cost_retry_active = false;
            if plain {
                self.cost_retry_failed(host);
            }
        }
        self.origin_us = origin;
        self.origin_index = self.next_output_index;
        self.output_fps = fps;
        self.rung = step;
        self.ladder_settle_until_us = pts_us.wrapping_add(LADDER_SETTLE_US);
        self.ladder_start_settle = false;
        self.ladder_window_end_us = pts_us.wrapping_add(LADDER_WINDOW_US);
        self.ladder_quiet_since_us = pts_us;
        // The clean time of a step up counts only from this rate change, so a cost step
        // (cap, verdict, retry) does not inherit the time spent at the rung before it. The max keeps
        // the segment start settle when a kept rung is restored there.
        self.ladder_clean_since_us = self.ladder_clean_since_us.max(pts_us);
        self.ladder_bad_windows = 0;
        self.ladder_heavy_windows = 0;
        self.drops_seen = if self.drops_counted { host.drops() } else { 0 };
        host.emit(Action::OutputRate(fps));
        // At the source rate the status says plain and why, by cost or by drops;
        // a kept rung restored at a segment start keeps the status it had.
        if plain && reason.starts_with(COST_REASON) {
            let status = format!("{PLAIN_STATUS} ({reason})");
            self.set_status(host, status, false);
        } else if plain && !self.plain_shown {
            let status = format!("{PLAIN_DROPS_STATUS} ({reason})");
            self.set_status(host, status, false);
        } else if !plain && self.plain_shown {
            let status = self.interpolating_status();
            self.set_status(host, status, false);
        }
        self.plain_shown = plain;
        self.maybe_start_hold(host, pts_us);
        Ok(true)
    }

    /// One ladder window of the ladder memory: an interpolating rung that held
    /// [`LADDER_PROBATION_US`] becomes the stable rung, and a clean-time step up that passed its
    /// probation replaces the rise learned at its rate with the one measured now.
    fn learn_from_window(&mut self, host: &mut impl Host, pts_us: i64, last: usize) {
        if self.learned_key.is_none() {
            return;
        }
        if self.rung < last
            && pts_us.wrapping_sub(self.rate_since_us) >= LADDER_PROBATION_US
            && self
                .learned
                .stable_fps
                .is_none_or(|f| (f - self.output_fps).abs() >= 0.01)
        {
            self.learned.stable_fps = Some(self.output_fps);
            self.store_learned(host);
            host.log(&format!(
                "Ladder learned stable rung {:.3} fps at {pts_us} us: held {} ms without a rate change",
                self.output_fps,
                pts_us.wrapping_sub(self.rate_since_us) / 1000
            ));
        }
        let Some((up_at, from, before)) = self.ladder_up_from else {
            return;
        };
        if pts_us.wrapping_sub(up_at) < LADDER_PROBATION_US || self.rung >= from {
            return;
        }
        self.ladder_up_from = None;
        let Some(now) = self.own_cost_ratio(host).filter(|_| before > 0.0) else {
            return;
        };
        let factor = now / before;
        let old = self.learned.rise(self.output_fps);
        self.learned.set_rise(self.output_fps, factor);
        if (self.learned.rise(self.output_fps) - old).abs() > 1e-9 {
            self.store_learned(host);
            host.log(&format!(
                "Ladder cost rise at {:.3} fps now x{:.2} after a step up that held: {:.1} ms per source pair there, {:.1} ms before",
                self.output_fps,
                self.learned.rise(self.output_fps),
                now * self.source_interval_us / 1000.0,
                before * self.source_interval_us / 1000.0
            ));
        }
    }

    /// Highest rung whose predicted pair cost fits [`LADDER_COST_MARGIN`] of the
    /// source interval, with that cost and the interval (us); the source rate
    /// (last rung) with the lowest interpolating rung's cost when none fits.
    /// `None` while the engine has no measurement. Rungs above `above` (higher rates than the
    /// one the output runs at, or starts at) carry the cost rise learned there.
    fn cost_cap(&mut self, host: &mut impl Host, above: usize) -> Option<(usize, f64, f64)> {
        let last = self.rungs.len().checked_sub(1)?;
        let mut lowest = None;
        for i in 0..last {
            // An unknown rung ends the cap as before, unless a kept ramp bound lower down still
            // knows a cost.
            let Some((pair_us, interval_us)) = self.rung_cost(host, self.rungs[i]) else {
                if self.ramp_bound.is_some() {
                    continue;
                }
                return None;
            };
            let pair_us = if i < above {
                pair_us * self.learned.rise(self.rungs[i])
            } else {
                pair_us
            };
            if pair_us <= LADDER_COST_MARGIN * interval_us {
                return Some((i, pair_us, interval_us));
            }
            lowest = Some((last, pair_us, interval_us));
        }
        // No interpolating rung fits the normal search: switch to the
        // reduced search only when it is predicted to sustain the lowest one.
        let (full_us, _) = lowest.map(|l| (l.1, l.2))?;
        if self.low_search || last == 0 {
            return lowest;
        }
        let lowest_fps = self.rungs[last - 1];
        let Some((low_us, interval_us)) = host
            .low_search_cost(lowest_fps)
            .filter(|c| c.0 <= LADDER_COST_MARGIN * c.1)
        else {
            return lowest;
        };
        match host.enable_low_search() {
            Ok(true) => {}
            Ok(false) => return lowest,
            Err(e) => {
                host.log(&format!("Reduced motion search failed: {e}"));
                return lowest;
            }
        }
        self.low_search = true;
        self.low_search_size = Some((self.segment_width, self.segment_height));
        host.log(&format!(
            "Reduced motion search on: {:.1} ms per source pair predicted at {lowest_fps:.3} fps, budget {:.1} ms (full search {:.1} ms)",
            low_us / 1000.0,
            LADDER_COST_MARGIN * interval_us / 1000.0,
            full_us / 1000.0
        ));
        if !self.plain_shown {
            let status = self.interpolating_status();
            self.set_status(host, status, false);
        }
        for i in 0..last {
            let Some((pair_us, interval_us)) = self.rung_cost(host, self.rungs[i]) else {
                if self.ramp_bound.is_some() {
                    continue;
                }
                return None;
            };
            let pair_us = if i < above {
                pair_us * self.learned.rise(self.rungs[i])
            } else {
                pair_us
            };
            if pair_us <= LADDER_COST_MARGIN * interval_us {
                return Some((i, pair_us, interval_us));
            }
            lowest = Some((last, pair_us, interval_us));
        }
        lowest
    }

    /// A cost retry ended at the source rate: counted, and the wait doubles.
    fn cost_retry_failed(&mut self, host: &mut impl Host) {
        self.cost_retry_failures += 1;
        self.cost_retry_wait_us = self
            .cost_retry_wait_us
            .wrapping_mul(2)
            .min(LADDER_COST_MAX_RETRY_US);
        host.log(&if self.cost_retry_failures < LADDER_COST_RETRIES {
            format!(
                "Cost retry failed ({} of {LADDER_COST_RETRIES}): next retry after {} s at the source rate",
                self.cost_retry_failures,
                self.cost_retry_wait_us / 1_000_000
            )
        } else {
            format!("Cost retry failed ({} of {LADDER_COST_RETRIES}): no more retries in this session", self.cost_retry_failures)
        });
    }

    /// One ladder window of the cost verdict: at the lowest interpolating rung,
    /// after [`LADDER_COST_RAMP_WINDOWS`], records that rung's predicted cost ratio (pair over
    /// interval) and returns the median of the last [`LADDER_COST_VERDICT_WINDOWS`]; None
    /// elsewhere, during the ramp, while fewer were measured or without a measurement.
    fn cost_verdict(&mut self, host: &mut impl Host) -> Option<f64> {
        let last = self.rungs.len().checked_sub(1)?;
        if last == 0 || self.rung + 1 != last {
            return None;
        }
        self.cost_windows = self.cost_windows.saturating_add(1);
        if self.cost_windows <= LADDER_COST_RAMP_WINDOWS {
            return None;
        }
        let (pair_us, interval_us) = host.pair_cost(self.rungs[last - 1])?;
        self.cost_samples.push(pair_us / interval_us);
        if self.cost_samples.len() > LADDER_COST_VERDICT_WINDOWS {
            self.cost_samples.remove(0);
        }
        if self.cost_samples.len() < LADDER_COST_VERDICT_WINDOWS {
            return None;
        }
        let mut sorted = self.cost_samples.clone();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        Some(if n.is_multiple_of(2) {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        } else {
            sorted[n / 2]
        })
    }

    /// Status while interpolating; names the reduced motion search.
    fn interpolating_status(&self) -> String {
        let (source, target) = (
            java::format3(self.source_fps),
            java::format3(self.target_fps),
        );
        // Saver (chosen) is not a device-too-slow fallback: plain status.
        if self.low_search && !self.reduced_search {
            format!("{LOW_SEARCH_STATUS}: interpolating {source} \u{2192} {target} fps, device too slow for the full search")
        } else {
            format!("Interpolating {source} \u{2192} {target} fps")
        }
    }

    // Input capacity

    /// FISP 769-789. Capacity can be negative; no credit is then issued.
    fn grant_input_credits(&mut self, host: &mut impl Host) {
        if self.released || self.failed || self.input_ended {
            return;
        }
        let capacity = match self.mode {
            Mode::Bypass => {
                MAX_FORWARDED_INPUTS as i32
                    - self.passthrough.len() as i32
                    - self.forwarded_inputs.len() as i32
            }
            Mode::Interpolating => MAX_FRAMES_AHEAD as i32 - self.frames_ahead.len() as i32,
            _ => {
                MAX_PENDING_FRAMES as i32
                    - self.pending.len() as i32
                    - self.passthrough.len() as i32
            }
        };
        while self.input_credits < capacity {
            self.input_credits += 1;
            host.emit(Action::ReadyForInput);
        }
    }

    // Segments

    /// FISP 793-800: the input is copied and returned at once.
    fn add_pending(&mut self, host: &mut impl Host, frame: Frame) {
        host.emit(Action::InputProcessed(frame.id));
        self.pending.push_back(frame);
    }

    /// FISP 802-817: the texture path queues, then returns the input; the
    /// buffer path copies, returns the input, then queues.
    fn queue_to_engine(&mut self, host: &mut impl Host, frame: Frame) {
        let queue = Action::QueueToEngine {
            id: frame.id,
            pts_us: frame.pts_us,
        };
        if self.texture_path {
            host.emit(queue);
            host.emit(Action::InputProcessed(frame.id));
        } else {
            host.emit(Action::InputProcessed(frame.id));
            host.emit(queue);
        }
        self.frames_ahead.push_back(frame.pts_us);
        self.last_queued_pts_us = frame.pts_us;
        self.segment_frame_count = self.segment_frame_count.wrapping_add(1);
    }

    /// FISP 821-848: why `frame` cannot continue the constant-rate segment.
    fn segment_break_reason(&mut self, frame: &Frame) -> Option<BreakReason> {
        if frame.width != self.segment_width || frame.height != self.segment_height {
            return Some(BreakReason::Resolution {
                width: frame.width,
                height: frame.height,
            });
        }
        let delta_us = frame.pts_us.wrapping_sub(self.last_queued_pts_us);
        if delta_us <= 0 {
            self.irregularities = self.irregularities.wrapping_add(1);
            return Some(BreakReason::NonIncreasing { delta_us });
        }
        if (delta_us as f64 - self.source_interval_us).abs()
            > INTERVAL_TOLERANCE * self.source_interval_us
        {
            self.irregularities = self.irregularities.wrapping_add(1);
            return Some(BreakReason::Interval { delta_us });
        }
        let expected_us = self.segment_first_pts_us as f64
            + self.segment_frame_count as f64 * self.source_interval_us;
        let drift_us = frame.pts_us as f64 - expected_us;
        if drift_us.abs() > self.source_interval_us / 2.0 {
            // Each refinement needs at least twice as many frames as the last.
            let refined = self.segment_frame_count
                >= MIN_FRAMES_FOR_REFINEMENT.max(self.refinement_frames.wrapping_mul(2));
            if refined {
                self.refined_interval_us =
                    self.last_queued_pts_us
                        .wrapping_sub(self.segment_first_pts_us) as f64
                        / self.segment_frame_count.wrapping_sub(1) as f64;
                self.refinement_frames = self.segment_frame_count;
            } else {
                self.irregularities = self.irregularities.wrapping_add(1);
            }
            return Some(BreakReason::Drift { drift_us, refined });
        }
        None
    }

    /// FISP 851-855.
    fn finalize_pending(&mut self, host: &mut impl Host) -> Result<(), String> {
        while self.mode == Mode::Detecting && !self.pending.is_empty() {
            self.try_start_segment(host, true)?;
        }
        Ok(())
    }

    /// FISP 861-930: starts a segment over the pending window, moves frames
    /// that cannot be interpolated to passthrough, or bypasses the stream.
    fn try_start_segment(
        &mut self,
        host: &mut impl Host,
        stream_ending: bool,
    ) -> Result<(), String> {
        let first = self.pending[0];
        let same_size = 1 + self
            .pending
            .iter()
            .skip(1)
            .take_while(|f| f.width == first.width && f.height == first.height)
            .count();
        if same_size < self.pending.len() {
            // Leading frames of the old size pass through; no irregularity.
            self.move_pending_to_passthrough(same_size);
            return Ok(());
        }
        if self.irregularities > MAX_IRREGULARITIES {
            self.enter_bypass(host, IRREGULAR.into());
            return Ok(());
        }
        if self.pending.len() < 2 {
            self.move_pending_to_passthrough(self.pending.len());
            return Ok(());
        }
        let intervals: Vec<i64> = self
            .pending
            .iter()
            .zip(self.pending.iter().skip(1))
            .map(|(a, b)| b.pts_us.wrapping_sub(a.pts_us))
            .collect();
        let median_us = median(&intervals);
        for (j, &d) in intervals.iter().enumerate() {
            if median_us <= 0
                || d <= 0
                || (d.wrapping_sub(median_us).wrapping_abs() as f64)
                    > INTERVAL_TOLERANCE * median_us as f64
            {
                self.irregularities = self.irregularities.wrapping_add(1);
                if self.irregularities > MAX_IRREGULARITIES {
                    self.enter_bypass(host, IRREGULAR.into());
                } else {
                    self.move_pending_to_passthrough(j + 1);
                }
                return Ok(());
            }
        }
        let fps = if !self.refined_interval_us.is_nan()
            && (median_us as f64 - self.refined_interval_us).abs()
                <= INTERVAL_TOLERANCE * self.refined_interval_us
        {
            // The refined rate is used as measured, not snapped.
            1_000_000.0 / self.refined_interval_us
        } else {
            // The median validates the window; the mean is the estimate.
            let last = self.pending[self.pending.len() - 1];
            let mean_us = last.pts_us.wrapping_sub(first.pts_us) as f64 / intervals.len() as f64;
            let measured = 1_000_000.0 / mean_us;
            let integer = measured.round();
            // The difference of two rounded timestamps has at most 1 us of rounding error.
            // Keep the NTSC preference for ambiguous millisecond timestamps.
            if COMMON_FRAME_RATES.contains(&integer)
                && intervals
                    .iter()
                    .all(|&d| (d as f64 - 1_000_000.0 / integer).abs() <= 1.0)
            {
                integer
            } else {
                snap_frame_rate(measured)
            }
        };
        host.emit(Action::SourceRate(fps));
        if fps >= self.target_fps * HIGH_RATE_RATIO {
            let reason = format!(
                "Source {} fps is not below target {} fps; playing unchanged",
                java::format3(fps),
                java::format3(self.target_fps)
            );
            self.enter_bypass(host, reason);
            return Ok(());
        }
        self.start_segment(host, fps, stream_ending)
    }

    /// FISP 932-996. GL setup and output adoption are not modelled.
    fn start_segment(
        &mut self,
        host: &mut impl Host,
        fps: f64,
        stream_ending: bool,
    ) -> Result<(), String> {
        let first = self.pending[0];
        let (width, height) = (first.width, first.height);
        let texture_path =
            match host.create_engine(width, height, fps, self.target_fps, self.generated_level) {
                Ok(texture_path) => texture_path,
                Err(CreateError::Threw(message)) => {
                    self.enter_bypass(host, format!("Interpolation unavailable: {message}"));
                    return Ok(());
                }
                Err(CreateError::NoGraph) => {
                    let reason = "Interpolation unavailable: native graph could not be created";
                    self.enter_bypass(host, reason.into());
                    return Ok(());
                }
            };
        self.engine_live = true;
        self.source_fps = fps;
        self.source_interval_us = 1_000_000.0 / fps;
        self.segment_width = width;
        self.segment_height = height;
        // A size the reduced search was chosen for keeps it on every new engine.
        self.low_search = (self.reduced_search || self.low_search_size == Some((width, height)))
            && host.enable_low_search().unwrap_or_else(|e| {
                host.log(&format!("Reduced motion search failed: {e}"));
                false
            });
        self.segment_first_pts_us = first.pts_us;
        self.segment_frame_count = 0;
        self.next_output_index = 0;
        self.frames_ahead.clear();
        self.ensure_output_pool(width, height);
        self.mode = Mode::Interpolating;
        self.texture_path = texture_path;
        let key = LearnedKey {
            width,
            height,
            source_mhz: (fps * 1000.0).round() as i64,
            generated_level: self.generated_level,
            reduced_search: self.reduced_search,
        };
        // A ramp bound belongs to the stream conditions it was measured under.
        if self.learned_key != Some(key) {
            self.ramp_bound = None;
        }
        self.learned_key = Some(key);
        // A kept rung is retargeted at output 0, before any frame is queued.
        self.start_ladder(host, fps)?;
        while let Some(frame) = self.pending.pop_front() {
            host.emit(Action::QueueToEngine {
                id: frame.id,
                pts_us: frame.pts_us,
            });
            self.frames_ahead.push_back(frame.pts_us);
            self.last_queued_pts_us = frame.pts_us;
            self.segment_frame_count = self.segment_frame_count.wrapping_add(1);
        }
        if !self.plain_shown {
            let status = self.interpolating_status();
            self.set_status(host, status, false);
        }
        if stream_ending {
            host.emit(Action::EndEngine(None));
            self.mode = Mode::Draining;
        }
        Ok(())
    }

    /// FISP 999-1007.
    fn finish_segment(&mut self, host: &mut impl Host) -> Result<(), String> {
        self.start_after_break = true;
        self.destroy_engine(host);
        self.mode = Mode::Detecting;
        if self.input_ended {
            self.finalize_pending(host)
        } else if self.pending.len() >= MAX_PENDING_FRAMES {
            self.try_start_segment(host, false)
        } else {
            Ok(())
        }
    }

    /// FISP 1009-1014.
    fn enter_bypass(&mut self, host: &mut impl Host, reason: String) {
        self.mode = Mode::Bypass;
        self.move_pending_to_passthrough(self.pending.len());
        self.set_status(host, reason, true);
    }

    /// FISP 1016-1020.
    fn move_pending_to_passthrough(&mut self, count: usize) {
        for _ in 0..count {
            let frame = self.pending.pop_front().expect("count <= pending");
            self.passthrough.push_back(Passthrough::Copy(frame));
        }
    }

    /// FISP 1022-1031.
    fn destroy_engine(&mut self, host: &mut impl Host) {
        self.texture_path = false;
        if self.engine_live {
            self.engine_live = false;
            host.emit(Action::DestroyEngine);
        }
        self.frames_ahead.clear();
    }

    /// FISP 1033-1045. Rung, up wait, refinement and status survive.
    fn reset_stream_state(&mut self, host: &mut impl Host) {
        self.start_after_break = false;
        host.emit(Action::SourceRate(f64::NAN));
        self.mode = if self.hdr {
            Mode::Bypass
        } else {
            Mode::Detecting
        };
        self.input_ended = false;
        self.has_accepted_input = false;
        self.last_accepted_input_pts_us = 0;
        self.irregularities = 0;
        self.segment_first_pts_us = 0;
        self.segment_frame_count = 0;
        self.last_queued_pts_us = 0;
        self.next_output_index = 0;
        self.frames_ahead.clear();
    }

    /// FISP 1047-1063. Failed until a flush; pending frames stay pending.
    fn fail(&mut self, host: &mut impl Host, message: String, pts_us: Option<i64>) {
        self.failed = true;
        self.destroy_engine(host);
        self.set_status(host, format!("Interpolation error: {message}"), true);
        host.emit(Action::Error { message, pts_us });
    }

    /// FISP 1081-1089: deduplicated on the text.
    fn set_status(&mut self, host: &mut impl Host, text: String, bypassed: bool) {
        if self.last_status.as_deref() == Some(text.as_str()) {
            return;
        }
        self.last_status = Some(text.clone());
        host.emit(Action::Status { text, bypassed });
    }

    // Output pool (FISP 1230-1277)

    /// FISP 1230-1252: a size change deletes the free slots of the old size;
    /// held ones are deleted when released. Then fills up to the pool size.
    fn ensure_output_pool(&mut self, width: i32, height: i32) {
        if width != self.pool_width || height != self.pool_height {
            self.pool_width = width;
            self.pool_height = height;
            self.slots.retain(|s| s.in_use);
        }
        let mut count = self.slots.iter().filter(|s| !self.stale(s)).count();
        while count < OUTPUT_POOL_SIZE {
            self.slots.push(Slot {
                id: self.next_slot_id,
                width,
                height,
                in_use: false,
            });
            self.next_slot_id = self.next_slot_id.wrapping_add(1);
            count += 1;
        }
    }

    /// FISP 1255-1262.
    fn find_free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| !s.in_use && !self.stale(s))
    }

    /// FISP 1275-1277.
    fn stale(&self, slot: &Slot) -> bool {
        slot.width != self.pool_width || slot.height != self.pool_height
    }
}

/// FISP 879, 906.
const IRREGULAR: &str = "Irregular frame timing (variable frame rate or discontinuities)";

/// Start of a ladder reason that came from the measured cost.
const COST_REASON: &str = "measured";

fn cost_reason(step: usize, rungs: usize, pair_us: f64, interval_us: f64) -> String {
    format!(
        "{COST_REASON} {:.1} ms per source pair{}, budget {:.1} ms",
        pair_us / 1000.0,
        if step + 1 == rungs {
            " at the lowest interpolating rung"
        } else {
            ""
        },
        LADDER_COST_MARGIN * interval_us / 1000.0
    )
}
