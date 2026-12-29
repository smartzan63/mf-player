//! Test host: records actions, answers engine calls, releases outputs.
#![allow(dead_code)]

use smooth_timeline::*;

pub const W: i32 = 1920;
pub const H: i32 = 1080;

/// The engine's output clock origin as `retarget` moves it, transcribed from
/// framebridge `VulkanEngine::retarget` (vulkan.rs 2942-2955, origin starts at
/// `(0, 0.0, 0.0)`, vulkan.rs 2284). Only used to answer `retarget` like the
/// real engine; expected values in the tests are worked out by hand.
#[derive(Clone, Copy, Debug)]
pub struct EngineClock {
    pub source_fps: f64,
    pub target_fps: f64,
    pub origin: (i64, f64, f64),
}

impl EngineClock {
    pub fn retarget(&mut self, target_fps: f64, index: i64) -> f64 {
        let pos =
            self.origin.1 + (index - self.origin.0) as f64 * self.source_fps / self.target_fps;
        let us = self.origin.2 + (index - self.origin.0) as f64 * 1_000_000.0 / self.target_fps;
        let source = if (pos - pos.round()).abs() <= 1e-6 {
            pos.round()
        } else {
            pos.ceil()
        };
        let us = us + (source - pos) * 1_000_000.0 / self.source_fps;
        self.origin = (index, source, us);
        self.target_fps = target_fps;
        us
    }
}

/// Pair cost by last emitted output PTS, output rate and reduced search.
pub type CostAtFn = fn(i64, f64, bool) -> Option<f64>;

pub struct TestHost {
    pub actions: Vec<Action>,
    pub creates: Vec<(i32, i32, f64, f64, i32)>,
    pub create_result: Result<(), CreateError>,
    /// `enableTexturePath` reported with a successful creation.
    pub texture_path: bool,
    pub ready: bool,
    /// `render` throws this.
    pub render_err: Option<String>,
    /// `render` is ready only when the source frame the engine clock needs for
    /// that output was actually queued (or the engine was ended).
    pub check_queue: bool,
    pub queued: Vec<i64>,
    pub ended: bool,
    pub renders: Vec<i32>,
    pub retargets: Vec<(f64, i32)>,
    /// By retarget call number (0-based): answer NaN, or throw "boom".
    pub retarget_nan: fn(usize) -> bool,
    pub retarget_err: fn(usize) -> bool,
    /// At this output index, answer this origin instead of the engine formula.
    pub origin_override: Option<(i32, f64)>,
    pub clock: Option<EngineClock>,
    /// Cumulative renderer drops as a function of the last emitted output PTS.
    pub drop_fn: fn(i64) -> i64,
    /// Predicted pair cost in us at an output rate; None: unmeasured.
    pub pair_cost_fn: fn(f64) -> Option<f64>,
    /// Reduced motion search: its predicted pair cost in us (None:
    /// not offered), whether the current engine runs it (then `pair_cost` answers
    /// with this function), and the engines switched to it.
    pub low_cost_fn: fn(f64) -> Option<f64>,
    pub low_search: bool,
    pub low_enables: usize,
    /// Instead of `pair_cost_fn` and `low_cost_fn`: the predicted pair cost by the
    /// last emitted output PTS, the output rate and the reduced search (a cost that changes
    /// over playback).
    pub cost_at_fn: Option<CostAtFn>,
    /// `Host::log` lines.
    pub logs: Vec<String>,
    /// Instead of `drop_fn`: one drop per this many outputs shown while the
    /// engine runs at 60 fps (a load the 50 fps rung can sustain).
    pub drop_every_at_60: Option<i64>,
    shown_at_60: i64,
    pub last_output_pts: i64,
    pub unreleased: Vec<Texture>,
    /// `Host::cost_limited` calls: the rule's verdict and reason.
    pub cost_limits: Vec<(bool, String)>,
    /// The ladder memory, per test instead of process-wide; a test carries it to a
    /// new rig to model a new program in the same playback.
    pub learned: Vec<(LearnedKey, Learned)>,
    /// Instead of the other cost functions: the pair cost the engine measures while
    /// its output runs at the given rate, answered for every asked rate (generated level 3: one
    /// generated output per pair, so the model predicts the same cost at every rate); None
    /// before 0.4 s of output.
    pub running_cost_fn: Option<fn(f64) -> f64>,
    /// `Host::prior_cost`: the performance test's pair cost in us at an output rate.
    pub prior_fn: fn(f64) -> Option<f64>,
    /// `Host::retry_skip_share`: FISP's 1.10 unless a test sets the Vulkan path's.
    pub skip_share: f64,
    /// `Host::governor_cost`: the governor's average pair cost in us at the output
    /// rate the engine runs at; None by default (no governor).
    pub governor_fn: fn(f64) -> Option<f64>,
}

impl Default for TestHost {
    fn default() -> Self {
        TestHost {
            actions: Vec::new(),
            creates: Vec::new(),
            create_result: Ok(()),
            texture_path: true,
            ready: true,
            render_err: None,
            check_queue: false,
            queued: Vec::new(),
            ended: false,
            renders: Vec::new(),
            retargets: Vec::new(),
            retarget_nan: |_| false,
            retarget_err: |_| false,
            origin_override: None,
            clock: None,
            drop_fn: |_| 0,
            pair_cost_fn: |_| None,
            low_cost_fn: |_| None,
            low_search: false,
            low_enables: 0,
            cost_at_fn: None,
            logs: Vec::new(),
            drop_every_at_60: None,
            shown_at_60: 0,
            last_output_pts: i64::MIN,
            unreleased: Vec::new(),
            cost_limits: Vec::new(),
            learned: Vec::new(),
            running_cost_fn: None,
            prior_fn: |_| None,
            skip_share: rate::LADDER_COST_RETRY_SKIP_SHARE,
            governor_fn: |_| None,
        }
    }
}

impl TestHost {
    fn running_cost(&self) -> Option<Option<f64>> {
        let f = self.running_cost_fn?;
        let c = self.clock?;
        Some((self.last_output_pts >= self.segment_start_pts() + 400_000).then(|| f(c.target_fps)))
    }
    fn segment_start_pts(&self) -> i64 {
        self.queued.first().copied().unwrap_or(i64::MAX / 2)
    }
    fn low_cost(&self, fps: f64) -> Option<f64> {
        if let Some(cost) = self.running_cost() {
            return cost;
        }
        match self.cost_at_fn {
            Some(f) => f(self.last_output_pts, fps, true),
            None => (self.low_cost_fn)(fps),
        }
    }
}

impl Host for TestHost {
    fn emit(&mut self, action: Action) {
        match action {
            Action::Output {
                pts_us, texture, ..
            } => {
                self.last_output_pts = pts_us;
                self.unreleased.push(texture);
                if self.clock.is_some_and(|c| c.target_fps == 60.0) {
                    self.shown_at_60 += 1;
                }
            }
            Action::QueueToEngine { pts_us, .. } => self.queued.push(pts_us),
            Action::EndEngine(_) => self.ended = true,
            _ => {}
        }
        self.actions.push(action);
    }
    fn create_engine(
        &mut self,
        w: i32,
        h: i32,
        source: f64,
        target: f64,
        level: i32,
    ) -> Result<bool, CreateError> {
        self.creates.push((w, h, source, target, level));
        self.create_result.clone()?;
        self.clock = Some(EngineClock {
            source_fps: source,
            target_fps: target,
            origin: (0, 0.0, 0.0),
        });
        self.queued.clear();
        self.ended = false;
        self.low_search = false;
        Ok(self.texture_path)
    }
    fn render(&mut self, index: i32) -> Result<bool, String> {
        self.renders.push(index);
        if let Some(message) = &self.render_err {
            return Err(message.clone());
        }
        if self.check_queue && !self.ended {
            let c = self.clock.expect("engine");
            let pos =
                c.origin.1 + (i64::from(index) - c.origin.0) as f64 * c.source_fps / c.target_fps;
            let needed = if (pos - pos.round()).abs() <= 1e-6 {
                pos.round()
            } else {
                pos.ceil()
            };
            if needed as usize >= self.queued.len() {
                return Ok(false);
            }
        }
        Ok(self.ready)
    }
    fn retarget(&mut self, fps: f64, index: i32) -> Result<f64, String> {
        let call = self.retargets.len();
        self.retargets.push((fps, index));
        if (self.retarget_err)(call) {
            return Err("boom".into());
        }
        if (self.retarget_nan)(call) {
            return Ok(f64::NAN);
        }
        let clock = self.clock.as_mut().expect("engine");
        let us = clock.retarget(fps, i64::from(index));
        match self.origin_override {
            Some((at, origin)) if at == index => {
                clock.origin.2 = origin;
                Ok(origin)
            }
            _ => Ok(us),
        }
    }
    fn pair_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        let c = self.clock?;
        if let Some(cost) = self.running_cost() {
            return cost.map(|p| (p, 1_000_000.0 / c.source_fps));
        }
        let cost = match (self.low_search, self.cost_at_fn) {
            (true, _) => self.low_cost(fps),
            (false, Some(f)) => f(self.last_output_pts, fps, false),
            (false, None) => (self.pair_cost_fn)(fps),
        };
        cost.map(|p| (p, 1_000_000.0 / c.source_fps))
    }
    fn prior_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        let c = self.clock?;
        (self.prior_fn)(fps).map(|p| (p, 1_000_000.0 / c.source_fps))
    }
    fn retry_skip_share(&mut self) -> f64 {
        self.skip_share
    }
    fn governor_cost(&mut self) -> Option<(f64, f64)> {
        let c = self.clock?;
        (self.governor_fn)(c.target_fps).map(|p| (p, 1_000_000.0 / c.source_fps))
    }
    fn low_search_cost(&mut self, fps: f64) -> Option<(f64, f64)> {
        let c = self.clock?;
        self.low_cost(fps).map(|p| (p, 1_000_000.0 / c.source_fps))
    }
    fn log(&mut self, line: &str) {
        self.logs.push(line.to_string());
    }
    fn cost_limited(&mut self, limited: bool, reason: &str) {
        self.cost_limits.push((limited, reason.to_string()));
    }
    fn learned(&mut self, key: LearnedKey) -> Learned {
        self.learned
            .iter()
            .find(|e| e.0 == key)
            .map(|e| e.1.clone())
            .unwrap_or_default()
    }
    fn learn(&mut self, key: LearnedKey, value: &Learned) {
        match self.learned.iter_mut().find(|e| e.0 == key) {
            Some(e) => e.1 = value.clone(),
            None => self.learned.push((key, value.clone())),
        }
    }
    fn enable_low_search(&mut self) -> Result<bool, String> {
        if self.low_cost(60.0).is_none() {
            return Ok(false);
        }
        self.low_search = true;
        self.low_enables += 1;
        Ok(true)
    }
    fn drops(&mut self) -> i64 {
        match self.drop_every_at_60 {
            Some(every) => self.shown_at_60 / every,
            None => (self.drop_fn)(self.last_output_pts),
        }
    }
}

pub struct Rig {
    pub program: Program,
    pub host: TestHost,
    /// Downstream releases every output as soon as it arrives.
    pub auto_release: bool,
    next_id: u64,
}

impl Rig {
    pub fn new(config: Config) -> Rig {
        Rig::with_host(config, TestHost::default())
    }
    pub fn with_host(config: Config, mut host: TestHost) -> Rig {
        let program = Program::new(config, &mut host);
        let mut rig = Rig {
            program,
            host,
            auto_release: true,
            next_id: 0,
        };
        rig.send(Event::InputListenerSet);
        rig
    }
    pub fn send(&mut self, event: Event) {
        self.program.handle(&mut self.host, event);
        while self.auto_release && !self.host.unreleased.is_empty() {
            let texture = self.host.unreleased.remove(0);
            self.program
                .handle(&mut self.host, Event::ReleaseOutput(texture));
        }
    }
    pub fn input(&mut self, pts_us: i64, width: i32, height: i32) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.send(Event::Input(Frame {
            id,
            pts_us,
            width,
            height,
        }));
        id
    }
    pub fn feed(&mut self, pts: &[i64]) {
        for &p in pts {
            self.input(p, W, H);
        }
    }
    /// Outputs as (pts, content), in emission order.
    pub fn outputs(&self) -> Vec<(i64, Content)> {
        self.host
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::Output {
                    pts_us, content, ..
                } => Some((*pts_us, *content)),
                _ => None,
            })
            .collect()
    }
    pub fn count(&self, pred: impl Fn(&Action) -> bool) -> usize {
        self.host.actions.iter().filter(|a| pred(a)).count()
    }
    pub fn statuses(&self) -> Vec<(String, bool)> {
        self.host
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::Status { text, bypassed } => Some((text.clone(), *bypassed)),
                _ => None,
            })
            .collect()
    }
    pub fn source_rates(&self) -> Vec<f64> {
        self.host
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::SourceRate(f) if !f.is_nan() => Some(*f),
                _ => None,
            })
            .collect()
    }
    pub fn clear(&mut self) {
        self.host.actions.clear();
    }
}

pub fn config(target_fps: f64) -> Config {
    Config {
        target_fps,
        hdr: false,
        ladder_rates: Vec::new(),
        drops_counted: false,
        generated_level: 0,
        reduced_search: false,
    }
}

pub fn read_pts(name: &str) -> Vec<i64> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .map(|l| l.trim().parse().unwrap())
        .collect()
}

/// Nearest-microsecond PTS of frame `k` at `num/den` frames per second, from 0.
pub fn cfr(k: i64, num: i64, den: i64) -> i64 {
    (2 * k * 1_000_000 * den + num) / (2 * num)
}

pub const NTSC_FILM: f64 = 24000.0 / 1001.0;
