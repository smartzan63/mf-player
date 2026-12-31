//! Performance limit: which slider positions the device sustains, from the costs the
//! performance test measured. The test reduces a device to two costs per backend and search
//! (`first_us` for the first generated output of a pair, `extra_us` for each further one), so every
//! position is the same arithmetic the live ladder uses (`VulkanEngine::predicted_pair_us`).

use crate::rate::{rungs_for, LADDER_COST_MARGIN};

/// An output within this many source intervals of a whole source frame is that frame
/// (`vulkan.rs` uses the same constant for its output timing).
pub const EXACT_EPSILON: f64 = 1e-6;

/// Pixels of the test clip (1920x1080), the reference for [`pixel_scale`].
pub const REFERENCE_PIXELS: f64 = 1920.0 * 1080.0;

/// Average generated outputs per source pair, and the share of pairs with at least one, at
/// `level` (the keep rule of `VulkanEngine::generated`). One copy for the engine and the limit.
pub fn generated_per_pair(source: f64, target: f64, level: u8) -> (f64, f64) {
    const PAIRS: u64 = 240;
    let mut per_pair = vec![0usize; PAIRS as usize];
    let mut i = 0i64;
    loop {
        let pos = i as f64 * source / target;
        let nearest = pos.round();
        let (base, frac) = if (pos - nearest).abs() <= EXACT_EPSILON {
            (nearest as u64, 0.0)
        } else {
            (pos.floor() as u64, pos - pos.floor())
        };
        if base >= PAIRS {
            break;
        }
        if frac > 0.0 {
            per_pair[base as usize] += 1;
        }
        i += 1;
    }
    let (mut generated, mut with_any) = (0usize, 0usize);
    for &m in &per_pair {
        let keep = match level {
            0 => m,
            1 => (3 * m).div_ceil(4),
            2 => m.div_ceil(2),
            _ => m.min(1),
        };
        generated += keep;
        with_any += usize::from(keep > 0);
    }
    (
        generated as f64 / PAIRS as f64,
        with_any as f64 / PAIRS as f64,
    )
}

/// Measured cost of one backend and search, in microseconds at the reference size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub first_us: f64,
    pub extra_us: f64,
}

impl Cost {
    /// None unless both terms are finite and non-negative.
    pub fn new(first_us: f64, extra_us: f64) -> Option<Cost> {
        (first_us.is_finite() && extra_us.is_finite() && first_us >= 0.0 && extra_us >= 0.0)
            .then_some(Cost { first_us, extra_us })
    }
}

/// One slider position: generated level and whether it runs the reduced motion search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub name: &'static str,
    pub level: u8,
    pub reduced_search: bool,
}

/// Slider positions, cheapest first (index = slider step): Saver, Low, Medium, High, Max.
pub const POSITIONS: [Position; 5] = [
    Position {
        name: "saver",
        level: 3,
        reduced_search: true,
    },
    Position {
        name: "low",
        level: 3,
        reduced_search: false,
    },
    Position {
        name: "medium",
        level: 2,
        reduced_search: false,
    },
    Position {
        name: "high",
        level: 1,
        reduced_search: false,
    },
    Position {
        name: "max",
        level: 0,
        reduced_search: false,
    },
];

/// What one backend measured: the normal search and the reduced search (GPU only).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Measured {
    pub normal: Option<Cost>,
    pub reduced: Option<Cost>,
}

/// Share of `first` taken for an unmeasured further output when no other measurement exists (the
/// engine's `LOW_SEARCH_EXTRA_SHARE` convention).
pub const EXTRA_FALLBACK_SHARE: f64 = 0.1;

impl Measured {
    /// From `[normal first, normal extra, reduced first, reduced extra]` in us (NaN: unmeasured).
    /// A further output unmeasured in the normal pass (a GPU-only governor that degraded on a slow
    /// device generates one output per pair) takes the reduced pass's (both are one full-resolution
    /// warp plus a mid field), else [`EXTRA_FALLBACK_SHARE`] x `first`; the same for the reduced pass.
    pub fn from_costs(costs: [f64; 4]) -> Measured {
        let [nf, ne, rf, re] = costs;
        let fill = |first: f64, extra: f64, other: f64| {
            if extra.is_finite() {
                extra
            } else if other.is_finite() {
                other.min(first)
            } else {
                EXTRA_FALLBACK_SHARE * first
            }
        };
        Measured {
            normal: Cost::new(nf, fill(nf, ne, re)),
            reduced: Cost::new(rf, fill(rf, re, ne)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// Index into [`rungs_for`]`(ladder_rates, source_fps)` of the highest sustained interpolating
    /// rung; None: none sustained (it would play plain).
    pub rung: Option<usize>,
    /// Predicted time per source pair (scaled) at that rung, or at the lowest interpolating rung
    /// when none is sustained: the number the lock line quotes.
    pub pair_us: f64,
}

/// Predicted time per source pair at `fps` and `level`: `first` for each pair with a generated
/// output plus `extra` for each further one (`VulkanEngine::predict` with both terms measured).
pub fn pair_us(cost: Cost, source_fps: f64, fps: f64, level: u8) -> f64 {
    let (generated, with_any) = generated_per_pair(source_fps, fps, level);
    with_any * cost.first_us + (generated - with_any).max(0.0) * cost.extra_us
}

/// Time a source pair may take: [`LADDER_COST_MARGIN`] x the source interval.
pub fn budget_us(source_fps: f64) -> f64 {
    LADDER_COST_MARGIN * 1_000_000.0 / source_fps
}

/// Weight of a new sample in [`WorkMean`].
pub const WORK_MEAN_ALPHA: f64 = 0.1;
/// Samples before a [`WorkMean`] is used.
pub const WORK_MEAN_MIN_SAMPLES: u32 = 4;

/// Exponentially weighted wall time of one kind of worker work outside the engine's cost
/// model (CPU record and submit plus the fence wait); `None` before [`WORK_MEAN_MIN_SAMPLES`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorkMean {
    mean_us: f64,
    samples: u32,
}

impl WorkMean {
    pub fn add(&mut self, us: f64) {
        self.samples = self.samples.saturating_add(1);
        self.mean_us = if self.samples == 1 {
            us
        } else {
            self.mean_us + WORK_MEAN_ALPHA * (us - self.mean_us)
        };
    }
    pub fn us(&self) -> Option<f64> {
        (self.samples >= WORK_MEAN_MIN_SAMPLES).then_some(self.mean_us)
    }
}

/// Present cost charged to the ladder for a successfully queued output.
/// Discount only acquisition time covered by the lead still available at
/// queue completion. A late or immediate output pays the full wall time.
pub fn present_work_us(elapsed_us: u64, acquire_us: u64, lead_ns: i64) -> u64 {
    let spare_us = lead_ns.max(0) as u64 / 1000;
    elapsed_us.saturating_sub(acquire_us.min(spare_us))
}

/// Worker work per frame outside the engine's cost model, in microseconds: the
/// decoder-input conversion of each source (`source_us`), each output the engine does not
/// generate (a source shown at its own time or a repeat the generated level sheds; a copy,
/// `plain_output_us`) and the present of each output (`present_us`). Unmeasured terms are 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FixedWork {
    pub source_us: f64,
    pub plain_output_us: f64,
    pub present_us: f64,
}

/// [`FixedWork`] per source pair at output rate `fps`. Added to the engine's pair cost, the
/// ladder's fit check becomes the worker's predicted busy share ([`busy_share`]).
pub fn fixed_pair_us(work: FixedWork, source_fps: f64, fps: f64, level: u8) -> f64 {
    if !(source_fps > 0.0 && fps.is_finite() && fps > 0.0) {
        return 0.0;
    }
    let outputs = fps / source_fps;
    let (generated, _) = if fps > source_fps {
        generated_per_pair(source_fps, fps, level)
    } else {
        (0.0, 0.0)
    };
    work.source_us
        + (outputs - generated).max(0.0) * work.plain_output_us
        + outputs * work.present_us
}

/// Which reading a fixed-work prediction used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedReading {
    /// Measured while the output ran at an interpolating rung.
    Interpolating,
    /// Measured while the output ran at the source rate (plain playback). These can read
    /// more than twice the interpolating values (hypothesis: lower clocks at the light plain load
    /// stretch the wall time of each call).
    Plain,
    /// Nothing measured: the fixed work is 0.
    None,
}

impl FixedReading {
    pub fn name(self) -> &'static str {
        match self {
            FixedReading::Interpolating => "interpolating reading",
            FixedReading::Plain => "plain reading",
            FixedReading::None => "no reading",
        }
    }
}

/// The fixed-work terms (`[source, plain output, present]` in us, None unmeasured) read while the
/// output ran at an interpolating rung and at plain.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FixedReadings {
    pub interpolating: [Option<f64>; 3],
    pub plain: [Option<f64>; 3],
}

/// The fixed work to predict output rate `fps` with: at an interpolating rate the
/// interpolating reading, each unmeasured term from the plain one; at the source rate the plain
/// reading, each unmeasured term from the interpolating one. The reading named is the one the
/// first choice came from when it has any term, else the other, else none.
pub fn fixed_for(readings: &FixedReadings, source_fps: f64, fps: f64) -> (FixedWork, FixedReading) {
    let interpolating = fps > source_fps * 1.001;
    let (first, second, kinds) = if interpolating {
        (
            readings.interpolating,
            readings.plain,
            (FixedReading::Interpolating, FixedReading::Plain),
        )
    } else {
        (
            readings.plain,
            readings.interpolating,
            (FixedReading::Plain, FixedReading::Interpolating),
        )
    };
    let term = |i: usize| first[i].or(second[i]).unwrap_or(0.0);
    let reading = if first.iter().any(Option::is_some) {
        kinds.0
    } else if second.iter().any(Option::is_some) {
        kinds.1
    } else {
        FixedReading::None
    };
    (
        FixedWork {
            source_us: term(0),
            plain_output_us: term(1),
            present_us: term(2),
        },
        reading,
    )
}

/// Playback over performance test: the same passes run 1.6-1.8x slower in playback, so the
/// start prediction raises the test's engine cost by the low end. The fixed work is already
/// read in playback.
pub const PRIOR_PLAYBACK_FACTOR: f64 = 1.6;

/// The performance test's prediction per source pair at `fps` for the segment start:
/// the measured engine cost of the position's search at its level, scaled to the stream's pixels
/// and by [`PRIOR_PLAYBACK_FACTOR`], plus the fixed work per pair.
pub fn prior_pair_us(
    cost: Cost,
    scale: f64,
    fixed: FixedWork,
    source_fps: f64,
    fps: f64,
    level: u8,
) -> f64 {
    pair_us(cost, source_fps, fps, level) * scale * PRIOR_PLAYBACK_FACTOR
        + fixed_pair_us(fixed, source_fps, fps, level)
}

pub fn busy_share(pair_us: f64, interval_us: f64) -> f64 {
    if interval_us > 0.0 {
        pair_us / interval_us
    } else {
        f64::INFINITY
    }
}

/// Performance hint rule: cost-limited when the reduced search is active or the top rung's
/// measured cost is over [`LADDER_COST_MARGIN`] x the interval. Unmeasured is not limited.
pub fn perf_hint_rule(low_search: bool, top: Option<(f64, f64)>) -> bool {
    low_search
        || top.is_some_and(|(pair_us, interval_us)| pair_us > LADDER_COST_MARGIN * interval_us)
}

/// Whether the hint session is wanted: `force` is `debug.smooth.perf_hint` (`Some(false)`
/// for 0, `Some(true)` for 1, `None` otherwise), `latched` whether [`perf_hint_rule`] was ever met
/// for this engine, `paused` a lost surface.
pub fn perf_hint_wanted(force: Option<bool>, latched: bool, paused: bool) -> bool {
    force.unwrap_or(latched) && !paused
}

/// Cost scale for another frame size: its pixel count over the clip's (assumption: cost is
/// proportional to pixels; 10-bit and 4K differences beyond that are left to the live model).
pub fn pixel_scale(width: u32, height: u32) -> f64 {
    if width == 0 || height == 0 {
        return 1.0;
    }
    f64::from(width) * f64::from(height) / REFERENCE_PIXELS
}

/// The verdict for one cost and level over the ladder (descending `ladder_rates`, as the player's
/// ladder: [`rungs_for`] adds the source rate as the last, non-interpolating rung).
pub fn step(cost: Cost, scale: f64, source_fps: f64, ladder_rates: &[f64], level: u8) -> Step {
    let rungs = rungs_for(ladder_rates, source_fps);
    let interpolating = &rungs[..rungs.len() - 1];
    let budget = budget_us(source_fps);
    let mut lowest = 0.0;
    for (i, &fps) in interpolating.iter().enumerate() {
        let us = pair_us(cost, source_fps, fps, level) * scale;
        if us <= budget {
            return Step {
                rung: Some(i),
                pair_us: us,
            };
        }
        lowest = us;
    }
    Step {
        rung: None,
        pair_us: lowest,
    }
}

/// Per position (index as [`POSITIONS`]); None: that position was not measured (Saver without a
/// reduced-search cost, any position without a normal cost).
pub fn plan(
    measured: &Measured,
    scale: f64,
    source_fps: f64,
    ladder_rates: &[f64],
) -> [Option<Step>; 5] {
    POSITIONS.map(|p| {
        let cost = if p.reduced_search {
            measured.reduced
        } else {
            measured.normal
        };
        cost.map(|c| step(c, scale, source_fps, ladder_rates, p.level))
    })
}

/// The best position: the highest one that sustains an interpolating rung; None: none does.
pub fn best(plan: &[Option<Step>; 5]) -> Option<usize> {
    (0..POSITIONS.len())
        .rev()
        .find(|&i| plan[i].is_some_and(|s| s.rung.is_some()))
}

/// Highest selectable slider index. Everything is selectable with the bypass on or when no
/// stored result applies (the live cost model then guards alone); otherwise up to the best
/// position, and only Saver when nothing is sustained (it still plays plain, at the least work).
pub fn max_allowed(best: Option<usize>, bypass: bool, applies: bool) -> usize {
    if bypass || !applies {
        return POSITIONS.len() - 1;
    }
    best.unwrap_or(0)
}

/// `first`/`extra` from the mean time per source pair at `fps` measured at level 3 (one generated
/// output per pair) and level 0 (all), for an engine without its own cost model (the NPU).
/// None when the inputs do not give a non-negative cost.
pub fn fit_from_levels(
    source_fps: f64,
    fps: f64,
    level3_pair_us: f64,
    level0_pair_us: f64,
) -> Option<Cost> {
    let (_, any3) = generated_per_pair(source_fps, fps, 3);
    let (all0, any0) = generated_per_pair(source_fps, fps, 0);
    if any3 <= 0.0 || !level3_pair_us.is_finite() || !level0_pair_us.is_finite() {
        return None;
    }
    let first = level3_pair_us / any3;
    let further = all0 - any0;
    let extra = if further > 0.0 {
        ((level0_pair_us - any0 * first) / further).max(0.0)
    } else {
        0.0
    };
    Cost::new(first, extra)
}

/// Whether the performance test runs on its own at a video start (negative: none stored).
/// A failure from another engine version or build runs it once more, because the failing code
/// may have changed. A failure leaves the slider open; the live cost model guards alone.
pub fn first_run_needed(
    result_engine: i32,
    declined_engine: i32,
    failed_engine: i32,
    failed_build: i32,
    engine: i32,
    build: i32,
) -> bool {
    if result_engine == engine || declined_engine == engine {
        return false;
    }
    !(failed_engine == engine && failed_build == build)
}

/// Conditions a result was measured under, or the current ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conditions {
    /// Bumped when an engine change alters its cost (`PerformanceTest.ENGINE_VERSION`).
    pub engine_version: i32,
    pub power_save: bool,
    pub refresh_hz: f64,
    /// Logged only: no rule unless data shows a difference.
    pub charging: bool,
}

/// Whether a stored result applies now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Applies {
    Yes,
    /// Another engine version: the result is stale and the test runs again.
    Rerun,
    /// Measured with another power-save state: the lock is not applied (live model only).
    PowerSave,
    /// Measured at another display refresh rate: the lock is not applied (live model only).
    Refresh,
}

/// Refresh rates within this many Hz count as the same.
pub const REFRESH_TOLERANCE_HZ: f64 = 0.5;

pub fn applies(stored: &Conditions, now: &Conditions) -> Applies {
    if stored.engine_version != now.engine_version {
        Applies::Rerun
    } else if stored.power_save != now.power_save {
        Applies::PowerSave
    } else if (stored.refresh_hz - now.refresh_hz).abs().is_nan()
        || (stored.refresh_hz - now.refresh_hz).abs() > REFRESH_TOLERANCE_HZ
    {
        Applies::Refresh
    } else {
        Applies::Yes
    }
}
