//! Source-rate arithmetic and ladder rungs of `FrameInterpolationShaderProgram`
//! (FISP below; line numbers refer to that file).

use crate::java;

/// Copied frames retained before a native graph exists (FISP 75).
pub const MAX_PENDING_FRAMES: usize = 6;
/// Queued source frames at or after the next output timestamp (FISP 77).
pub const MAX_FRAMES_AHEAD: usize = 8;
/// Owned output textures (FISP 79).
pub const OUTPUT_POOL_SIZE: usize = 4;
/// Input textures forwarded unchanged in bypass mode (FISP 81).
pub const MAX_FORWARDED_INPUTS: usize = 2;
/// Allowed relative deviation of one interval from the nominal one (FISP 83).
pub const INTERVAL_TOLERANCE: f64 = 0.15;
/// Irregular timing events per stream before bypass; bypass needs more (FISP 85).
pub const MAX_IRREGULARITIES: i32 = 4;
/// Source rates at or above this fraction of the target pass through (FISP 87).
pub const HIGH_RATE_RATIO: f64 = 0.99;
/// Frames before a segment's measured rate is trusted for refinement (FISP 89).
pub const MIN_FRAMES_FOR_REFINEMENT: i32 = 48;

/// FISP 91-94, in the same order (the snap loop keeps the first best match).
pub const COMMON_FRAME_RATES: [f64; 13] = [
    24000.0 / 1001.0,
    24.0,
    25.0,
    30000.0 / 1001.0,
    30.0,
    48000.0 / 1001.0,
    48.0,
    50.0,
    60000.0 / 1001.0,
    60.0,
    100.0,
    120000.0 / 1001.0,
    120.0,
];
/// FISP 95.
pub const SNAP_TOLERANCE: f64 = 0.003;

/// Ladder window of output time between drop-counter reads (FISP 103).
pub const LADDER_WINDOW_US: i64 = 500_000;
/// FISP 104-105: a window steps down with at least this many drops and share.
pub const LADDER_MIN_DROPS: i64 = 2;
pub const LADDER_DROP_SHARE: f64 = 0.05;
/// FISP 111-112: drops ignored this long after a start or step, except a
/// window with this share after a step.
pub const LADDER_SETTLE_US: i64 = 2_000_000;
pub const LADDER_SETTLE_DROP_SHARE: f64 = 0.25;
/// FISP 117-119: clean time before one rung up, probation after an up step
/// and the cap of the doubled wait.
pub const LADDER_UP_WAIT_US: i64 = 10_000_000;
pub const LADDER_PROBATION_US: i64 = 10_000_000;
pub const LADDER_MAX_UP_WAIT_US: i64 = 160_000_000;
/// FISP: consecutive windows before the ladder may reach the source rate, which
/// ends interpolation. Heavy windows drop [`LADDER_SETTLE_DROP_SHARE`] of their
/// frames, the rest only count as bad. A stall below 0.25 s touches at most two
/// windows and cannot make both heavy. Both counts restart at every rate change:
/// drops at a higher rate say little about the lower one.
pub const LADDER_SOURCE_HEAVY_WINDOWS: u32 = 2;
pub const LADDER_SOURCE_BAD_WINDOWS: u32 = 3;
/// FISP: output time at a rate that held, without any drop, that halves a doubled up wait.
pub const LADDER_WAIT_DECAY_US: i64 = 60_000_000;
/// FISP: a rung is sustainable when the engine's measured time per
/// source pair at that rate is at most this share of the source interval. The
/// ladder steps down to the highest sustainable rung without waiting for drops
/// (also at a segment start) and never steps up above it; with no sustainable
/// interpolating rung it plays the source rate (plain playback).
pub const LADDER_COST_MARGIN: f64 = 0.85;
/// FISP: the cost step that ends interpolation is a verdict, not one reading.
/// It is judged at the lowest interpolating rung itself: the first this many windows after
/// a rate change or a segment start are ignored (GPU clocks ramp after plain playback, and a
/// single slow pair moves the cost model's EWMA for about 0.5 s), then the median of the
/// predictions of [`LADDER_COST_VERDICT_WINDOWS`] windows must be over the margin.
pub const LADDER_COST_RAMP_WINDOWS: u32 = 2;
pub const LADDER_COST_VERDICT_WINDOWS: usize = 4;
/// FISP: while the cost holds the source rate, the lowest interpolating rung
/// is tried again after this much output time (the cost model does not change while
/// plain), doubling after each failed retry up to the maximum; no more retries in that
/// player session after [`LADDER_COST_RETRIES`] failed ones.
pub const LADDER_COST_RETRY_US: i64 = 30_000_000;
pub const LADDER_COST_MAX_RETRY_US: i64 = 240_000_000;
pub const LADDER_COST_RETRIES: u32 = 3;
/// FISP: a cost retry whose predicted busy share at the lowest interpolating rung
/// (the cost cap's: engine model plus fixed work, the performance test while unmeasured, raised to
/// a kept ramp bound) is over this is skipped and counted as failed: the wait doubles as after a
/// retry that failed. 1.10 is a worker busy for 110% of the interval, which no rate survives. It is
/// above the shares a retry can still hold at and below those of ramp windows that failed.
pub const LADDER_COST_RETRY_SKIP_SHARE: f64 = 1.10;
/// The skip share of a host whose prediction is the whole worker's busy share
/// (`Host::retry_skip_share`; the Vulkan frame path: engine model plus the fixed work it measures).
/// A worker predicted busy for the whole interval or more cannot keep the rate, and the Vulkan
/// path's retries do not beat their prediction. The 1.10 above stays for the GL path, whose
/// prediction is the engine alone, so its retries can hold slightly above 1.0.
pub const LADDER_COST_RETRY_SKIP_SHARE_WORKER: f64 = 1.0;
/// Status prefix while the measured cost holds the source rate (FISP `PLAIN_STATUS`).
pub const PLAIN_STATUS: &str = "Plain playback: device too slow";
/// Status prefix while dropped frames hold the source rate (FISP
/// `PLAIN_DROPS_STATUS`): shown in the popup, no toast (the ladder tries up again).
pub const PLAIN_DROPS_STATUS: &str = "Plain playback for now: frames dropped";
/// Status prefix while the engine runs the reduced motion search
/// (FISP `LOW_SEARCH_STATUS`).
pub const LOW_SEARCH_STATUS: &str = "Reduced motion search";

/// FISP 1314-1319. Even length: the mean of the two middle values, truncated
/// toward zero like Java `long` division (the sum wraps like Java).
///
/// # Panics
/// On an empty slice (Java throws `ArrayIndexOutOfBoundsException`).
pub fn median(values: &[i64]) -> i64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        sorted[mid - 1].wrapping_add(sorted[mid]) / 2
    }
}

/// FISP 1327-1346: the nearest common rate within [`SNAP_TOLERANCE`] (relative
/// to the common rate), else `measured_fps` unchanged. When the winner is an
/// integer rate and its 1000/1001 rate is also within the tolerance (relative
/// to the 1000/1001 rate) and listed, the 1000/1001 rate is returned. So an
/// exact 24, 30 or 60 fps source snaps to 23.976, 29.97 or 59.94; 25, 50 and
/// 100 have no listed 1000/1001 rate and stay.
pub fn snap_frame_rate(measured_fps: f64) -> f64 {
    let mut best = measured_fps;
    let mut best_error = SNAP_TOLERANCE;
    for rate in COMMON_FRAME_RATES {
        let error = (measured_fps - rate).abs() / rate;
        if error < best_error {
            best = rate;
            best_error = error;
        }
    }
    let ntsc = best * 1000.0 / 1001.0;
    // `Math.rint(best) == best`: true exactly for integral (and infinite) values.
    if best == best.round_ties_even()
        && (measured_fps - ntsc).abs() / ntsc < SNAP_TOLERANCE
        && COMMON_FRAME_RATES.contains(&ntsc)
    {
        return ntsc;
    }
    best
}

/// FISP 659-671: ladder rates strictly above `fps * 1.01` and strictly
/// descending (later equal or higher rates are skipped), then `fps`. A rate
/// within 0.5% of an integer multiple (>= 2) of `fps` becomes that exact
/// multiple. `ladder_rates` must be non-empty (FISP 288 substitutes
/// `[targetFps]`; see [`crate::program::Config::ladder_rates`]).
pub fn rungs_for(ladder_rates: &[f64], fps: f64) -> Vec<f64> {
    let mut result = Vec::with_capacity(ladder_rates.len() + 1);
    for &rate in ladder_rates {
        let multiple = java::round(rate / fps);
        let exact = if multiple >= 2 && (rate - multiple as f64 * fps).abs() < 0.005 * rate {
            multiple as f64 * fps
        } else {
            rate
        };
        if exact > fps * 1.01 && result.last().is_none_or(|&last| exact < last) {
            result.push(exact);
        }
    }
    result.push(fps);
    result
}
