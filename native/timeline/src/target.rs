//! Pure parts of `InterpolationTarget` (IT below; line numbers refer to that
//! file), with the Android `Display` passed in as plain data.
//!
//! Refresh rates stay `f32` like `Display.Mode.getRefreshRate()`. Java mixes
//! `float` and `double` here, and the port keeps each operation in the type
//! Java evaluates it in: `rate - 60` and comparisons of two refresh rates are
//! `float`, `rate / 60.0`, `rate * 1.001` and `rate / fps` are `double`.

use crate::java;

pub const MODE_OFF: &str = "off";
pub const MODE_60: &str = "60";
pub const MODE_MAX: &str = "max";

/// IT 20.
const RATE_EPSILON: f64 = 0.5;

/// One `Display.Mode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayMode {
    pub id: i32,
    pub physical_width: i32,
    pub physical_height: i32,
    pub refresh_rate: f32,
}

/// What IT reads from a `Display`.
#[derive(Clone, Debug, PartialEq)]
pub struct Display {
    /// `getRefreshRate()`, used below API 23 only.
    pub refresh_rate: f32,
    /// `getSupportedRefreshRates()`.
    pub supported_refresh_rates: Vec<f32>,
    /// `getMode()` and `getSupportedModes()`; `None` below API 23.
    pub modes: Option<Modes>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Modes {
    pub active: DisplayMode,
    pub supported: Vec<DisplayMode>,
}

/// IT 22-33.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterpolationTarget {
    /// Interpolation output rate.
    pub fps: f64,
    /// Display mode to request, or 0 to keep the current mode.
    pub display_mode_id: i32,
    /// Refresh rate of the requested (or current) display mode.
    pub display_refresh_rate: f32,
}

/// IT 35-37.
pub fn is_enabled(mode: Option<&str>) -> bool {
    mode == Some(MODE_60) || mode == Some(MODE_MAX)
}

/// IT 149-151.
fn same_resolution(a: &DisplayMode, b: &DisplayMode) -> bool {
    a.physical_width == b.physical_width && a.physical_height == b.physical_height
}

/// IT 153-156.
fn is_multiple_of_60(rate: f32) -> bool {
    let ratio = rate as f64 / 60.0;
    (ratio - java::round(ratio) as f64).abs() * 60.0 < RATE_EPSILON
}

/// IT 159-169: removes float noise (60.000004 -> 60, 59.94006 -> 60000/1001).
/// `Math.round(rate)` is the `float` overload here (an `int`), the NTSC one
/// the `double` overload.
pub fn normalize_rate(rate: f32) -> f64 {
    let rounded = java::round_f32(rate) as f64;
    if (rate as f64 - rounded).abs() < 0.01 {
        return rounded;
    }
    let scaled = rate as f64 * 1.001;
    let ntsc = java::round(scaled) as f64;
    if (scaled - ntsc).abs() < 0.01 {
        return ntsc / 1.001;
    }
    rate as f64
}

/// IT 44-92. `mode` other than [`MODE_MAX`] takes the [`MODE_60`] path, like
/// the Java.
pub fn select(display: &Display, mode: &str) -> InterpolationTarget {
    let Some(modes) = &display.modes else {
        let current = display.refresh_rate;
        let fps = if mode == MODE_MAX {
            normalize_rate(current)
        } else {
            60.0
        };
        return InterpolationTarget {
            fps,
            display_mode_id: 0,
            display_refresh_rate: current,
        };
    };
    let active = &modes.active;
    let target = |m: &DisplayMode, fps: f64| InterpolationTarget {
        fps,
        display_mode_id: m.id,
        display_refresh_rate: m.refresh_rate,
    };
    if mode == MODE_MAX {
        let mut best: Option<&DisplayMode> = None;
        for candidate in &modes.supported {
            if same_resolution(candidate, active)
                && best.is_none_or(|b| candidate.refresh_rate > b.refresh_rate)
            {
                best = Some(candidate);
            }
        }
        let best = best.unwrap_or(active);
        return target(best, normalize_rate(best.refresh_rate));
    }

    let mut best: Option<&DisplayMode> = None;
    let mut multiple: Option<&DisplayMode> = None;
    let mut highest: Option<&DisplayMode> = None;
    for candidate in &modes.supported {
        if !same_resolution(candidate, active) {
            continue;
        }
        let rate = candidate.refresh_rate;
        // `Math.abs(rate - 60)`: float subtraction and float abs.
        if (((rate - 60.0f32).abs()) as f64) < RATE_EPSILON {
            if best.is_none_or(|b| (rate - 60.0f32).abs() < (b.refresh_rate - 60.0f32).abs()) {
                best = Some(candidate);
            }
        } else if rate > 60.0f32
            && is_multiple_of_60(rate)
            && multiple.is_none_or(|m| rate < m.refresh_rate)
        {
            multiple = Some(candidate);
        }
        if highest.is_none_or(|h| rate > h.refresh_rate) {
            highest = Some(candidate);
        }
    }
    if let Some(best) = best {
        return target(best, normalize_rate(best.refresh_rate));
    }
    let chosen = multiple.or(highest).unwrap_or(active);
    // `Math.min(60, normalizeRate(...))`: double min; normalize_rate is never NaN
    // for a finite rate, so plain comparison matches.
    let fps = normalize_rate(chosen.refresh_rate);
    target(chosen, if 60.0 <= fps { 60.0 } else { fps })
}

/// IT 99-126: `target_fps` first, then every lower normalized refresh rate
/// (more than [`RATE_EPSILON`] below it), descending, without duplicates (a
/// `TreeSet<Double>` in reverse order, so `Double.compare` decides both).
pub fn ladder_rates(display: &Display, target_fps: f64) -> Vec<f64> {
    let mut rates = vec![target_fps];
    let mut add_lower = |rate: f32| {
        let normalized = normalize_rate(rate);
        if normalized < target_fps - RATE_EPSILON {
            rates.push(normalized);
        }
    };
    for &rate in &display.supported_refresh_rates {
        add_lower(rate);
    }
    if let Some(modes) = &display.modes {
        for candidate in &modes.supported {
            if same_resolution(candidate, &modes.active) {
                add_lower(candidate.refresh_rate);
            }
        }
    }
    rates.sort_by(|a, b| java::compare(*b, *a));
    rates.dedup_by(|a, b| java::compare(*a, *b).is_eq());
    // A fixed-refresh display (no rate below the target) still shows
    // target / n evenly, so those become rungs too.
    if rates.len() == 1 {
        let mut n = 2.0;
        while target_fps / n >= MIN_DIVISOR_RUNG {
            rates.push(target_fps / n);
            n += 1.0;
        }
    }
    rates
}

/// Lowest target / n rung added on a fixed-refresh display.
pub const MIN_DIVISOR_RUNG: f64 = 20.0;

/// IT 132-147: the lowest-rate mode at the current resolution that is an
/// integer multiple (>= 1) of `fps` within 0.5% of that multiple, or 0. Ties
/// keep the first listed mode.
pub fn mode_for(display: &Display, fps: f64) -> i32 {
    let Some(modes) = &display.modes else {
        return 0;
    };
    let mut best: Option<&DisplayMode> = None;
    for candidate in &modes.supported {
        let ratio = candidate.refresh_rate as f64 / fps;
        let multiple = java::round(ratio);
        if same_resolution(candidate, &modes.active)
            && multiple >= 1
            && (ratio - multiple as f64).abs() < 0.005 * multiple as f64
            && best.is_none_or(|b| candidate.refresh_rate < b.refresh_rate)
        {
            best = Some(candidate);
        }
    }
    best.map_or(0, |b| b.id)
}
