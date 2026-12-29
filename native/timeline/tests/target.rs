//! InterpolationTarget. Expectations worked out by hand from the IT lines named.

use smooth_timeline::*;

fn mode(id: i32, w: i32, h: i32, hz: f32) -> DisplayMode {
    DisplayMode {
        id,
        physical_width: w,
        physical_height: h,
        refresh_rate: hz,
    }
}

fn display(modes: &[DisplayMode]) -> Display {
    Display {
        refresh_rate: 60.0,
        supported_refresh_rates: modes.iter().map(|m| m.refresh_rate).collect(),
        modes: Some(Modes {
            active: mode(99, 1920, 1080, 60.0),
            supported: modes.to_vec(),
        }),
    }
}

#[test]
fn normalize_rate_removes_float_noise() {
    // IT 159-169.
    assert_eq!(normalize_rate(60.000004), 60.0);
    // round(59.94006f) = 60, off by 0.06; 59.94006 x 1.001 = 60.00000006 -> 60 / 1.001.
    assert_eq!(normalize_rate(59.94006), 60.0 / 1.001);
    assert_eq!(normalize_rate(47.952), 48.0 / 1.001);
    assert_eq!(normalize_rate(90.0), 90.0);
    // Neither 24 (0.5 away) nor 24 / 1.001 (23.5235 is 0.48 from 24): unchanged.
    assert_eq!(normalize_rate(23.5), 23.5);
}

#[test]
fn select_60_prefers_about_60_then_multiple_then_highest() {
    // IT 66-91.
    let t = select(
        &display(&[mode(1, 1920, 1080, 59.94), mode(2, 1920, 1080, 60.0)]),
        "60",
    );
    assert_eq!((t.fps, t.display_mode_id), (60.0, 2));
    let t = select(
        &display(&[mode(1, 1920, 1080, 59.94), mode(2, 1920, 1080, 120.0)]),
        "60",
    );
    assert_eq!(
        (t.fps, t.display_mode_id, t.display_refresh_rate),
        (60.0 / 1.001, 1, 59.94)
    );
    // No ~60 Hz mode: the lowest multiple of 60 (90 / 60 = 1.5 is not), capped at 60 fps.
    let t = select(
        &display(&[mode(1, 1920, 1080, 90.0), mode(2, 1920, 1080, 120.0)]),
        "60",
    );
    assert_eq!((t.fps, t.display_mode_id), (60.0, 2));
    let t = select(&display(&[mode(1, 1920, 1080, 90.0)]), "60");
    assert_eq!((t.fps, t.display_mode_id), (60.0, 1));
    // Highest below 60: its own rate. A 60 Hz mode at another resolution is ignored.
    let t = select(
        &display(&[
            mode(1, 1920, 1080, 50.0),
            mode(2, 1920, 1080, 48.0),
            mode(3, 1280, 720, 60.0),
        ]),
        "60",
    );
    assert_eq!((t.fps, t.display_mode_id), (50.0, 1));
    // Any mode but "max" takes this path.
    assert_eq!(
        select(&display(&[mode(1, 1920, 1080, 90.0)]), "off").fps,
        60.0
    );
}

#[test]
fn select_max_takes_highest_at_current_resolution() {
    // IT 53-64.
    let modes = [
        mode(1, 1920, 1080, 60.0),
        mode(2, 1920, 1080, 120.0),
        mode(3, 1280, 720, 144.0),
    ];
    let t = select(&display(&modes), "max");
    assert_eq!((t.fps, t.display_mode_id), (120.0, 2));
    // No mode at the active resolution: the active mode.
    let t = select(&display(&[mode(3, 1280, 720, 144.0)]), "max");
    assert_eq!((t.fps, t.display_mode_id), (60.0, 99));
}

#[test]
fn select_below_api_23_keeps_the_mode() {
    // IT 45-49.
    let d = Display {
        refresh_rate: 59.94,
        supported_refresh_rates: vec![],
        modes: None,
    };
    assert_eq!(
        select(&d, "max"),
        InterpolationTarget {
            fps: 60.0 / 1.001,
            display_mode_id: 0,
            display_refresh_rate: 59.94
        }
    );
    assert_eq!(select(&d, "60").fps, 60.0);
    assert_eq!(mode_for(&d, 24.0), 0);
}

#[test]
fn ladder_rates_descending_unique_lower() {
    // IT 99-126: target 60; lower than 59.5: 48, 30, 50, 24 (59.94 is not; 45 is
    // another resolution); 48 appears twice.
    let d = Display {
        refresh_rate: 60.0,
        supported_refresh_rates: vec![60.000004, 90.0, 48.0, 30.0, 59.94],
        modes: Some(Modes {
            active: mode(1, 1920, 1080, 60.0),
            supported: vec![
                mode(1, 1920, 1080, 60.0),
                mode(2, 1920, 1080, 50.0),
                mode(3, 1920, 1080, 24.0),
                mode(4, 1920, 1080, 48.0),
                mode(5, 1280, 720, 45.0),
            ],
        }),
    };
    assert_eq!(ladder_rates(&d, 60.0), vec![60.0, 50.0, 48.0, 30.0, 24.0]);
}

#[test]
fn mode_for_lowest_even_multiple() {
    // IT 132-147. For 23.976: 24 / 23.976 = 1.001 (0.1% < 0.5%), 48 -> 2.002, 72 -> 3.003,
    // 120 -> 5.005 all qualify, 60 -> 2.5025 does not; lowest is 24 (id 4); the 24 Hz
    // mode at 720p is ignored.
    let modes = [
        mode(1, 1920, 1080, 60.0),
        mode(2, 1920, 1080, 120.0),
        mode(3, 1920, 1080, 48.0),
        mode(6, 1280, 720, 24.0),
        mode(4, 1920, 1080, 24.0),
        mode(5, 1920, 1080, 72.0),
    ];
    assert_eq!(mode_for(&display(&modes), 24000.0 / 1001.0), 4);
    // Only 60 and 120: 120 (5.005 is within 0.5% of 5).
    assert_eq!(mode_for(&display(&modes[..2]), 24000.0 / 1001.0), 2);
    // 50 fps: 60 / 50 = 1.2, 120 / 50 = 2.4: none.
    assert_eq!(mode_for(&display(&modes[..2]), 50.0), 0);
    assert_eq!(mode_for(&display(&modes), 60.0), 1);
}

#[test]
fn review_lowest_multiple_and_highest_not_last() {
    // IT 77-80: 120 and 180 are both multiples of 60; the lowest wins. Capped at 60 fps.
    let t = select(
        &display(&[mode(1, 1920, 1080, 180.0), mode(2, 1920, 1080, 120.0)]),
        "60",
    );
    assert_eq!((t.fps, t.display_mode_id), (60.0, 2));
    // IT 54-58: the highest, not the last listed.
    let t = select(
        &display(&[mode(1, 1920, 1080, 120.0), mode(2, 1920, 1080, 60.0)]),
        "max",
    );
    assert_eq!((t.fps, t.display_mode_id), (120.0, 1));
}

#[test]
fn fixed_refresh_display_gets_divisor_rungs() {
    // A 60 Hz-only panel: 30 and 20 are shown evenly at 60 Hz.
    let d = Display {
        refresh_rate: 60.0,
        supported_refresh_rates: vec![60.0],
        modes: None,
    };
    assert_eq!(ladder_rates(&d, 60.0), vec![60.0, 30.0, 20.0]);
    // 23.976 source: rungs above 1.01 x source, then the source.
    assert_eq!(
        smooth_timeline::rate::rungs_for(&ladder_rates(&d, 60.0), 24000.0 / 1001.0),
        vec![60.0, 30.0, 24000.0 / 1001.0]
    );
}
