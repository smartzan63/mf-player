//! Pure arithmetic. Each expectation is worked out by hand from the Java
//! lines named in the test; the comment shows the arithmetic.

use smooth_timeline::java;
use smooth_timeline::{median, rungs_for, snap_frame_rate};

const FILM: f64 = 24000.0 / 1001.0;
const NTSC: f64 = 30000.0 / 1001.0;

#[test]
fn math_round_is_floor_of_x_plus_half() {
    // Math.round(double): floor(x + 0.5) exactly. Rust's round() gives -3 and -1 here.
    assert_eq!(java::round(2.5), 3);
    assert_eq!(java::round(-2.5), -2);
    assert_eq!(java::round(-0.5), 0);
    assert_eq!(java::round(-1.5), -1);
    assert_eq!(java::round(-1.5000001), -2);
    // Java 7+ does not round the addition: the largest double below 0.5 rounds to 0.
    assert_eq!(java::round(0.49999999999999994), 0);
    assert_eq!(java::round(f64::NAN), 0);
    assert_eq!(java::round(1e300), i64::MAX);
    assert_eq!(java::round(-1e300), i64::MIN);
    // Math.round(float) -> int, same rule.
    assert_eq!(java::round_f32(-2.5), -2);
    assert_eq!(java::round_f32(2.5), 3);
    assert_eq!(java::round_f32(60.000004), 60);
}

#[test]
fn format3_rounds_shortest_digits_half_up() {
    assert_eq!(java::format3(FILM), "23.976");
    assert_eq!(java::format3(60.0), "60.000");
    // Shortest digits "0.0625" round half up to 0.063 (Rust's {:.3} gives 0.062).
    assert_eq!(java::format3(0.0625), "0.063");
    assert_eq!(java::format3(59.9995), "60.000");
    assert_eq!(java::format3(999.9996), "1000.000");
}

#[test]
fn median_truncates_like_long_division() {
    // FISP 1314-1319. A real first window, sorted: [41000,41000,42000,42000,42000].
    assert_eq!(median(&[41000, 42000, 42000, 41000, 42000]), 42000);
    // Even: (2 + 3) / 2 = 2; (-3 + -2) / 2 = -2 (toward zero, not -3).
    assert_eq!(median(&[4, 1, 3, 2]), 2);
    assert_eq!(median(&[-3, -2]), -2);
}

#[test]
fn snap_prefers_1000_1001_rates() {
    // Real 23.976 window, mean 208000 / 5 = 41600 us = 24.0385 fps. Errors: 24 -> 0.16%,
    // 23.976 -> 0.26%, both < 0.3%; 24 wins the loop, then the NTSC check (0.26% < 0.3%,
    // 24000/1001 listed) returns 23.976 (FISP 1330-1344).
    assert_eq!(snap_frame_rate(1e6 / 41600.0), FILM);
    // Exact integer rates with a listed 1000/1001 rate become that rate (error 0.1%).
    assert_eq!(snap_frame_rate(24.0), FILM);
    assert_eq!(snap_frame_rate(30.0), NTSC);
    assert_eq!(snap_frame_rate(60.0), 60000.0 / 1001.0);
    assert_eq!(snap_frame_rate(120.0), 120000.0 / 1001.0);
    // 25000/1001, 50000/1001 and 100000/1001 are not listed: the integer stays.
    assert_eq!(snap_frame_rate(25.0), 25.0);
    assert_eq!(snap_frame_rate(50.0), 50.0);
    assert_eq!(snap_frame_rate(100.0), 100.0);
    // 24.07: 0.29% from 24, 0.39% from 23.976: the integer wins.
    assert_eq!(snap_frame_rate(24.07), 24.0);
    // Nearest-ms 29.97 window, mean 33400 us = 29.9401: 0.10% from 29.97, 0.20% from 30.
    assert_eq!(snap_frame_rate(1e6 / 33400.0), NTSC);
    // Mean 41000 us = 24.39 fps: 1.6% from 24, nothing within 0.3%: unchanged.
    assert_eq!(snap_frame_rate(1e6 / 41000.0), 1e6 / 41000.0);
}

#[test]
fn rungs_snap_to_exact_multiples() {
    // FISP 659-671. 120/23.976 = 5.005 -> 5, |120 - 119.88| = 0.12 < 0.6: 5 x fps.
    // 60/23.976 = 2.5025 -> 3, |60 - 71.93| = 11.9: 60 stays. 48 -> 2, 0.048 < 0.24: 2 x fps.
    assert_eq!(
        rungs_for(&[120.0, 60.0, 48.0], FILM),
        vec![5.0 * FILM, 60.0, 2.0 * FILM, FILM]
    );
    assert_eq!(rungs_for(&[60.0], FILM), vec![60.0, FILM]);
    // 29.97: 60 -> 2 x 29.97 = 59.94, so rung 0 is not the target.
    assert_eq!(rungs_for(&[60.0], NTSC), vec![2.0 * NTSC, NTSC]);
    // 59.94 also becomes 2 x 29.97, not below the previous rung: skipped.
    assert_eq!(
        rungs_for(&[60.0, 60000.0 / 1001.0], NTSC),
        vec![2.0 * NTSC, NTSC]
    );
    // 72 for 25: 72/25 = 2.88 -> 3, |72 - 75| = 3 >= 0.36: 72, above the previous 60: skipped.
    assert_eq!(rungs_for(&[60.0, 72.0, 50.0], 25.0), vec![60.0, 50.0, 25.0]);
    // multiple 1 is never snapped; 50.6 > 50 x 1.01 = 50.5.
    assert_eq!(rungs_for(&[50.6], 50.0), vec![50.6, 50.0]);
    // 60 is not above 59.94 x 1.01 = 60.54: only the source remains.
    assert_eq!(rungs_for(&[60.0], 60000.0 / 1001.0), vec![60000.0 / 1001.0]);
}

#[test]
fn review_edge_values() {
    // Largest f32 below 0.5: floor(x + 0.5) exactly is 0; adding 0.5f in float rounds to 1.
    assert_eq!(java::round_f32(f32::from_bits(0.5f32.to_bits() - 1)), 0);
    // FISP 1318 sums two longs: MAX + MAX wraps to -2, / 2 = -1.
    assert_eq!(median(&[i64::MAX, i64::MAX]), -1);
}
