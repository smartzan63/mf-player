//! The FISP state machine driven by real and synthetic timestamp lists.
//!
//! Every expected value is worked out by hand from the FISP lines named in
//! the comments; integer PTS expectations use the exact rational form
//! (`cfr(k, 60, 1)` is round(k * 1e6 / 60)) instead of the code under test.

mod common;

use common::*;
use smooth_timeline::*;

fn interpolated(rig: &Rig) -> Vec<(i64, i32)> {
    rig.outputs()
        .into_iter()
        .filter_map(|(pts, c)| match c {
            Content::Interpolated(k) => Some((pts, k)),
            Content::Source(_) => None,
        })
        .collect()
}

fn pts_of_output(rig: &Rig, k: i32) -> i64 {
    interpolated(rig)
        .into_iter()
        .find(|&(_, i)| i == k)
        .expect("output emitted")
        .0
}

#[test]
fn real_23976_with_ms_mux_rounding_interpolates_whole_clip() {
    for file in ["steady-pts-us.txt", "scene-cut-pts-us.txt"] {
        let pts = read_pts(file);
        let mut rig = Rig::new(config(60.0));
        rig.feed(&pts);
        rig.send(Event::EndOfInput);
        let first = pts[0];
        // First window: intervals 41/42/42/41/42 ms or 41/42/42/42/41, median
        // 42000, mean 41600 us -> 24.038 fps -> snapped to 24000/1001 (see rate.rs).
        assert_eq!(rig.source_rates(), vec![NTSC_FILM], "{file}");
        assert_eq!(rig.host.creates, vec![(W, H, NTSC_FILM, 60.0, 0)]);
        // No break: max |interval - 41708.3| is 708 us (< 15% = 6256 us), max drift from the
        // constant-rate clock 833 us (< 20854 us), checked over the files with awk.
        assert_eq!(
            rig.count(|a| matches!(a, Action::EndEngine(Some(_)))),
            0,
            "{file}"
        );
        // FISP 649 with origin 0 and 60 fps: first + round(k * 1e6 / 60). Span is
        // 4963000 us in both files; k * 16666.67 <= 4963000 up to k = 297 (FISP 576).
        let expected: Vec<(i64, i32)> = (0..298)
            .map(|k| (first + cfr(k, 60, 1), k as i32))
            .collect();
        assert_eq!(interpolated(&rig), expected, "{file}");
        assert!(expected[297].0 <= *pts.last().unwrap());
        // FISP 520-522 then 633-641: destroy, end the output stream, reset.
        let end = rig
            .host
            .actions
            .iter()
            .position(|a| *a == Action::EndOfOutputStream)
            .expect("stream end");
        assert_eq!(rig.host.actions[end - 1], Action::DestroyEngine, "{file}");
        assert!(matches!(rig.host.actions[end + 1], Action::SourceRate(f) if f.is_nan()));
        assert!(rig
            .statuses()
            .contains(&("Interpolating 23.976 \u{2192} 60.000 fps".into(), false)));
    }
}

#[test]
fn ntsc_2997_runs_at_target_although_rung_0_is_5994() {
    // Nearest-ms 29.97: 0, 33000, 67000, 100000, 133000, 167000, ...
    let pts: Vec<i64> = (0..12)
        .map(|k| (cfr(k, 30000, 1001) + 500) / 1000 * 1000)
        .collect();
    assert_eq!(pts[..6], [0, 33000, 67000, 100000, 133000, 167000]);
    let mut cfg = config(60.0);
    cfg.ladder_rates = vec![60.0];
    let mut rig = Rig::new(cfg);
    rig.feed(&pts);
    // Mean 167000 / 5 = 33400 us -> 29.94 fps -> 29.97 (rate.rs).
    let ntsc = 30000.0 / 1001.0;
    assert_eq!(rig.source_rates(), vec![ntsc]);
    // FISP 664: 60 / 29.97 -> 2, |60 - 59.94| < 0.3: rung 0 is 59.94, but FISP 678 starts
    // the output at targetFps and the engine was created at 60 (FISP 938-939).
    assert_eq!(rig.program.rungs(), &[2.0 * ntsc, ntsc]);
    assert_eq!(rig.program.output_fps(), 60.0);
    assert_eq!(rig.host.creates[0].3, 60.0);
    let out = interpolated(&rig);
    assert_eq!(out[..4], [(0, 0), (16667, 1), (33333, 2), (50000, 3)]);
}

#[test]
fn pal_25_exact() {
    let pts: Vec<i64> = (0..6).map(|k| cfr(k, 25, 1)).collect();
    let mut rig = Rig::new(config(60.0));
    rig.feed(&pts);
    // Mean 40000 us -> 25, no listed 25000/1001: stays 25.
    assert_eq!(rig.source_rates(), vec![25.0]);
    assert_eq!(rig.host.creates, vec![(W, H, 25.0, 60.0, 0)]);
    assert_eq!(rig.program.mode(), Mode::Interpolating);
}

#[test]
fn precise_sixty_fps_source_stays_at_sixty_and_bypasses() {
    let pts: Vec<i64> = (0..8).map(|k| cfr(k, 60, 1)).collect();
    let mut rig = Rig::new(config(60.0));
    rig.feed(&pts);
    // The precise 60 fps source still bypasses interpolation at a 60 fps target.
    assert_eq!(rig.source_rates(), vec![60.0]);
    assert!(rig.host.creates.is_empty());
    assert_eq!(rig.program.mode(), Mode::Bypass);
    assert_eq!(
        rig.statuses().last().unwrap(),
        &(
            "Source 60.000 fps is not below target 60.000 fps; playing unchanged".to_string(),
            true
        )
    );
    // Original timestamps: six copies, then two forwarded inputs (FISP 356, 553-557).
    let out = rig.outputs();
    let expected: Vec<(i64, Content)> = (0..8)
        .map(|k| (pts[k], Content::Source(k as u64)))
        .collect();
    assert_eq!(out, expected);
    assert!(rig.host.actions.iter().any(|a| matches!(
        a,
        Action::Output {
            texture: Texture::Input(7),
            ..
        }
    )));
}

#[test]
fn high_rate_threshold_is_099_of_target() {
    let pts: Vec<i64> = (0..6).map(|k| cfr(k, 50, 1)).collect();
    // 50 >= 50.5 x 0.99 = 49.995: bypass.
    let mut rig = Rig::new(config(50.5));
    rig.feed(&pts);
    assert_eq!(rig.program.mode(), Mode::Bypass);
    assert!(rig.host.creates.is_empty());
    // 50 < 50.6 x 0.99 = 50.094: interpolate.
    let mut rig = Rig::new(config(50.6));
    rig.feed(&pts);
    assert_eq!(rig.program.mode(), Mode::Interpolating);
    assert_eq!(rig.host.creates, vec![(W, H, 50.0, 50.6, 0)]);
}

#[test]
fn irregular_timing_reaches_bypass() {
    // Intervals alternate 20 ms / 40 ms. Every window of six has intervals
    // [20, 40, 20, 40, 20] ms, median 20 ms, so j = 1 is irregular: the two
    // frames before the break pass through (FISP 899-911). Windows close at
    // frames 5, 7, 9, 11 (irregularities 1-4) and 13 (5 > 4: bypass).
    let pts: Vec<i64> = (0..15).map(|k| k / 2 * 60000 + k % 2 * 20000).collect();
    let mut rig = Rig::new(config(60.0));
    rig.feed(&pts[..13]);
    assert_eq!(rig.program.irregularities(), 4);
    assert_eq!(rig.program.mode(), Mode::Detecting);
    assert_eq!(rig.outputs().len(), 8);
    rig.feed(&pts[13..14]);
    assert_eq!(rig.program.irregularities(), 5);
    assert_eq!(rig.program.mode(), Mode::Bypass);
    assert_eq!(
        rig.statuses().last().unwrap(),
        &(
            "Irregular frame timing (variable frame rate or discontinuities)".to_string(),
            true
        )
    );
    assert!(rig.source_rates().is_empty());
    rig.feed(&pts[14..]);
    let expected: Vec<(i64, Content)> = (0..15)
        .map(|k| (pts[k], Content::Source(k as u64)))
        .collect();
    assert_eq!(rig.outputs(), expected);
    assert!(rig.host.creates.is_empty());
}

#[test]
fn resolution_change_mid_window_passes_leading_frames() {
    let mut rig = Rig::new(config(60.0));
    for k in 0..3 {
        rig.input(cfr(k, 25, 1), 1920, 1080);
    }
    for k in 3..6 {
        rig.input(cfr(k, 25, 1), 1280, 720);
    }
    // FISP 862-877: 3 of 6 frames share the first size; they pass through, no irregularity.
    assert_eq!(
        rig.outputs(),
        vec![
            (0, Content::Source(0)),
            (40000, Content::Source(1)),
            (80000, Content::Source(2))
        ]
    );
    assert!(rig.host.creates.is_empty());
    assert_eq!(rig.program.irregularities(), 0);
    for k in 6..9 {
        rig.input(cfr(k, 25, 1), 1280, 720);
    }
    // Six 720p frames at 40 ms: 25 fps from 120000. Outputs 120000 + round(k * 1e6 / 60)
    // while <= 320000: k = 0..12.
    assert_eq!(rig.host.creates, vec![(1280, 720, 25.0, 60.0, 0)]);
    let out = rig.outputs();
    assert_eq!(out.len(), 3 + 13);
    assert_eq!(out[3], (120000, Content::Interpolated(0)));
    assert_eq!(out[4], (136667, Content::Interpolated(1)));
    assert_eq!(out[15], (320000, Content::Interpolated(12)));
    // Back to 1080p while interpolating: break, drain (output 13 at 336667 > 320000 is
    // already past the last input, FISP 629), destroy, detect again.
    rig.input(cfr(9, 25, 1), 1920, 1080);
    assert!(rig
        .host
        .actions
        .contains(&Action::EndEngine(Some(BreakReason::Resolution {
            width: 1920,
            height: 1080
        }))));
    assert_eq!(rig.host.actions.last(), Some(&Action::DestroyEngine));
    assert_eq!(rig.program.mode(), Mode::Detecting);
    assert_eq!(rig.program.irregularities(), 0);
}

#[test]
fn precise_integer_timestamps_do_not_restart_interpolation() {
    for rate in [24, 30, 48, 60] {
        let pts: Vec<i64> = (0..720).map(|k| cfr(k, rate, 1)).collect();
        let mut rig = Rig::new(config(120.0));
        rig.feed(&pts);
        assert_eq!(rig.source_rates(), vec![rate as f64]);
        assert_eq!(rig.host.creates.len(), 1);
    }
}

fn ambiguous_start_then_exact_24() -> Vec<i64> {
    let mut pts: Vec<i64> = (0..507).map(|k| cfr(k, 24, 1)).collect();
    for pts_us in &mut pts[..6] {
        *pts_us = (*pts_us + 500) / 1000 * 1000;
    }
    pts
}

#[test]
fn drift_refines_interval_kept_across_flush_cleared_at_eos() {
    // A millisecond-rounded first window defaults to 23.976. Precise 24 fps follows.
    // Frame k is expected at k x 41708.33 us. The drift
    // -k x 41.67 us first exceeds half an interval (20854.17) at k = 501 (-20875 us;
    // k = 500 gives -20833.67). 501 frames >= max(48, 0): refine (FISP 838-840) to
    // (pts[500] - 0) / 500 = 20833333 / 500 us, no irregularity.
    let pts = ambiguous_start_then_exact_24();
    let mut rig = Rig::new(config(60.0));
    rig.feed(&pts[..501]);
    assert_eq!(rig.source_rates(), vec![NTSC_FILM]);
    assert!(rig
        .host
        .actions
        .iter()
        .all(|a| !matches!(a, Action::EndEngine(_))));
    rig.feed(&pts[501..502]);
    let drift = rig.host.actions.iter().find_map(|a| match a {
        Action::EndEngine(Some(BreakReason::Drift { drift_us, refined })) => {
            Some((*drift_us, *refined))
        }
        _ => None,
    });
    let (drift_us, refined) = drift.expect("drift break");
    assert!(refined && (drift_us + 20875.0).abs() < 1.0, "{drift_us}");
    let refined_us = 20833333.0 / 500.0;
    assert_eq!(rig.program.refined_interval_us(), refined_us);
    assert_eq!(rig.program.refinement_frames(), 501);
    assert_eq!(rig.program.irregularities(), 0);
    // The drained segment is destroyed; frames 501..506 form the next window. Its median
    // (41667) is within 15% of the refined interval: 1e6 / refined, not snapped (FISP 915-917).
    rig.feed(&pts[502..507]);
    let refined_fps = 1e6 / refined_us;
    assert_eq!(rig.source_rates(), vec![NTSC_FILM, refined_fps]);
    assert_eq!(rig.program.segment_first_pts_us(), pts[501]);

    // A seek keeps the refinement (FISP 432-460 never touches it).
    rig.send(Event::Flush);
    let seek: Vec<i64> = (0..6).map(|k| 100_000_000 + cfr(k, 24, 1)).collect();
    rig.feed(&seek);
    assert_eq!(*rig.source_rates().last().unwrap(), refined_fps);

    // End of stream clears it (FISP 639-640): the next stream snaps again.
    rig.send(Event::EndOfInput);
    assert!(rig.host.actions.contains(&Action::EndOfOutputStream));
    assert!(rig.program.refined_interval_us().is_nan());
    rig.feed(&pts[..6]);
    assert_eq!(*rig.source_rates().last().unwrap(), NTSC_FILM);
}

#[test]
fn eos_drains_short_clip_and_rejects_late_input() {
    let mut rig = Rig::new(config(60.0));
    rig.auto_release = false;
    let pts: Vec<i64> = (0..4).map(|k| cfr(k, 25, 1)).collect();
    rig.feed(&pts);
    assert!(rig.outputs().is_empty());
    rig.clear();
    rig.send(Event::EndOfInput);
    // FISP 851-855 + 992-995: four regular frames still interpolate, then end at once.
    let head: Vec<Action> = rig.host.actions[..7].to_vec();
    assert_eq!(head[0], Action::SourceRate(25.0));
    assert_eq!(head[1], Action::QueueToEngine { id: 0, pts_us: 0 });
    assert_eq!(
        head[5],
        Action::Status {
            text: "Interpolating 25.000 \u{2192} 60.000 fps".into(),
            bypassed: false
        }
    );
    assert_eq!(head[6], Action::EndEngine(None));
    // Four pool slots, none released: four outputs, then the pump stalls.
    assert_eq!(rig.outputs().len(), 4);
    assert_eq!(rig.program.mode(), Mode::Draining);
    // Input after end of input is returned unused (FISP 335-341); no credit after end.
    rig.clear();
    rig.input(1_000_000, W, H);
    assert_eq!(rig.host.actions, vec![Action::InputProcessed(4)]);
    // Downstream releases: outputs k = 0..7 at round(k * 1e6 / 60) <= 120000; output 8
    // (133333) would pass the last input, so the segment is drained (FISP 629-631).
    rig.auto_release = true;
    let held = std::mem::take(&mut rig.host.unreleased);
    for t in held {
        rig.send(Event::ReleaseOutput(t));
    }
    let expected: Vec<(i64, i32)> = (0..8).map(|k| (cfr(k, 60, 1), k as i32)).collect();
    assert_eq!(interpolated(&rig), expected[4..]);
    let end = rig
        .host
        .actions
        .iter()
        .position(|a| *a == Action::EndOfOutputStream)
        .expect("stream end");
    assert_eq!(rig.host.actions[end - 1], Action::DestroyEngine);
    // After the reset (FISP 638) credits return for the next stream: 6 minus the one left.
    assert_eq!(
        rig.host.actions[end + 1..]
            .iter()
            .filter(|a| **a == Action::ReadyForInput)
            .count(),
        5
    );
    assert_eq!(rig.program.mode(), Mode::Detecting);
}

#[test]
fn single_frame_stream_passes_through() {
    let mut rig = Rig::new(config(60.0));
    rig.input(5000, W, H);
    rig.send(Event::EndOfInput);
    // FISP 882-885: fewer than two frames.
    assert_eq!(rig.outputs(), vec![(5000, Content::Source(0))]);
    assert!(rig.host.actions.contains(&Action::EndOfOutputStream));
}

#[test]
fn render_not_ready_stalls_then_fails_at_eight_frames_ahead() {
    let mut host = TestHost::default();
    host.ready = false;
    let mut rig = Rig::with_host(config(60.0), host);
    rig.feed(&(0..7).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert!(rig.outputs().is_empty());
    assert!(!rig.program.is_failed());
    // The 8th queued frame: render still false with 8 frames ahead (FISP 607-609).
    rig.feed(&[cfr(7, 25, 1)]);
    assert!(rig.program.is_failed());
    let message = "Native render needs more than 8 future frames".to_string();
    assert!(rig.host.actions.ends_with(&[
        Action::DestroyEngine,
        Action::Status {
            text: format!("Interpolation error: {message}"),
            bypassed: true
        },
        Action::Error {
            message,
            pts_us: None
        },
    ]));
    rig.clear();
    rig.feed(&[cfr(8, 25, 1)]);
    assert_eq!(rig.host.actions, vec![Action::InputProcessed(8)]);
    // Flush clears the failure (FISP 456).
    rig.send(Event::Flush);
    assert!(!rig.program.is_failed());
}

#[test]
fn draining_render_failure_is_an_error() {
    let mut host = TestHost::default();
    host.ready = false;
    let mut rig = Rig::with_host(config(60.0), host);
    rig.feed(&[0, 40000, 80000]);
    rig.send(Event::EndOfInput);
    assert_eq!(
        rig.host.actions.last(),
        Some(&Action::Error {
            message: "Native render failed after end at output 0".into(),
            pts_us: None
        })
    );
}

fn ladder_config() -> Config {
    Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0, 50.0],
        drops_counted: true,
        generated_level: 0,
        reduced_search: false,
    }
}

/// Cumulative drops by the last output shown: 3 from 2.0 s, 13 from 13.0 s.
fn ladder_drops(last_output_pts: i64) -> i64 {
    if last_output_pts >= 13_000_000 {
        13
    } else if last_output_pts >= 2_000_000 {
        3
    } else {
        0
    }
}

/// One window steps down only when a cost says the rung is over the budget: here the
/// governor's average (40 ms per pair, over 0.85 of a 25 or 23.976 fps source interval), so the
/// tests of the step mechanics keep their traces. No other ladder rule reads the governor.
fn governor_over(_fps: f64) -> Option<f64> {
    Some(40_000.0)
}

fn ladder_rig(frames: i64) -> Rig {
    let mut host = TestHost::default();
    host.drop_fn = ladder_drops;
    host.governor_fn = governor_over;
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..frames).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    rig
}

#[test]
fn ladder_steps_down_up_and_doubles_the_wait_on_probation() {
    // 25 fps source, ladder [60, 50]: rungs [60, 50, 25] (50 = 2 x 25 exactly).
    let rig = ladder_rig(851);
    assert_eq!(rig.program.rungs(), &[60.0, 50.0, 25.0]);
    // Hand trace of FISP 697-739 (window 0.5 s, settle 2 s):
    // - Ticks at outputs 0, 30, 60, 90 (0-1.5 s) settle after the start. Output 120 (2.0 s)
    //   sees 0 new drops. Output 150 (2.5 s) sees 3 >= max(2, 0.05 x 30): down. Shown
    //   60 - 3 x 2 = 54 fps; rungs[1] = 50 is not above it: rung 1, retarget(50, 150).
    // - At 50 fps ticks fall every 0.5 s exactly (25 outputs). Clean since 2.5 s, wait 10 s:
    //   up at 12.5 s, output 150 + (12.5e6 - 2.52e6) / 20000 = 649, retarget(60, 649).
    // - At 60 fps: tick at output 678 (13.003 s, last shown 12.987 s: no new drops), then
    //   output 708 (13.503 s) sees 10 drops; settling (until 14.5 s) after a step, but
    //   10 >= 0.25 x 30, so it steps: shown 60 - 20 = 40, rung 1 (50) is above it, which
    //   points at rung 2, the source rate. One window cannot reach it: rung 1.
    //   The up step was 1.003 s ago (< 10 s probation): wait doubles to 20 s.
    // - At 50 fps ticks every 0.5 s from 13.52 s; the first at least 20 s after 13.503 s is
    //   13.52 + 40 x 0.5 = 33.52 s, output 708 + 40 x 25 = 1708: retarget(60, 1708).
    assert_eq!(
        rig.host.retargets,
        vec![(50.0, 150), (60.0, 649), (50.0, 708), (60.0, 1708)]
    );
    let rates: Vec<f64> = rig
        .host
        .actions
        .iter()
        .filter_map(|a| {
            if let Action::OutputRate(f) = a {
                Some(*f)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(rates, vec![50.0, 60.0, 50.0, 60.0]);
    assert_eq!(rig.program.ladder_up_wait_us(), 20_000_000);
    assert_eq!(rig.program.rung(), 0);

    // Output PTS around each retarget (FISP 649 with the origin the engine returned, here
    // from the engine formula: the next source frame at or after the old position):
    // 150 x 25 / 60 = 62.5 -> frame 63 at 2.52 s.
    assert_eq!(pts_of_output(&rig, 149), cfr(149, 60, 1));
    assert_eq!(pts_of_output(&rig, 150), 2_520_000);
    assert_eq!(pts_of_output(&rig, 151), 2_540_000);
    // 63 + 499 x 25 / 50 = 312.5 -> frame 313 at 12.52 s.
    assert_eq!(pts_of_output(&rig, 648), 12_480_000);
    assert_eq!(pts_of_output(&rig, 649), 12_520_000);
    assert_eq!(pts_of_output(&rig, 650), 12_520_000 + cfr(1, 60, 1));
    // 313 + 59 x 25 / 60 = 337.58 -> frame 338 at 13.52 s.
    assert_eq!(pts_of_output(&rig, 707), 12_520_000 + cfr(58, 60, 1));
    assert_eq!(pts_of_output(&rig, 708), 13_520_000);
    assert_eq!(pts_of_output(&rig, 709), 13_540_000);
    // 338 + 1000 x 25 / 50 = 838, exact: 33.52 s.
    assert_eq!(pts_of_output(&rig, 1707), 33_500_000);
    assert_eq!(pts_of_output(&rig, 1708), 33_520_000);
    assert_eq!(pts_of_output(&rig, 1709), 33_520_000 + cfr(1, 60, 1));
    // Strictly increasing and never past the last input (34.0 s).
    let out = interpolated(&rig);
    assert!(out.windows(2).all(|w| w[0].0 < w[1].0));
    // 33.52 s + 28 / 60 s; the next output would pass 34.0 s.
    assert_eq!(out.last().unwrap().0, 33_520_000 + cfr(28, 60, 1));
}

#[test]
fn seek_keeps_rung_and_up_wait() {
    // 24 s in: rung 1 (50 fps) since output 708, wait 20 s (previous test).
    let mut rig = ladder_rig(600);
    assert_eq!(
        (rig.program.rung(), rig.program.ladder_up_wait_us()),
        (1, 20_000_000)
    );
    rig.clear();
    rig.send(Event::Flush);
    let mut expected = vec![
        Action::DestroyEngine,
        Action::SourceRate(f64::NAN),
        Action::Flushed,
    ];
    expected.extend(std::iter::repeat_n(Action::ReadyForInput, 6));
    assert_eq!(format!("{:?}", rig.host.actions), format!("{expected:?}"));
    // New segment: the kept rung is retargeted at output 0 before any frame is queued
    // (FISP 687, 974 before 981); a fresh engine's origin for index 0 is 0.
    rig.feed(
        &(0..6)
            .map(|k| 100_000_000 + cfr(k, 25, 1))
            .collect::<Vec<_>>(),
    );
    assert_eq!(rig.host.retargets.last(), Some(&(50.0, 0)));
    let after_create: Vec<&Action> = rig
        .host
        .actions
        .iter()
        .skip_while(|a| !matches!(a, Action::SourceRate(f) if *f == 25.0))
        .collect();
    assert_eq!(after_create[1], &Action::OutputRate(50.0));
    assert_eq!(
        after_create[2],
        &Action::QueueToEngine {
            id: 600,
            pts_us: 100_000_000
        }
    );
    assert_eq!(
        (rig.program.rung(), rig.program.ladder_up_wait_us()),
        (1, 20_000_000)
    );
    let out = interpolated(&rig);
    assert_eq!(
        out[..3],
        [(100_000_000, 0), (100_020_000, 1), (100_040_000, 2)]
    );
}

/// Real sequence from a slow phone (steady playback): segment starts, the renderer's drop
/// total at each ladder window and the governor's pair cost EWMA. Frames between two segment
/// starts are fed at the constant source rate (the log has no per-frame input timestamps);
/// only the first 60 s (before the clip loops) are used.
fn s10e_steady() -> (Vec<i64>, Vec<(i64, i64)>, f64) {
    let (mut segs, mut wins, mut cost) = (Vec::new(), Vec::new(), None);
    for line in include_str!("data/steady-60hz.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "seg" => segs.push(f[1].parse::<i64>().unwrap()),
            "win" => wins.push((f[1].parse::<i64>().unwrap(), f[2].parse::<i64>().unwrap())),
            _ => cost = cost.or(Some(f[1].parse::<f64>().unwrap())),
        }
    }
    let end = segs
        .windows(2)
        .position(|w| w[1] <= w[0])
        .map_or(segs.len(), |i| i + 1);
    segs.truncate(end);
    (segs, wins, cost.unwrap())
}

static S10E_WINDOWS: std::sync::OnceLock<Vec<(i64, i64)>> = std::sync::OnceLock::new();

fn s10e_drops(last_output_pts: i64) -> i64 {
    S10E_WINDOWS
        .get()
        .unwrap()
        .iter()
        .filter(|w| w.0 <= last_output_pts)
        .map(|w| w.1)
        .max()
        .unwrap_or(0)
}

fn s10e_frames(segs: &[i64]) -> Vec<i64> {
    let mut frames = Vec::new();
    for (i, &start) in segs.iter().enumerate() {
        let stop = segs.get(i + 1).map_or(start + 3_000_000, |&n| n - 500_000);
        let mut k = 0;
        while start + k * 1_001_000 / 24 < stop {
            frames.push(start + k * 1_001_000 / 24);
            k += 1;
        }
    }
    frames
}

#[test]
fn real_s10e_drops_reach_the_source_rate_across_segment_restarts() {
    let (segs, wins, _) = s10e_steady();
    assert!(segs.len() > 10, "segments {segs:?}");
    S10E_WINDOWS.get_or_init(|| wins);
    let mut host = TestHost::default();
    host.drop_fn = s10e_drops;
    let config = Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0],
        drops_counted: true,
        generated_level: 2,
        reduced_search: false,
    };
    let mut rig = Rig::with_host(config, host);
    rig.feed(&s10e_frames(&segs));
    let source = rig.host.retargets.iter().find(|r| r.0 < 24.0);
    assert!(
        source.is_some(),
        "never reached the source rate: {:?}",
        rig.host.retargets
    );
}

#[test]
fn real_s10e_pair_cost_plays_plain_from_the_first_segment() {
    let (segs, wins, cost_ms) = s10e_steady();
    S10E_WINDOWS.get_or_init(|| wins);
    static COST_US: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    COST_US.get_or_init(|| cost_ms * 1000.0);
    let mut host = TestHost::default();
    host.drop_fn = s10e_drops;
    host.pair_cost_fn = |_| COST_US.get().copied();
    let config = Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0, 30.0, 20.0],
        drops_counted: true,
        generated_level: 2,
        reduced_search: false,
    };
    let mut rig = Rig::with_host(config, host);
    rig.feed(&s10e_frames(&segs[..2]));
    assert_eq!(rig.program.rungs().len(), 3);
    assert_eq!(
        rig.host.retargets.first().map(|r| (r.0 < 24.0, r.1)),
        Some((true, 0)),
        "{:?}",
        rig.host.retargets
    );
    assert!(
        rig.host.retargets.iter().all(|r| r.0 < 24.0),
        "stepped up: {:?}",
        rig.host.retargets
    );
}

#[test]
fn heavy_windows_in_a_row_count_across_segment_restarts() {
    // An overloaded device: the stream restarts every ~2.5 s and each segment
    // has one window after its start settle. Ladder [60] at 25 fps: rungs [60, 25]; 20 drops
    // every 0.5 s (heavy: 25% of 30 is 7.5). One heavy window per segment must still add up.
    let mut host = TestHost::default();
    host.drop_fn = |pts| if pts < 0 { 0 } else { pts / 500_000 * 20 };
    let config = Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0],
        drops_counted: true,
        generated_level: 0,
        reduced_search: false,
    };
    let mut rig = Rig::with_host(config, host);
    let mut frames: Vec<i64> = (0..60).map(|k| cfr(k, 25, 1)).collect();
    frames.extend((0..60).map(|k| 3_000_000 + cfr(k, 25, 1)));
    rig.feed(&frames);
    assert_eq!(rig.program.rungs(), &[60.0, 25.0]);
    assert!(
        rig.host.retargets.iter().any(|r| r.0 == 25.0),
        "never reached the source rate: {:?}",
        rig.host.retargets
    );
}

#[test]
fn measured_cost_caps_the_rung_without_drops() {
    // 25 fps source (budget 0.85 x 40 ms = 34 ms), rungs [60, 50, 25]; 60 costs 50 ms, 50 costs 30 ms.
    let mut host = TestHost::default();
    host.pair_cost_fn = |fps| Some(if fps > 55.0 { 50_000.0 } else { 30_000.0 });
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..851).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    // Rung 1 from output 0 (the cap applies at the segment start), never up again, no drops.
    assert_eq!(rig.host.retargets, vec![(50.0, 0)]);
    assert_eq!(rig.program.rung(), 1);
    rig.send(Event::Flush);
    rig.feed(
        &(0..6)
            .map(|k| 100_000_000 + cfr(k, 25, 1))
            .collect::<Vec<_>>(),
    );
    assert_eq!(rig.host.retargets.last(), Some(&(50.0, 0)));
}

#[test]
fn measured_cost_over_every_rung_plays_the_source_rate_and_says_so() {
    let mut host = TestHost::default();
    host.pair_cost_fn = |_| Some(70_000.0);
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.retargets, vec![(25.0, 0)]);
    assert_eq!(rig.program.rung(), 2);
    let plain = rig.host.actions.iter().any(|a| matches!(a, Action::Status { text, bypassed: false } if text.starts_with("Plain playback: device too slow")));
    assert!(
        plain,
        "plain status missing: {:?}",
        rig.host
            .actions
            .iter()
            .filter(|a| matches!(a, Action::Status { .. }))
            .collect::<Vec<_>>()
    );
    // The last status is still the plain one (the segment start does not overwrite it).
    let last = rig.host.actions.iter().rev().find_map(|a| {
        if let Action::Status { text, .. } = a {
            Some(text.clone())
        } else {
            None
        }
    });
    assert!(
        last.as_deref()
            .is_some_and(|t| t.starts_with("Plain playback")),
        "last status {last:?}"
    );
}

fn low_statuses(rig: &Rig) -> Vec<String> {
    rig.statuses()
        .into_iter()
        .map(|s| s.0)
        .filter(|t| t.starts_with("Reduced motion search"))
        .collect()
}

#[test]
fn no_rung_fits_the_full_search_but_the_reduced_one_fits_a_rung() {
    // 25 fps source, budget 34 ms, rungs [60, 50, 25]: the full search needs 70 ms everywhere,
    // the reduced one 40 ms at 60 and 30 ms at 50.
    let mut host = TestHost::default();
    host.pair_cost_fn = |_| Some(70_000.0);
    host.low_cost_fn = |fps| Some(if fps > 55.0 { 40_000.0 } else { 30_000.0 });
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.low_enables, 1);
    assert_eq!(rig.host.retargets, vec![(50.0, 0)]);
    assert_eq!(rig.program.rung(), 1);
    let plain = rig
        .statuses()
        .iter()
        .any(|s| s.0.starts_with("Plain playback"));
    assert!(!plain, "plain status: {:?}", rig.statuses());
    assert_eq!(low_statuses(&rig), vec!["Reduced motion search: interpolating 25.000 \u{2192} 60.000 fps, device too slow for the full search".to_string()]);
    // A seek (new engine, same size) starts it again without asking the cost first.
    rig.send(Event::Flush);
    rig.feed(
        &(0..6)
            .map(|k| 100_000_000 + cfr(k, 25, 1))
            .collect::<Vec<_>>(),
    );
    assert_eq!(rig.host.low_enables, 2);
    assert!(rig.host.low_search);
    assert_eq!(rig.host.retargets.last(), Some(&(50.0, 0)));
}

#[test]
fn reduced_search_too_slow_as_well_plays_plain() {
    let mut host = TestHost::default();
    host.pair_cost_fn = |_| Some(70_000.0);
    host.low_cost_fn = |_| Some(36_000.0);
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.low_enables, 0);
    assert_eq!(rig.host.retargets, vec![(25.0, 0)]);
    assert!(rig
        .statuses()
        .iter()
        .any(|s| s.0.starts_with("Plain playback")));
    assert!(low_statuses(&rig).is_empty());
}

#[test]
fn reduced_search_is_not_used_while_a_rung_fits_the_full_search() {
    let mut host = TestHost::default();
    host.pair_cost_fn = |fps| Some(if fps > 55.0 { 50_000.0 } else { 30_000.0 });
    host.low_cost_fn = |_| Some(10_000.0);
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..851).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.low_enables, 0);
    assert_eq!(rig.host.retargets, vec![(50.0, 0)]);
    assert!(low_statuses(&rig).is_empty());
}

#[test]
fn reduced_search_measured_too_slow_later_plays_plain_and_stays_reduced() {
    // The reduced search fits by its prediction, then its measurement fits no rung.
    static MEASURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let mut host = TestHost::default();
    host.pair_cost_fn = |_| Some(70_000.0);
    host.low_cost_fn = |_| {
        Some(if MEASURED.load(std::sync::atomic::Ordering::Relaxed) {
            45_000.0
        } else {
            30_000.0
        })
    };
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..30).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.low_enables, 1);
    MEASURED.store(true, std::sync::atomic::Ordering::Relaxed);
    rig.feed(&(30..200).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.retargets.last().map(|r| r.0), Some(25.0));
    assert_eq!(rig.host.low_enables, 1);
    assert!(rig.host.low_search);
    let last = rig.statuses().last().map(|s| s.0.clone());
    assert!(
        last.as_deref()
            .is_some_and(|t| t.starts_with("Plain playback")),
        "last status {last:?}"
    );
}

#[test]
fn saver_starts_every_engine_in_the_reduced_search_without_the_fallback_status() {
    // Saver: chosen, not a fallback. Each engine starts reduced from its creation,
    // a rung that fits the reduced cost is used, and the status is the normal one.
    let mut host = TestHost::default();
    host.pair_cost_fn = |_| Some(70_000.0);
    host.low_cost_fn = |fps| Some(if fps > 55.0 { 40_000.0 } else { 30_000.0 });
    let config = Config {
        reduced_search: true,
        ..ladder_config()
    };
    let mut rig = Rig::with_host(config, host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.low_enables, 1);
    assert!(rig.host.low_search);
    assert_eq!(rig.host.retargets, vec![(50.0, 0)]);
    assert!(low_statuses(&rig).is_empty(), "{:?}", rig.statuses());
    rig.send(Event::Flush);
    rig.feed(
        &(0..6)
            .map(|k| 100_000_000 + cfr(k, 25, 1))
            .collect::<Vec<_>>(),
    );
    assert_eq!(rig.host.low_enables, 2);
    // Low (the same config without the flag) starts with the normal search: the way back.
    let mut host = TestHost::default();
    host.pair_cost_fn = |fps| Some(if fps > 55.0 { 50_000.0 } else { 30_000.0 });
    host.low_cost_fn = |_| Some(10_000.0);
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.low_enables, 0);
    assert!(!rig.host.low_search);
}

#[test]
fn nan_retarget_turns_the_ladder_off_for_the_segment() {
    let mut host = TestHost::default();
    host.drop_fn = ladder_drops;
    host.governor_fn = governor_over;
    host.retarget_nan = |_| true;
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..300).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    // Same step as above at output 150; NaN: rungs [60], rung stays 0, no rate change, and
    // later ticks stop (fewer than 2 rungs, FISP 698).
    assert_eq!(rig.host.retargets, vec![(50.0, 150)]);
    assert_eq!(rig.program.rungs(), &[60.0]);
    assert_eq!(rig.program.rung(), 0);
    assert_eq!(rig.count(|a| matches!(a, Action::OutputRate(_))), 0);
    assert_eq!(pts_of_output(&rig, 150), cfr(150, 60, 1));
    // The next segment rebuilds the rungs (FISP 675).
    rig.send(Event::Flush);
    rig.feed(
        &(0..6)
            .map(|k| 100_000_000 + cfr(k, 25, 1))
            .collect::<Vec<_>>(),
    );
    assert_eq!(rig.program.rungs(), &[60.0, 50.0, 25.0]);
}

#[test]
fn hdr_bypasses_with_two_forwarded_inputs() {
    let mut cfg = config(60.0);
    cfg.hdr = true;
    let mut rig = Rig::new(cfg);
    rig.auto_release = false;
    assert_eq!(rig.program.mode(), Mode::Bypass);
    assert_eq!(
        rig.statuses(),
        vec![(
            "HDR video: interpolation bypassed, playing unchanged".to_string(),
            true
        )]
    );
    // FISP 776: 2 - passthrough - forwarded.
    assert_eq!(rig.count(|a| *a == Action::ReadyForInput), 2);
    rig.clear();
    rig.feed(&[1000, 2000]);
    assert_eq!(
        rig.outputs(),
        vec![(1000, Content::Source(0)), (2000, Content::Source(1))]
    );
    assert_eq!(rig.count(|a| *a == Action::ReadyForInput), 0);
    rig.clear();
    rig.send(Event::ReleaseOutput(Texture::Input(0)));
    assert_eq!(
        rig.host.actions,
        vec![Action::InputProcessed(0), Action::ReadyForInput]
    );
}

#[test]
fn engine_creation_failure_bypasses() {
    for (result, text) in [
        (
            CreateError::NoGraph,
            "Interpolation unavailable: native graph could not be created",
        ),
        (
            CreateError::Threw("boom".into()),
            "Interpolation unavailable: boom",
        ),
    ] {
        let mut host = TestHost::default();
        host.create_result = Err(result);
        let mut rig = Rig::with_host(config(60.0), host);
        let pts: Vec<i64> = (0..7).map(|k| cfr(k, 25, 1)).collect();
        rig.feed(&pts);
        assert_eq!(rig.program.mode(), Mode::Bypass);
        assert_eq!(rig.statuses().last().unwrap(), &(text.to_string(), true));
        let expected: Vec<(i64, Content)> = (0..7)
            .map(|k| (pts[k], Content::Source(k as u64)))
            .collect();
        assert_eq!(rig.outputs(), expected);
        assert!(!rig.host.actions.contains(&Action::DestroyEngine));
    }
}

#[test]
fn credits_and_non_increasing_input() {
    let mut rig = Rig::new(config(60.0));
    // FISP 782: 6 - pending - passthrough.
    assert_eq!(rig.count(|a| *a == Action::ReadyForInput), 6);
    rig.feed(&[0, 40000]);
    assert_eq!(rig.program.input_credits(), 4);
    rig.clear();
    // Duplicate and backward PTS: returned unused, then one credit back (FISP 344-350).
    rig.input(40000, W, H);
    assert_eq!(
        rig.host.actions,
        vec![Action::InputProcessed(2), Action::ReadyForInput]
    );
    rig.clear();
    rig.input(30000, W, H);
    assert_eq!(
        rig.host.actions,
        vec![Action::InputProcessed(3), Action::ReadyForInput]
    );
    rig.feed(&[80000, 120000, 160000, 200000]);
    // Interpolating: outputs up to 200000 (k = 12), output 13 is at 216667, so every
    // queued frame is behind the clock: 8 - 0 credits (FISP 779).
    assert_eq!(rig.program.mode(), Mode::Interpolating);
    assert_eq!(rig.program.input_credits(), 8);
}

// Edge cases: capacity, action order, failures, clock rounding.

fn position(rig: &Rig, action: &Action) -> usize {
    rig.host
        .actions
        .iter()
        .position(|a| a == action)
        .unwrap_or_else(|| panic!("{action:?} missing"))
}

#[test]
fn seventh_frame_order_follows_the_engine_input_path() {
    for texture_path in [true, false] {
        let mut host = TestHost::default();
        host.texture_path = texture_path;
        host.check_queue = true;
        let mut rig = Rig::with_host(config(60.0), host);
        let pts: Vec<i64> = (0..7).map(|k| cfr(k, 25, 1)).collect();
        rig.feed(&pts);
        // Every accepted frame reached the engine (FISP 981-988, 814).
        assert_eq!(rig.host.queued, pts);
        // FISP 803-812: texture path queues then returns; buffer path returns then queues.
        let processed = position(&rig, &Action::InputProcessed(6));
        let queued = position(
            &rig,
            &Action::QueueToEngine {
                id: 6,
                pts_us: 240000,
            },
        );
        assert_eq!(
            processed < queued,
            !texture_path,
            "texture_path={texture_path}"
        );
        // Outputs 13 and 14 (216667, 233333 us, engine positions 5.42 and 5.83) need source 6;
        // the host renders them only because it was queued. Output 15 (250000) is past 240000.
        let expected: Vec<(i64, i32)> = (0..15).map(|k| (cfr(k, 60, 1), k as i32)).collect();
        assert_eq!(interpolated(&rig), expected);
        let first_output_13 = rig.host.actions.iter().position(|a| {
            matches!(
                a,
                Action::Output {
                    content: Content::Interpolated(13),
                    ..
                }
            )
        });
        assert!(first_output_13.unwrap() > queued);
    }
}

#[test]
fn throwing_render_fails_the_program() {
    let mut host = TestHost::default();
    host.render_err = Some("boom".into());
    let mut rig = Rig::with_host(config(60.0), host);
    rig.feed(&(0..6).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    // FISP 529-530 then 1047-1062: destroyed, error status, error with C.TIME_UNSET.
    assert!(rig.host.actions.ends_with(&[
        Action::DestroyEngine,
        Action::Status {
            text: "Interpolation error: boom".into(),
            bypassed: true
        },
        Action::Error {
            message: "boom".into(),
            pts_us: None
        },
    ]));
    assert!(rig.program.is_failed());
    rig.clear();
    rig.feed(&[cfr(6, 25, 1)]);
    assert_eq!(rig.host.actions, vec![Action::InputProcessed(6)]);
}

#[test]
fn throwing_retarget_in_a_ladder_step_fails_the_program() {
    let mut host = TestHost::default();
    host.drop_fn = ladder_drops;
    host.governor_fn = governor_over;
    host.retarget_err = |call| call == 0;
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    // The step at output 150 (queued with frame 63) throws inside the pump: TIME_UNSET.
    assert_eq!(rig.host.retargets, vec![(50.0, 150)]);
    let error = position(
        &rig,
        &Action::Error {
            message: "boom".into(),
            pts_us: None,
        },
    );
    assert_eq!(rig.host.actions[error - 2], Action::DestroyEngine);
    assert_eq!(
        rig.host.actions[error - 1],
        Action::Status {
            text: "Interpolation error: boom".into(),
            bypassed: true
        }
    );
    assert!(rig.host.actions[error + 1..]
        .iter()
        .all(|a| matches!(a, Action::InputProcessed(_))));
    assert_eq!(interpolated(&rig).last().unwrap().1, 149);
    assert!(rig.program.is_failed());
}

#[test]
fn throwing_retarget_of_a_kept_rung_fails_with_the_input_pts() {
    let mut host = TestHost::default();
    host.drop_fn = ladder_drops;
    host.governor_fn = governor_over;
    host.retarget_err = |call| call == 1;
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.program.rung(), 1);
    rig.send(Event::Flush);
    rig.clear();
    rig.feed(
        &(0..6)
            .map(|k| 100_000_000 + cfr(k, 25, 1))
            .collect::<Vec<_>>(),
    );
    // FISP 687 inside startSegment, called from queueInputFrame: fail(e, presentationTimeUs)
    // (FISP 379-381); nothing was queued yet (FISP 981 comes after 974).
    let n = rig.host.actions.len();
    assert_eq!(
        rig.host.actions[n - 5..],
        [
            Action::InputProcessed(105),
            Action::SourceRate(25.0),
            Action::DestroyEngine,
            Action::Status {
                text: "Interpolation error: boom".into(),
                bypassed: true
            },
            Action::Error {
                message: "boom".into(),
                pts_us: Some(100_200_000)
            },
        ]
    );
    assert!(!rig
        .host
        .actions
        .iter()
        .any(|a| matches!(a, Action::QueueToEngine { .. })));
}

#[test]
fn pts_near_i64_max_wrap_like_java() {
    // first + 2 s wraps to i64::MIN + 999999 (FISP 680), so the startup settle never holds:
    // the tick at output 30 (first + 0.5 s, last shown first + 483333: 3 drops) steps down at
    // once, where an unwrapped clock would still settle. 30 x 25 / 60 = 12.5 -> source 13,
    // origin 520000.
    let first = i64::MAX - 1_000_000;
    let mut host = TestHost::default();
    host.drop_fn = |p| if p >= i64::MAX - 900_000 { 3 } else { 0 };
    host.governor_fn = governor_over;
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..14).map(|k| first + 40_000 * k).collect::<Vec<_>>());
    assert_eq!(rig.host.retargets, vec![(50.0, 30)]);
    let mut expected: Vec<(i64, i32)> =
        (0..30).map(|k| (first + cfr(k, 60, 1), k as i32)).collect();
    expected.push((first + 520_000, 30));
    assert_eq!(interpolated(&rig), expected);
}

#[test]
fn fractional_retarget_origin_rounds_with_the_frame_offset() {
    // Engine answers 12520000.5 for the up step at output 649 (same ladder as above).
    // FISP 649 rounds origin + offset together: 649 -> round(12520000.5) = 12520001,
    // 650 -> round(12536667.17) = 12536667 (rounding apart would give 12536668),
    // 651 -> round(12553333.83) = 12553334.
    let mut host = TestHost::default();
    host.drop_fn = ladder_drops;
    host.governor_fn = governor_over;
    host.origin_override = Some((649, 12_520_000.5));
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..=330).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.retargets, vec![(50.0, 150), (60.0, 649)]);
    assert_eq!(pts_of_output(&rig, 649), 12_520_001);
    assert_eq!(pts_of_output(&rig, 650), 12_536_667);
    assert_eq!(pts_of_output(&rig, 651), 12_553_334);
}

#[test]
fn live_input_waits_behind_a_blocked_copy() {
    // 60 fps source: bypass at frame 5 with six copies; four slots, none released.
    let mut rig = Rig::new(config(60.0));
    rig.auto_release = false;
    let pts: Vec<i64> = (0..7).map(|k| cfr(k, 60, 1)).collect();
    rig.feed(&pts[..6]);
    assert_eq!(rig.outputs().len(), 4);
    rig.clear();
    // One slot back: copy 4 goes out, capacity 2 - 1 - 0 = 1 credit (FISP 776).
    rig.send(Event::ReleaseOutput(Texture::Slot(0)));
    let copy4 = Action::Output {
        pts_us: pts[4],
        texture: Texture::Slot(0),
        content: Content::Source(4),
    };
    assert_eq!(rig.host.actions, vec![copy4, Action::ReadyForInput]);
    rig.clear();
    // The live input queues behind copy 5, which has no slot (FISP 515-517, 559-564).
    rig.input(pts[6], W, H);
    assert!(rig.host.actions.is_empty());
    rig.send(Event::ReleaseOutput(Texture::Slot(1)));
    assert_eq!(
        rig.host.actions,
        vec![
            Action::Output {
                pts_us: pts[5],
                texture: Texture::Slot(1),
                content: Content::Source(5)
            },
            Action::Output {
                pts_us: pts[6],
                texture: Texture::Input(6),
                content: Content::Source(6)
            },
            Action::ReadyForInput,
        ]
    );
}

#[test]
fn interval_break_without_drift_break() {
    // 25 fps through 200000, then 247000: 47000 - 40000 = 7000 > 0.15 x 40000 = 6000
    // (FISP 830), while the drift 247000 - 6 x 40000 = 7000 is below 20000.
    let mut rig = Rig::new(config(60.0));
    rig.feed(&[0, 40000, 80000, 120000, 160000, 200000, 247000]);
    assert!(rig
        .host
        .actions
        .contains(&Action::EndEngine(Some(BreakReason::Interval {
            delta_us: 47000
        }))));
    assert_eq!(rig.program.irregularities(), 1);
    assert_eq!(rig.program.mode(), Mode::Detecting);
}

#[test]
fn second_refinement_needs_twice_the_frames() {
    // As in the drift test: refinement over 501 frames, next segment from frame 501 at
    // R = 20833333 / 500 us. Then intervals of 42100 us (433.3 us over R, within 15%).
    // Drift at segment frame j >= 6: (208333 - 5R) + (j - 5)(42100 - R) = -0.33 + (j - 5) x
    // 433.33; first above R / 2 = 20833.33 at j = 54 (21233.04). 54 frames < max(48, 2 x 501):
    // an irregularity, not a refinement (FISP 838-843).
    let mut pts = ambiguous_start_then_exact_24();
    let p506 = pts[506];
    pts.extend((6..=54).map(|j| p506 + (j - 5) * 42100));
    let mut rig = Rig::new(config(60.0));
    rig.feed(&pts);
    let breaks: Vec<BreakReason> = rig
        .host
        .actions
        .iter()
        .filter_map(|a| {
            if let Action::EndEngine(Some(r)) = a {
                Some(*r)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(breaks.len(), 2, "{breaks:?}");
    let BreakReason::Drift { drift_us, refined } = breaks[1] else {
        panic!("{breaks:?}")
    };
    assert!(
        !refined && (drift_us - 21233.036).abs() < 0.01,
        "{drift_us}"
    );
    assert_eq!(rig.program.irregularities(), 1);
    assert_eq!(rig.program.refinement_frames(), 501);
    assert_eq!(rig.program.refined_interval_us(), 20833333.0 / 500.0);
}

#[test]
fn ladder_ignores_startup_and_small_settling_bursts() {
    // Drops: 10 from 0.1 s (seen at the 0.5 s tick: 10 >= 0.25 x 30, so only the start
    // settle hides it), 3 more from 2.0 s (the step at 2.5 s, as above), 3 more from 13.0 s
    // (seen at 13.503 s, 1 s after the up step to 60: 3 < 7.5 while settling, FISP 708-711).
    let mut host = TestHost::default();
    host.governor_fn = governor_over;
    host.drop_fn = |p| match p {
        p if p >= 13_000_000 => 16,
        p if p >= 2_000_000 => 13,
        p if p >= 100_000 => 10,
        _ => 0,
    };
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..=500).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.retargets, vec![(50.0, 150), (60.0, 649)]);
    assert_eq!(
        (rig.program.rung(), rig.program.ladder_up_wait_us()),
        (0, 10_000_000)
    );
}

#[test]
fn up_wait_doubles_to_the_160_s_cap() {
    // One drop per 10 outputs at 60 fps (3 per window: shown 54 -> rung 1), none at 50.
    // Down at 2.0 s (first tick after the start settle); up after the wait W at 2 + W s; at
    // 60 fps the windows during the 2 s settle are ignored (3 < 7.5), then the tick at the
    // settle end steps down 2 s after the up, inside probation: W doubles (FISP 713-715).
    // All steps land on whole source frames, so the 50/60 fps grids stay on 0.5 s marks.
    // Downs at 2, 14, 36, 78, 160, 322 s; ups at 12, 34, 76, 158, 320 s. Indices: +50 W per
    // wait at 50 fps, +120 per 2 s at 60 fps.
    let mut host = TestHost::default();
    host.drop_every_at_60 = Some(10);
    host.governor_fn = governor_over;
    let mut rig = Rig::with_host(ladder_config(), host);
    let mut waits = Vec::new();
    for k in 0..=8055 {
        let before = rig.host.retargets.len();
        rig.feed(&[cfr(k, 25, 1)]);
        if rig.host.retargets.len() > before && rig.host.retargets.last().unwrap().0 == 50.0 {
            waits.push(rig.program.ladder_up_wait_us() / 1_000_000);
        }
    }
    let downs = [120, 740, 1860, 3980, 8100, 16220];
    let ups = [620, 1740, 3860, 7980, 16100];
    let mut expected = Vec::new();
    for i in 0..6 {
        expected.push((50.0, downs[i]));
        if i < 5 {
            expected.push((60.0, ups[i]));
        }
    }
    assert_eq!(rig.host.retargets, expected);
    assert_eq!(waits, vec![10, 20, 40, 80, 160, 160]);
}

#[test]
fn nan_after_a_successful_step_keeps_the_rung() {
    // Step down to rung 1 at output 150 succeeds; the up step at 649 gets NaN: rungs become
    // [50], rung stays 1, output stays at 50 fps (FISP 748-751). The next segment retries
    // rung 1 at output 0 (FISP 684-687).
    let mut host = TestHost::default();
    host.drop_fn = ladder_drops;
    host.governor_fn = governor_over;
    host.retarget_nan = |call| call == 1;
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..=400).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.retargets, vec![(50.0, 150), (60.0, 649)]);
    assert_eq!((rig.program.rung(), rig.program.rungs()), (1, &[50.0][..]));
    assert_eq!(pts_of_output(&rig, 649), 12_500_000);
    assert_eq!(pts_of_output(&rig, 650), 12_520_000);
    rig.send(Event::Flush);
    rig.feed(
        &(0..6)
            .map(|k| 100_000_000 + cfr(k, 25, 1))
            .collect::<Vec<_>>(),
    );
    assert_eq!(rig.host.retargets.last(), Some(&(50.0, 0)));
    assert_eq!(
        (rig.program.rung(), rig.program.rungs()),
        (1, &[60.0, 50.0, 25.0][..])
    );
    assert_eq!(interpolated(&rig).last().map(|o| o.0), Some(100_200_000));
}

#[test]
fn release_then_input() {
    let mut rig = Rig::new(config(60.0));
    rig.feed(&(0..6).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    rig.clear();
    rig.send(Event::Release);
    assert_eq!(rig.host.actions, vec![Action::DestroyEngine]);
    rig.clear();
    // FISP 335-341: returned unused; release, flush and end of input do nothing more.
    rig.input(240000, W, H);
    rig.send(Event::ReleaseOutput(Texture::Slot(0)));
    rig.send(Event::Flush);
    rig.send(Event::EndOfInput);
    assert_eq!(rig.host.actions, vec![Action::InputProcessed(6)]);
}

// Output rate stability: one output stall is not overload. A stall of under 0.25 s touches
// at most two windows, so reaching the source rate takes more than it can produce.

/// Rig at `fps` source with display rates `rates` and cumulative drops from `drops`.
fn stall_rig(rates: &[f64], num: i64, den: i64, seconds: i64, drops: fn(i64) -> i64) -> Rig {
    stall_rig_with(rates, num, den, seconds, drops, |_| None)
}

/// [`stall_rig`] with the governor's average pair cost from `governor`.
fn stall_rig_with(
    rates: &[f64],
    num: i64,
    den: i64,
    seconds: i64,
    drops: fn(i64) -> i64,
    governor: fn(f64) -> Option<f64>,
) -> Rig {
    let mut host = TestHost::default();
    host.drop_fn = drops;
    host.governor_fn = governor;
    let cfg = Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: rates.to_vec(),
        drops_counted: true,
        generated_level: 0,
        reduced_search: false,
    };
    let mut rig = Rig::with_host(cfg, host);
    let frames = seconds * num / den;
    rig.feed(&(0..frames).map(|k| cfr(k, num, den)).collect::<Vec<_>>());
    rig
}

#[test]
fn two_rung_ladder_survives_one_bad_window() {
    // [60, 23.976], as on an external display. Ticks every 30 outputs (0.5 s). 10 drops read at 5.5 s, then none.
    let rig = stall_rig(&[60.0], 24000, 1001, 20, |pts| {
        if pts >= 5_200_000 {
            10
        } else {
            0
        }
    });
    assert_eq!(rig.program.rungs(), &[60.0, NTSC_FILM]);
    assert_eq!(rig.host.retargets, vec![]);
    assert_eq!(rig.program.rung(), 0);
    assert_eq!(rig.program.ladder_up_wait_us(), 10_000_000);
}

#[test]
fn two_rung_ladder_survives_one_stall_split_over_two_windows() {
    // The tick falls inside the catch-up: 8 drops (27%) before it, 5 (17%) after it.
    let rig = stall_rig(&[60.0], 24000, 1001, 20, |pts| match pts {
        p if p >= 5_600_000 => 13,
        p if p >= 5_200_000 => 8,
        _ => 0,
    });
    assert_eq!(rig.host.retargets, vec![]);
    assert_eq!(rig.program.rung(), 0);
}

#[test]
fn two_rung_ladder_steps_on_two_heavy_windows() {
    // Windows read at 5.5 s and 6.0 s both drop 10 of 30: output 360 (6.0 s) steps.
    let rig = stall_rig(&[60.0], 24000, 1001, 8, |pts| match pts {
        p if p >= 5_700_000 => 20,
        p if p >= 5_200_000 => 10,
        _ => 0,
    });
    assert_eq!(rig.host.retargets, vec![(NTSC_FILM, 360)]);
    assert_eq!(rig.program.rung(), 1);
}

#[test]
fn two_rung_ladder_steps_on_three_mild_windows() {
    // 3 of 30 per window (10%) from 5.2 s on: bad, but never heavy. Reads at 5.5, 6.0, 6.5 s.
    let rig = stall_rig(&[60.0], 24000, 1001, 8, |pts| {
        if pts < 5_200_000 {
            0
        } else {
            3 * ((pts - 5_200_000) / 500_000 + 1)
        }
    });
    assert_eq!(rig.host.retargets, vec![(NTSC_FILM, 390)]);
}

#[test]
fn two_mild_windows_then_a_clean_one_restart_the_count() {
    // Bad at 5.5 and 6.0 s, clean at 6.5 s, bad at 7.0 and 7.5 s, clean after.
    let rig = stall_rig(&[60.0], 24000, 1001, 12, |pts| match pts {
        p if p >= 7_200_000 => 12,
        p if p >= 6_700_000 => 9,
        p if p >= 5_700_000 => 6,
        p if p >= 5_200_000 => 3,
        _ => 0,
    });
    assert_eq!(rig.host.retargets, vec![]);
}

#[test]
fn multi_rung_ladder_steps_on_one_window_but_not_to_the_source() {
    // [60, 50, 25]. 10 drops read at 5.5 s: 40 fps shown, below rung 1. One window stops one rung
    // above the source rate instead of going straight to it, and it steps only with a cost over
    // the budget, here the governor's average (40 ms, budget 34 ms).
    let rig = stall_rig_with(
        &[60.0, 50.0],
        25,
        1,
        8,
        |pts| if pts >= 5_200_000 { 10 } else { 0 },
        governor_over,
    );
    assert_eq!(rig.program.rungs(), &[60.0, 50.0, 25.0]);
    assert_eq!(rig.host.retargets, vec![(50.0, 330)]);
    assert_eq!(rig.program.rung(), 1);
    let logs = rig.host.logs.join("\n");
    assert!(
        logs.contains("10 frames dropped in the last window, 40.0 fps shown, up wait 10000 ms, one stall but the cost is over the budget (governor average 40.0 ms per source pair at 60.000 fps, budget 34.0 ms)"),
        "{logs}"
    );
}

// One output stall must not take any step down, not only the one to the source rate.
// A single window of 6-7 drops at 60 fps (one long output interval) with clean windows around
// it and a governor average far below the source interval must not halve the rate.

fn dex_drops(pts: i64) -> i64 {
    match pts {
        p if p >= 27_700_000 => 13,
        p if p >= 10_200_000 => 7,
        _ => 0,
    }
}

#[test]
fn fix299_main_phone_dex_one_stall_stays_at_60() {
    let rig = stall_rig_with(&[60.0, 30.0], 24000, 1001, 40, dex_drops, |_| {
        Some(13_000.0)
    });
    assert_eq!(rig.program.rungs(), &[60.0, 30.0, NTSC_FILM]);
    assert_eq!(rig.host.retargets, vec![]);
    assert_eq!(rig.program.rung(), 0);
    assert_eq!(rig.program.ladder_up_wait_us(), 10_000_000);
    let held: Vec<&String> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.contains(" held: one stall"))
        .collect();
    assert_eq!(held.len(), 2, "{held:?}");
    assert!(
        held[0].contains("held: one stall, cost fits (governor average 13.0 ms per source pair at 60.000 fps, budget 35.5 ms): 7 drops, 46.0 fps shown at 60.000 fps, 1 bad and 0 heavy windows in a row, a step down needs 3 or 2"),
        "{}",
        held[0]
    );
    assert!(
        held[1].contains(
            ": 6 drops, 48.0 fps shown at 60.000 fps, 1 bad and 0 heavy windows in a row"
        ),
        "{}",
        held[1]
    );
}

#[test]
fn fix299_main_phone_dex_one_stall_without_any_cost_stays_at_60() {
    // The same stalls where no cost at all is known (no governor yet): held as well.
    let rig = stall_rig(&[60.0, 30.0], 24000, 1001, 40, dex_drops);
    assert_eq!(rig.host.retargets, vec![]);
    let logs = rig.host.logs.join("\n");
    assert!(logs.contains("held: one stall, cost unknown (no engine, memory, performance test or governor cost at 60.000 fps): 7 drops"), "{logs}");
}

#[test]
fn fix299_overload_with_unknown_cost_steps_down_on_the_second_heavy_window() {
    // Every window from 5.2 s drops 10 of 30 (heavy): held at 5.5 s, stepped at 6.0 s (output 360).
    let rig = stall_rig(&[60.0, 30.0], 24000, 1001, 8, |pts| match pts {
        p if p >= 5_700_000 => 20,
        p if p >= 5_200_000 => 10,
        _ => 0,
    });
    assert_eq!(rig.host.retargets, vec![(30.0, 360)]);
    let logs = rig.host.logs.join("\n");
    assert!(logs.contains("held: one stall, cost unknown"), "{logs}");
    assert!(logs.contains("(rung 1 of [60.0, 30.0, 23.976023976023978]): 10 frames dropped in the last window, 40.0 fps shown, up wait 10000 ms"), "{logs}");
    assert!(
        !logs.contains("one stall but the cost is over the budget"),
        "{logs}"
    );
}

#[test]
fn fix299_one_stall_in_the_probation_after_a_step_up_is_no_step_down() {
    // Two heavy windows step 60 -> 30 at 6.0 s; up after 10 s clean; one 7-drop stall 4 s later,
    // inside the probation: held, so the up wait stays 10 s and the rate stays 60.
    let rig = stall_rig_with(
        &[60.0, 30.0],
        24000,
        1001,
        30,
        |pts| match pts {
            p if p >= 20_200_000 => 27,
            p if p >= 5_700_000 => 20,
            p if p >= 5_200_000 => 10,
            _ => 0,
        },
        |_| Some(13_000.0),
    );
    assert_eq!(
        rig.host.retargets.iter().map(|r| r.0).collect::<Vec<_>>(),
        vec![30.0, 60.0],
        "{:?}",
        rig.host.retargets
    );
    assert_eq!(rig.program.rung(), 0);
    assert_eq!(rig.program.ladder_up_wait_us(), 10_000_000);
    assert_eq!(
        rig.host
            .logs
            .iter()
            .filter(|l| l.contains(" held: one stall, cost fits"))
            .count(),
        2
    );
}

#[test]
fn multi_rung_ladder_reaches_the_source_after_two_heavy_windows_at_the_rung_above_it() {
    // [60, 50, 25]. Heavy at 60 (5.5 s): rung 1. Settling, but heavy at 50 stays counted: 7 of 25
    // at 6.02 s holds, 7 more at 6.52 s reaches the source. The count restarted at the rate change.
    // The first step on one heavy window needs a cost over the budget: the governor's.
    let drops = |pts| match pts {
        p if p >= 6_200_000 => 24,
        p if p >= 5_700_000 => 17,
        p if p >= 5_200_000 => 10,
        _ => 0,
    };
    let rig = stall_rig_with(&[60.0, 50.0], 25, 1, 8, drops, governor_over);
    assert_eq!(
        rig.host.retargets.iter().map(|r| r.0).collect::<Vec<_>>(),
        vec![50.0, 25.0]
    );
    assert_eq!(rig.program.rung(), 2);
}

#[test]
fn stall_during_probation_does_not_double_the_wait() {
    // [60, 23.976]. Two heavy windows step at 6.0 s, up after 10 s clean, one stall 4 s after it.
    let rig = stall_rig(&[60.0], 24000, 1001, 30, |pts| match pts {
        p if p >= 20_200_000 => 30,
        p if p >= 5_700_000 => 20,
        p if p >= 5_200_000 => 10,
        _ => 0,
    });
    assert_eq!(rig.host.retargets.len(), 2, "{:?}", rig.host.retargets);
    assert_eq!(rig.program.rung(), 0);
    assert_eq!(rig.program.ladder_up_wait_us(), 10_000_000);
}

#[test]
fn up_wait_halves_per_clean_minute_and_never_goes_below_the_base() {
    // [60, 50, 25]: down at 2.5 s, up at 12.5 s, down again at 15.5 s inside the probation: wait
    // 20 s, up at 35.5 s. The wait does not decay while waiting below the rate that failed. The
    // rate then holds without drops: 60 s after the up step (95.5 s) the wait is 10 s again.
    fn drops(pts: i64) -> i64 {
        match pts {
            p if p >= 15_100_000 => 6,
            p if p >= 2_000_000 => 3,
            _ => 0,
        }
    }
    let rig = stall_rig_with(&[60.0, 50.0], 25, 1, 90, drops, governor_over);
    assert_eq!(rig.program.ladder_up_wait_us(), 20_000_000);
    let rig = stall_rig_with(&[60.0, 50.0], 25, 1, 100, drops, governor_over);
    assert_eq!(rig.program.ladder_up_wait_us(), 10_000_000);
    let rig = stall_rig_with(&[60.0, 50.0], 25, 1, 300, drops, governor_over);
    assert_eq!(rig.program.ladder_up_wait_us(), 10_000_000);
}

// Cost verdict, cost retry and plain status, modelled on slow-phone runs. Source 23.976 fps,
// ladder [60, 30, 20] -> rungs [60, 30, 23.976], Medium (level 2), budget 0.85 x 41.7 = 35.5 ms.
// The full search costs 73.1 ms; the reduced one 32.0 ms at 30 fps, unmeasured before the
// first window (the first cost step comes at 0.5 s). Drops: 14 in the window to 1.0 s, 12 in
// the window to 1.5 s, none after.

fn s10e_config() -> Config {
    Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0, 30.0, 20.0],
        drops_counted: true,
        generated_level: 2,
        reduced_search: false,
    }
}

fn s10e_0285_drops(pts: i64) -> i64 {
    if pts < 1_000_000 {
        0
    } else if pts < 1_500_000 {
        14
    } else {
        26
    }
}

/// The predicted pair cost at output PTS `pts`; `reduced_30_us` is the reduced search at 30 fps.
fn s10e_cost(pts: i64, fps: f64, low: bool, reduced_30_us: f64) -> Option<f64> {
    if pts < 400_000 {
        return None;
    }
    Some(if !low {
        73_100.0
    } else if fps > 31.0 {
        64_000.0
    } else {
        reduced_30_us
    })
}

fn s10e_0285_frames(seconds: i64) -> Vec<i64> {
    (0..seconds * 24).map(|k| cfr(k, 24000, 1001)).collect()
}

fn s10e_0285_rig(cost: fn(i64, f64, bool) -> Option<f64>) -> Rig {
    let mut host = TestHost::default();
    host.drop_fn = s10e_0285_drops;
    host.cost_at_fn = Some(cost);
    Rig::with_host(s10e_config(), host)
}

/// Retarget calls to the lowest interpolating rung (30 fps).
fn ups_to_30(rig: &Rig) -> Vec<i32> {
    rig.host
        .retargets
        .iter()
        .filter(|r| r.0 == 30.0)
        .map(|r| r.1)
        .collect()
}

fn pts_in(line: &str) -> Option<i64> {
    line.split(" at ").nth(1)?.split(' ').next()?.parse().ok()
}

#[test]
fn real_s10e_one_slow_window_after_the_step_up_does_not_end_interpolation() {
    // 30 -> 23.976 by drops at 1.5 s, up to 30 at 12.0 s after 10 s without drops, then the first
    // window measures 41.8 ms (a spike). After that window the cost is taken as it was at 30 fps
    // before (inferred from earlier readings): the EWMA decays from the spike, 36 ms, then
    // 32-30.5 ms.
    let mut rig = s10e_0285_rig(|pts, fps, low| {
        let reduced = if pts < 12_100_000 {
            32_000.0
        } else if pts < 12_600_000 {
            41_800.0
        } else if pts < 13_100_000 {
            36_000.0
        } else if pts < 13_600_000 {
            32_000.0
        } else {
            30_500.0
        };
        s10e_cost(pts, fps, low, reduced)
    });
    rig.feed(&s10e_0285_frames(30));
    let logs = rig.host.logs.join("\n");
    assert_eq!(
        ups_to_30(&rig).len(),
        2,
        "first by cost at 0.5 s, then up at 12 s: {:?}\n{logs}",
        rig.host.retargets
    );
    assert!(
        !rig.statuses()
            .iter()
            .any(|s| s.0.starts_with("Plain playback: device too slow")),
        "{:?}",
        rig.statuses()
    );
    assert_eq!(rig.program.rung(), 1, "{:?}\n{logs}", rig.host.retargets);
    assert!(logs.contains("ramp window 1 of 2 ignored"), "{logs}");
}

/// Reduced cost at 30 fps: 32.0 ms before the step up at 12.0 s, then over the budget (41-46 ms)
/// until `fits_from_us` (then 30.5 ms).
fn s10e_slow_30(pts: i64, fits_from_us: i64) -> f64 {
    const SLOW: [f64; 7] = [
        41_800.0, 44_600.0, 43_100.0, 43_000.0, 42_700.0, 41_000.0, 45_400.0,
    ];
    if pts < 12_100_000 {
        32_000.0
    } else if pts >= fits_from_us {
        30_500.0
    } else {
        SLOW[((pts / 500_000) % 7) as usize]
    }
}

#[test]
fn real_s10e_cost_over_budget_for_the_whole_window_still_plays_plain() {
    let mut rig =
        s10e_0285_rig(|pts, fps, low| s10e_cost(pts, fps, low, s10e_slow_30(pts, i64::MAX)));
    rig.feed(&s10e_0285_frames(20));
    let logs = rig.host.logs.join("\n");
    assert_eq!(ups_to_30(&rig).len(), 2, "{:?}\n{logs}", rig.host.retargets);
    assert_eq!(rig.program.rung(), 2, "{logs}");
    let plain = rig
        .statuses()
        .into_iter()
        .map(|s| s.0)
        .filter(|t| t.starts_with("Plain playback: device too slow"))
        .collect::<Vec<_>>();
    assert_eq!(plain.len(), 1, "{plain:?}");
    assert!(plain[0].contains("median of ["), "{plain:?}");
    // The verdict: 2 ramp windows and 4 measured ones after the step up at 12.0 s, so not before 15.0 s.
    let down = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Output rate 30.000 -> 23.976") && l.contains("median"))
        .expect("plain by cost");
    let at = pts_in(down).expect("pts");
    assert!((15_000_000..15_600_000).contains(&at), "{down}");
}

#[test]
fn real_s10e_plain_by_cost_retries_after_30_s_and_keeps_a_rung_that_fits() {
    // Over the budget until 47 s, then 30.5 ms: the first retry (30 s after plain at about
    // 15 s) holds.
    let mut rig =
        s10e_0285_rig(|pts, fps, low| s10e_cost(pts, fps, low, s10e_slow_30(pts, 47_000_000)));
    rig.feed(&s10e_0285_frames(70));
    let logs = rig.host.logs.join("\n");
    assert_eq!(ups_to_30(&rig).len(), 3, "{:?}\n{logs}", rig.host.retargets);
    assert!(
        logs.contains("cost retry 1 of 3 after 30 s at the source rate"),
        "{logs}"
    );
    assert!(logs.contains("Cost retry 1 held"), "{logs}");
    assert_eq!(rig.program.rung(), 1, "{logs}");
    let last = rig.statuses().last().map(|s| s.0.clone());
    assert!(
        last.as_deref()
            .is_some_and(|t| t.starts_with("Reduced motion search: interpolating")),
        "{last:?}"
    );
}

#[test]
fn real_s10e_cost_retries_back_off_and_stop_after_three_failures() {
    let mut rig =
        s10e_0285_rig(|pts, fps, low| s10e_cost(pts, fps, low, s10e_slow_30(pts, i64::MAX)));
    rig.feed(&s10e_0285_frames(400));
    let logs = rig.host.logs.join("\n");
    // 0.5 s by cost, 12 s by drops, then three retries only.
    assert_eq!(ups_to_30(&rig).len(), 5, "{:?}\n{logs}", rig.host.retargets);
    for (k, wait) in [(1, 30), (2, 60), (3, 120)] {
        assert!(
            logs.contains(&format!(
                "cost retry {k} of 3 after {wait} s at the source rate"
            )),
            "retry {k}: {logs}"
        );
    }
    assert!(
        logs.contains("Cost retry failed (3 of 3): no more retries in this session"),
        "{logs}"
    );
    assert_eq!(rig.program.rung(), 2);
    // Each retry is one stutter at most: it is judged within 2 ramp + 4 verdict windows (3 s).
    let retries: Vec<i64> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.contains("cost retry"))
        .filter_map(|l| pts_in(l))
        .collect();
    let fails: Vec<i64> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.starts_with("Output rate 30.000 -> 23.976") && l.contains("median"))
        .filter_map(|l| pts_in(l))
        .collect();
    assert_eq!(retries.len(), 3, "{logs}");
    for r in &retries {
        assert!(
            fails.iter().any(|f| f > r && f - r <= 3_100_000),
            "retry at {r}, verdicts {fails:?}"
        );
    }
}

#[test]
fn real_s10e_source_rate_by_drops_says_plain_not_interpolating() {
    // 60 -> 30 by cost at 0.5 s, 30 -> 23.976 by drops at 1.5 s; the popup at about 10 s shows
    // "Reduced motion search: interpolating 23.976 -> 60.000" with Now 23.976.
    let mut rig = s10e_0285_rig(|pts, fps, low| s10e_cost(pts, fps, low, 32_000.0));
    rig.feed(&s10e_0285_frames(10));
    assert_eq!(rig.program.rung(), 2, "{:?}", rig.host.retargets);
    let last = rig
        .statuses()
        .last()
        .map(|s| s.0.clone())
        .unwrap_or_default();
    assert!(
        last.starts_with(
            "Plain playback for now: frames dropped (12 frames dropped in the last window"
        ),
        "{last}"
    );
    rig.feed(
        &(240..14 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    assert_eq!(rig.program.rung(), 1);
    let last = rig
        .statuses()
        .last()
        .map(|s| s.0.clone())
        .unwrap_or_default();
    assert!(
        last.starts_with("Reduced motion search: interpolating 23.976 \u{2192} 60.000 fps"),
        "{last}"
    );
}

#[test]
fn real_s10e_seek_during_a_cost_retry_counts_it_as_failed() {
    // A segment start that restores the source rate from the cost memory during a retry must
    // count it, or seeks would allow unlimited retries at the first wait.
    let mut rig =
        s10e_0285_rig(|pts, fps, low| s10e_cost(pts, fps, low, s10e_slow_30(pts, i64::MAX)));
    rig.feed(&s10e_0285_frames(46));
    assert!(
        rig.host
            .logs
            .iter()
            .any(|l| l.contains("cost retry 1 of 3")),
        "{}",
        rig.host.logs.join("\n")
    );
    assert_eq!(rig.program.rung(), 1);
    rig.send(Event::Flush);
    rig.feed(
        &(0..120)
            .map(|k| 100_000_000 + cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = rig.host.logs.join("\n");
    assert!(
        logs.contains("Cost retry failed (1 of 3): next retry after 60 s at the source rate"),
        "{logs}"
    );
    assert_eq!(rig.program.rung(), 2);
}

#[test]
fn saver_on_the_s10e_reports_cost_limited_from_the_segment_start() {
    // 23.976 source, slow-phone ladder [60, 30], Saver (reduced search from the start).
    // Playback cost: 45 ms per pair at 30 fps, budget 35.4 ms.
    let config = Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0, 30.0],
        drops_counted: true,
        generated_level: 3,
        reduced_search: true,
    };
    let mut host = TestHost::default();
    host.pair_cost_fn = |_| Some(74_400.0);
    host.low_cost_fn = |fps| Some(if fps > 45.0 { 90_000.0 } else { 45_000.0 });
    let mut rig = Rig::with_host(config, host);
    rig.feed(&(0..240).map(|k| cfr(k, 24000, 1001)).collect::<Vec<_>>());
    let limits = &rig.host.cost_limits;
    assert!(!limits.is_empty());
    assert_eq!(
        limits[0],
        (true, "reduced motion search active".to_string())
    );
    assert!(limits.iter().all(|l| l.0), "{limits:?}");
}

#[test]
fn main_phone_costs_never_report_cost_limited() {
    // Fast phone 1080p model (tests/limit.rs): Max at 120 fps needs about 7.2 ms per pair. The top
    // rung is 119.880 (5 x the source rate, rungs_for snaps it).
    let config = Config {
        target_fps: 120.0,
        hdr: false,
        ladder_rates: vec![120.0, 60.0],
        drops_counted: true,
        generated_level: 0,
        reduced_search: false,
    };
    let mut host = TestHost::default();
    host.pair_cost_fn = |fps| Some(if fps > 90.0 { 7_200.0 } else { 3_700.0 });
    host.low_cost_fn = |_| Some(3_000.0);
    let mut rig = Rig::with_host(config, host);
    rig.feed(&(0..480).map(|k| cfr(k, 24000, 1001)).collect::<Vec<_>>());
    let limits = &rig.host.cost_limits;
    assert!(limits.len() > 10, "{limits:?}");
    assert!(limits.iter().all(|l| !l.0), "{limits:?}");
    assert!(
        limits[0].1 == "7.2 ms per source pair at 119.880 fps, budget 35.5 ms",
        "{limits:?}"
    );
    assert_eq!(rig.host.low_enables, 0);
}

#[test]
fn full_search_over_budget_at_the_top_rung_reports_cost_limited() {
    // 25 fps source, rungs [60, 50, 25]: 60 costs 50 ms, 50 costs 30 ms (budget 34 ms). The cap
    // steps to 50 fps, and the rule says limited: the top rung does not fit.
    let mut host = TestHost::default();
    host.pair_cost_fn = |fps| Some(if fps > 55.0 { 50_000.0 } else { 30_000.0 });
    let mut rig = Rig::with_host(ladder_config(), host);
    rig.feed(&(0..100).map(|k| cfr(k, 25, 1)).collect::<Vec<_>>());
    assert_eq!(rig.host.retargets, vec![(50.0, 0)]);
    let limits = &rig.host.cost_limits;
    assert_eq!(
        limits[0],
        (
            true,
            "50.0 ms per source pair at 60.000 fps, budget 34.0 ms".to_string()
        )
    );
    assert!(limits.iter().all(|l| l.0), "{limits:?}");
}

#[test]
fn hold_rung_property_values_parse() {
    assert_eq!(
        Hold::parse("30,20"),
        Some(Hold {
            fps: 30.0,
            duration_us: 20_000_000,
            from_start: false
        })
    );
    assert_eq!(
        Hold::parse(" 30 , 10.5 , start"),
        Some(Hold {
            fps: 30.0,
            duration_us: 10_500_000,
            from_start: true
        })
    );
    for bad in [
        "",
        "30",
        "30,",
        "0,20",
        "30,0",
        "30,-1",
        "x,20",
        "30,20,later",
        "30,20,start,1",
        "nan,20",
        "30,inf",
    ] {
        assert_eq!(Hold::parse(bad), None, "{bad:?}");
    }
}

/// Drops (14 by 1.5 s, 26 after) and a reduced-search cost of 42 ms at 30 fps, over the 35.5 ms
/// budget, so the reduced search stays off (full search 73.1 ms): without the hold the ladder
/// leaves 30 fps when the settle ends (2.0 s).
fn s10e_hold_rig(hold: Option<Hold>) -> Rig {
    let mut rig = s10e_0285_rig(|pts, fps, low| s10e_cost(pts, fps, low, 42_000.0));
    rig.program.set_hold(&mut rig.host, hold);
    rig.feed(&s10e_0285_frames(30));
    rig
}

fn rate_changes(rig: &Rig) -> Vec<(i64, String)> {
    rig.host
        .logs
        .iter()
        .filter(|l| l.starts_with("Output rate ") && l.contains(" -> "))
        .map(|l| {
            (
                pts_in(l).expect("pts"),
                l.split(" fps at ").next().unwrap_or("").to_string(),
            )
        })
        .collect()
}

#[test]
fn hold_rung_keeps_30_fps_for_its_duration_despite_drops_and_cost() {
    let plain = s10e_hold_rig(None);
    let first = rate_changes(&plain);
    assert!(
        first.len() >= 2 && first[1].1.ends_with("30.000 -> 23.976") && first[1].0 <= 2_500_000,
        "{first:?}"
    );

    let rig = s10e_hold_rig(Some(Hold {
        fps: 30.0,
        duration_us: 10_000_000,
        from_start: false,
    }));
    let logs = rig.host.logs.join("\n");
    let changes = rate_changes(&rig);
    assert!(changes[0].1.ends_with("60.000 -> 30.000"), "{changes:?}");
    let start = changes[0].0;
    assert!(
        logs.contains(&format!(
            "Rung hold start at {start} us: 30.000 fps until {} us",
            start + 10_000_000
        )),
        "{logs}"
    );
    // No step until the hold ends, then the ladder decides again (drops and cost: down).
    assert!(changes[1].0 >= start + 10_000_000, "{changes:?}\n{logs}");
    assert!(logs.contains("Rung hold end at "), "{logs}");
    let windows: Vec<&String> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.starts_with("Rung hold window at "))
        .collect();
    assert!(
        (19..=21).contains(&windows.len()),
        "one per 0.5 s window: {windows:?}"
    );
    assert!(
        windows.iter().any(|l| l.contains("renderer drops=12")),
        "{windows:?}"
    );
    assert!(
        windows
            .iter()
            .all(|l| l.contains("73.1 ms per source pair at 30.000 fps, budget 35.5 ms")),
        "{windows:?}"
    );
    let checks: Vec<i64> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.starts_with("Cost check at "))
        .filter_map(|l| pts_in(l))
        .collect();
    assert!(
        checks.iter().all(|&p| p >= start + 10_000_000),
        "no cost verdict during the hold: {checks:?}"
    );
}

#[test]
fn hold_rung_from_start_starts_the_segment_at_the_held_rung() {
    let rig = s10e_hold_rig(Some(Hold {
        fps: 30.0,
        duration_us: 5_000_000,
        from_start: true,
    }));
    let logs = rig.host.logs.join("\n");
    let changes = rate_changes(&rig);
    assert_eq!(changes[0].0, 0, "{changes:?}");
    assert!(changes[0].1.ends_with("60.000 -> 30.000"), "{changes:?}");
    assert!(
        logs.contains(
            "(rung 1 of [60.0, 30.0, 23.976023976023978]): rung hold (debug.smooth.hold_rung)"
        ),
        "{logs}"
    );
    assert!(
        logs.contains("Rung hold start at 0 us: 30.000 fps until 5000000 us"),
        "{logs}"
    );
    assert!(changes[1].0 >= 5_000_000, "{changes:?}");
}

#[test]
fn hold_rung_for_a_rate_the_ladder_never_reaches_changes_nothing() {
    let plain = s10e_hold_rig(None);
    let rig = s10e_hold_rig(Some(Hold {
        fps: 50.0,
        duration_us: 20_000_000,
        from_start: true,
    }));
    assert_eq!(rig.host.retargets, plain.host.retargets);
    assert!(!rig
        .host
        .logs
        .iter()
        .any(|l| l.starts_with("Rung hold start")));
}

#[test]
fn hold_rung_keeps_its_remaining_time_across_a_seek() {
    // Hold from the start for 5 s; a seek at about 3 s to 100 s leaves about 2 s, counted from the
    // new segment's first output, not the old absolute end (5 s, already passed at 100 s).
    let mut rig = s10e_0285_rig(|pts, fps, low| s10e_cost(pts, fps, low, 42_000.0));
    rig.program.set_hold(
        &mut rig.host,
        Some(Hold {
            fps: 30.0,
            duration_us: 5_000_000,
            from_start: true,
        }),
    );
    rig.feed(&s10e_0285_frames(3));
    rig.send(Event::Flush);
    rig.feed(
        &(0..24 * 6)
            .map(|k| 100_000_000 + cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = rig.host.logs.join("\n");
    let cont = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Rung hold continues from 100000000 us: "))
        .expect(&logs);
    let left_ms: i64 = cont
        .rsplit(": ")
        .next()
        .unwrap()
        .trim_end_matches(" ms left")
        .parse()
        .unwrap();
    assert!((2_000..=2_600).contains(&left_ms), "{cont}");
    let end = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Rung hold end at "))
        .expect(&logs);
    let end_pts = pts_in(end).unwrap();
    assert!(
        end_pts >= 100_000_000 + left_ms * 1000 && end_pts < 100_000_000 + left_ms * 1000 + 600_000,
        "{end}"
    );
    let changes = rate_changes(&rig);
    assert!(
        changes
            .iter()
            .all(|c| c.0 >= end_pts || c.1.ends_with("60.000 -> 30.000")),
        "{changes:?}"
    );
}

// Ladder memory. At level 3 the cost model predicts the same pair cost at 60 as at 30 fps (one
// generated output per pair), but the real cost rises at 60 (32-35 ms at 30 fps, 37.6-44.1 ms
// after a step up to 60, budget 35.5 ms). Without a learned rise every clean-time step up passes.

fn ladder291_config() -> Config {
    Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0, 30.0, 20.0],
        drops_counted: true,
        generated_level: 3,
        reduced_search: true,
    }
}

fn ladder291_rig(at_30: fn(f64) -> f64, learned: Vec<(LearnedKey, Learned)>) -> Rig {
    let mut host = TestHost::default();
    host.running_cost_fn = Some(at_30);
    // One drop per 3 outputs shown at 60 fps: 10 per 0.5 s window.
    host.drop_every_at_60 = Some(3);
    host.learned = learned;
    Rig::with_host(ladder291_config(), host)
}

/// 43.1 ms at 60 fps (a reading after a step up), 33.0 ms at 30 fps.
fn ladder291_cost(fps: f64) -> f64 {
    if fps > 45.0 {
        43_100.0
    } else {
        33_000.0
    }
}

fn ups_to_60(rig: &Rig) -> Vec<i32> {
    rig.host
        .retargets
        .iter()
        .filter(|r| r.0 == 60.0)
        .map(|r| r.1)
        .collect()
}

#[test]
fn bug_a_a_step_up_that_rose_over_the_budget_is_not_taken_again() {
    let mut rig = ladder291_rig(ladder291_cost, Vec::new());
    rig.feed(
        &(0..70 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = rig.host.logs.join("\n");
    // 60 -> 30 by cost at 0.5 s; one clean-time step up at about 12 s that fails by cost; then
    // 30 fps for the rest: no second try, whatever the clean time.
    assert_eq!(ups_to_60(&rig).len(), 1, "{:?}\n{logs}", rig.host.retargets);
    assert_eq!(rig.program.rung(), 1, "{logs}");
    assert!(
        logs.contains(
            "Ladder learned cost rise x1.31 at 60.000 fps: 43.1 ms per source pair measured there"
        ),
        "{logs}"
    );
    let held: Vec<&String> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.starts_with("Ladder up held at "))
        .collect();
    assert!(held.len() >= 4, "{held:?}");
    assert!(
        held[0].contains("60.000 fps needs 43.1 ms per pair (33.0 ms predicted x1.31"),
        "{held:?}"
    );
    assert!(
        held[0].contains("budget 35.5 ms (rung 1 is the highest that fits)"),
        "{held:?}"
    );
}

#[test]
fn bug_a_the_lowest_observed_rise_still_holds_30_fps_at_32_to_35_ms() {
    // 37.6 ms at 60 fps (the lowest reading after a step up): x1.14 over 33.0 ms. Any cost of
    // 32-35 ms at 30 fps then predicts 36.5-39.9 ms at 60 fps, over 35.5.
    let mut rig = ladder291_rig(
        |fps| if fps > 45.0 { 37_600.0 } else { 33_000.0 },
        Vec::new(),
    );
    rig.feed(
        &(0..60 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = rig.host.logs.join("\n");
    assert_eq!(ups_to_60(&rig).len(), 1, "{logs}");
    assert!(
        logs.contains("Ladder learned cost rise x1.14 at 60.000 fps"),
        "{logs}"
    );
    assert_eq!(rig.program.rung(), 1);
}

#[test]
fn bug_a_a_cheaper_rung_below_lets_the_rate_above_back() {
    // The same rise, but 30 fps later costs 25 ms (a cooler device): 25 x 1.31 = 32.7 ms fits.
    let mut rig = ladder291_rig(ladder291_cost, Vec::new());
    rig.feed(
        &(0..30 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    assert_eq!(ups_to_60(&rig).len(), 1);
    rig.host.running_cost_fn = Some(|fps| if fps > 45.0 { 32_700.0 } else { 25_000.0 });
    rig.host.drop_every_at_60 = None;
    rig.feed(
        &(30 * 24..60 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = rig.host.logs.join("\n");
    assert_eq!(ups_to_60(&rig).len(), 2, "{logs}");
    assert_eq!(rig.program.rung(), 0, "{logs}");
}

#[test]
fn bug_b_a_new_program_starts_at_the_rung_learned_in_this_playback() {
    let mut first = ladder291_rig(ladder291_cost, Vec::new());
    first.feed(
        &(0..40 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = first.host.logs.join("\n");
    assert!(
        logs.contains("Ladder learned stable rung 30.000 fps at "),
        "{logs}"
    );
    // The activity comes back from the background: a new program (new frame processor) starts
    // the same stream at 46.5 s. Without the ladder memory it would start at 60 fps again.
    let mut second = ladder291_rig(ladder291_cost, first.host.learned.clone());
    second.feed(
        &(0..20 * 24)
            .map(|k| 46_487_000 + cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = second.host.logs.join("\n");
    assert_eq!(second.host.retargets.first(), Some(&(30.0, 0)), "{logs}");
    assert!(
        logs.contains(
            "Ladder memory of this playback: stable 30.000 fps, cost rise [60.000 fps x1.31]"
        ),
        "{logs}"
    );
    assert!(logs.contains("(rung 1 of [60.0, 30.0, 23.976023976023978]): learned earlier in this playback: 30.000 fps held 10000 ms"), "{logs}");
    assert!(ups_to_60(&second).is_empty(), "{logs}");
    assert_eq!(second.program.rung(), 1, "{logs}");
}

#[test]
fn bug_b_a_new_program_without_a_rise_starts_at_the_stable_rung_and_may_step_up() {
    // Stable 30 fps learned, no cost rise (the step up was never tried): the new program starts
    // at 30 and steps up after the clean time when the cost fits.
    let key = LearnedKey {
        width: W,
        height: H,
        source_mhz: 23976,
        generated_level: 3,
        reduced_search: true,
    };
    let learned = vec![(
        key,
        Learned {
            rises: Vec::new(),
            stable_fps: Some(30.0),
            ..Default::default()
        },
    )];
    let mut rig = ladder291_rig(|_| 20_000.0, learned);
    rig.host.drop_every_at_60 = None;
    rig.feed(
        &(0..20 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = rig.host.logs.join("\n");
    assert_eq!(rig.host.retargets.first(), Some(&(30.0, 0)), "{logs}");
    assert_eq!(ups_to_60(&rig).len(), 1, "{logs}");
    assert_eq!(rig.program.rung(), 0, "{logs}");
}

#[test]
fn bug_b_other_stream_conditions_do_not_share_the_memory() {
    let key = LearnedKey {
        width: W,
        height: H,
        source_mhz: 23976,
        generated_level: 0,
        reduced_search: false,
    };
    let learned = vec![(
        key,
        Learned {
            rises: vec![(60.0, 2.0)],
            stable_fps: Some(30.0),
            ..Default::default()
        },
    )];
    let mut rig = ladder291_rig(|_| 20_000.0, learned);
    rig.feed(&(0..2 * 24).map(|k| cfr(k, 24000, 1001)).collect::<Vec<_>>());
    assert!(rig.host.retargets.is_empty(), "{:?}", rig.host.retargets);
}

// The fit check on what the Vulkan worker spends (engine pair cost plus the fixed
// work per pair, `limit::fixed_pair_us`). Slow phone at Saver, 23.976 fps, held 30 fps:
// 33 ms per pair from the engine model, decoder input 1.8 ms per source, a source copy
// 1.2 ms per output not generated, present 3.3 ms per output.

fn s10e_saver_config() -> Config {
    Config {
        target_fps: 60.0,
        hdr: false,
        ladder_rates: vec![60.0, 30.0, 20.0],
        drops_counted: true,
        generated_level: 3,
        reduced_search: true,
    }
}

const S10E_FIXED: limit::FixedWork = limit::FixedWork {
    source_us: 1_800.0,
    plain_output_us: 1_200.0,
    present_us: 3_300.0,
};

fn s10e_saver_total(pts: i64, fps: f64, _low: bool) -> Option<f64> {
    (pts >= 400_000).then(|| if fps < 24.0 { 0.0 } else { 33_000.0 } + limit::fixed_pair_us(S10E_FIXED, FILM_FPS, fps, 3))
}

const FILM_FPS: f64 = 24000.0 / 1001.0;

#[test]
fn drops294_s10e_saver_30_does_not_fit_and_the_ladder_settles_at_plain() {
    let mut host = TestHost::default();
    host.cost_at_fn = Some(s10e_saver_total);
    let mut rig = Rig::with_host(s10e_saver_config(), host);
    rig.feed(
        &(0..25 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    let logs = rig.host.logs.join("\n");
    assert_eq!(rig.program.rung(), 2, "{logs}");
    assert!(
        logs.contains("Output rate 30.000 -> 23.976")
            && logs.contains("median of [39.2, 39.2, 39.2, 39.2] ms"),
        "{logs}"
    );
    assert!(
        logs.contains("Ladder up held")
            && logs.contains(
                "30.000 fps needs 39.2 ms per pair, busy share 0.94 over the margin 0.85"
            ),
        "{logs}"
    );
    assert!(
        !logs.contains("23.976 -> 30.000 fps") || logs.contains("cost retry 1 of 3"),
        "{logs}"
    );
    assert!(!logs.contains("no drops for 10000 ms"), "{logs}");
}

#[test]
fn drops294_control_engine_cost_alone_keeps_30_on_the_s10e() {
    // A fit check on the engine model only (33 ms of 35.5 at every rate at Saver): every
    // interpolating rung fits, so it never plays plain (the device then drops frames instead).
    let mut host = TestHost::default();
    host.cost_at_fn =
        Some(|pts, fps, _| (pts >= 400_000).then_some(if fps < 24.0 { 0.0 } else { 33_000.0 }));
    let mut rig = Rig::with_host(s10e_saver_config(), host);
    rig.feed(
        &(0..25 * 24)
            .map(|k| cfr(k, 24000, 1001))
            .collect::<Vec<_>>(),
    );
    assert!(rig.program.rung() < 2, "{}", rig.host.logs.join("\n"));
}

/// GL path, same ladder: plain by drops, a cost retry reaches 30 fps, the cost
/// fits there and at 60 from then on.
fn g1_cost(pts: i64, fps: f64, low: bool) -> Option<f64> {
    if pts < 400_000 {
        return None;
    }
    Some(match (low, pts < 45_500_000) {
        (false, _) => 73_100.0,
        (true, true) if fps > 31.0 => 64_000.0,
        (true, true) => s10e_slow_30(pts, i64::MAX),
        (true, false) => 30_500.0,
    })
}

#[test]
fn drops294_bug_a_no_step_up_before_the_up_wait_at_the_rung_a_cost_retry_reached() {
    let mut rig = s10e_0285_rig(g1_cost);
    rig.feed(&s10e_0285_frames(70));
    let logs = rig.host.logs.join("\n");
    let retry = rig
        .host
        .logs
        .iter()
        .find(|l| l.contains("cost retry 1 of 3"))
        .and_then(|l| pts_in(l))
        .expect("retry");
    let up = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Output rate 30.000 -> 60.000") && l.contains("no drops for"))
        .and_then(|l| pts_in(l));
    let up = up.expect("step up to 60 once the up wait passed at 30");
    assert!(
        up - retry >= 10_000_000,
        "retry at {retry}, up at {up}\n{logs}"
    );
}

// No clean-time step up without a usable cost, the start rung from the best cost known
// (performance test while the engine is unmeasured), cost retries predicted far over skipped.

fn ladder296_rig(
    cost: Option<CostAtFn>,
    drops: fn(i64) -> i64,
    prior: fn(f64) -> Option<f64>,
) -> Rig {
    let mut host = TestHost::default();
    host.cost_at_fn = cost;
    host.drop_fn = drops;
    host.prior_fn = prior;
    Rig::with_host(s10e_saver_config(), host)
}

/// GL path, Saver, 23.976 fps: 49.6 ms at 60 fps at 0.5 s (judged at 30), 36.3 ms at 30 fps in
/// ramp window 1 (1.0 s), then a reading that fits; 11-18 drops per window until the drop rule
/// reaches plain at 1.5 s. Without the ramp bound the ladder steps up again by clean time.
fn g1_ramp_cost(pts: i64, fps: f64, _low: bool) -> Option<f64> {
    (pts >= 400_000).then_some(if fps > 31.0 {
        49_600.0
    } else if pts < 1_250_000 {
        36_300.0
    } else {
        34_000.0
    })
}

fn g1_ramp_drops(pts: i64) -> i64 {
    match pts {
        p if p < 250_000 => 0,
        p if p < 750_000 => 18,
        p if p < 1_250_000 => 30,
        _ => 41,
    }
}

#[test]
fn ladder296_g1_no_clean_time_step_up_to_a_rung_only_ramp_windows_measured() {
    let mut rig = ladder296_rig(Some(g1_ramp_cost), g1_ramp_drops, |_| None);
    rig.feed(&s10e_0285_frames(40));
    let logs = rig.host.logs.join("\n");
    assert!(
        logs.contains("Output rate 30.000 -> 23.976 fps at 1500500 us"),
        "{logs}"
    );
    assert!(logs.contains("Ladder keeps the worst ramp window as the cost at 30.000 fps at 1500500 us: 36.3 ms per source pair (busy share 0.87)"), "{logs}");
    assert!(!logs.contains("23.976 -> 30.000 fps at 11"), "{logs}");
    assert!(
        !logs
            .lines()
            .any(|l| l.starts_with("Output rate 23.976 -> 30.000") && l.contains("no drops for")),
        "{logs}"
    );
    let held = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Ladder up held"))
        .expect("held");
    assert!(
        held.contains("30.000 fps needs 36.3 ms per pair") && held.contains("worst ramp window"),
        "{held}"
    );
    // The cost retry measures 30 fps again (predicted 0.87, under the skip share): it is made, and
    // the bound is dropped there.
    let retry = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Output rate 23.976 -> 30.000"))
        .expect("retry");
    assert!(
        retry.contains("cost retry 1 of 3")
            && retry.contains("36.3 ms per source pair measured before"),
        "{retry}"
    );
    assert!(
        logs.contains("Ladder ramp bound at 30.000 fps dropped at"),
        "{logs}"
    );
}

/// The first-run performance test on the slow phone (1080p): reduced search first output
/// 28.63 ms, each further one 7.81 ms. The fixed work read in the first plain windows is
/// 13.7-17.5 ms per pair; assumed to split like the pass-timing terms, x2.6.
const S10E_PERF_SAVER: limit::Cost = limit::Cost {
    first_us: 28_630.0,
    extra_us: 7_810.0,
};
const S10E_PLAIN_FIXED: limit::FixedWork = limit::FixedWork {
    source_us: 4_680.0,
    plain_output_us: 3_120.0,
    present_us: 8_580.0,
};

#[test]
fn ladder296_s10e_saver_starts_at_plain_by_the_performance_test_with_fixed_work() {
    let prior = |fps| {
        Some(limit::prior_pair_us(
            S10E_PERF_SAVER,
            1.0,
            S10E_PLAIN_FIXED,
            FILM_FPS,
            fps,
            3,
        ))
    };
    let mut rig = ladder296_rig(None, |_| 0, prior);
    rig.feed(&s10e_0285_frames(14));
    let logs = rig.host.logs.join("\n");
    assert_eq!(
        rig.host.retargets.first(),
        Some(&(FILM_FPS, 0)),
        "plain from output 0\n{logs}"
    );
    assert_eq!(rig.program.rung(), 2, "{logs}");
    let start = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Segment start rung"))
        .expect("start line");
    assert!(
        start.starts_with("Segment start rung 2 (23.976 fps)")
            && start.contains("performance test prediction"),
        "{start}"
    );
    assert!(
        rig.statuses()
            .iter()
            .any(|s| s.0.starts_with("Plain playback: device too slow")),
        "{:?}",
        rig.statuses()
    );
    assert!(
        logs.contains("Ladder up held") && !logs.contains("no drops for"),
        "{logs}"
    );

    // Control: a device with half that test cost and no fixed work still starts at 60 fps
    // (x1.6 playback over test: 22.9 ms of 35.5).
    let half = limit::Cost {
        first_us: S10E_PERF_SAVER.first_us / 2.0,
        extra_us: S10E_PERF_SAVER.extra_us / 2.0,
    };
    let mut host = TestHost::default();
    host.prior_fn = |fps| {
        let half = limit::Cost {
            first_us: S10E_PERF_SAVER.first_us / 2.0,
            extra_us: S10E_PERF_SAVER.extra_us / 2.0,
        };
        Some(limit::prior_pair_us(
            half,
            1.0,
            limit::FixedWork::default(),
            FILM_FPS,
            fps,
            3,
        ))
    };
    assert!(
        limit::prior_pair_us(half, 1.0, limit::FixedWork::default(), FILM_FPS, 60.0, 3)
            < 0.85 * 1e6 / FILM_FPS
    );
    let mut rig = Rig::with_host(s10e_saver_config(), host);
    rig.feed(&s10e_0285_frames(2));
    assert!(rig.host.retargets.is_empty(), "{:?}", rig.host.retargets);
    assert!(
        rig.host
            .logs
            .iter()
            .any(|l| l.starts_with("Segment start rung 0 (60.000 fps)")
                && l.contains("fits by performance test prediction")),
        "{:?}",
        rig.host.logs
    );
}

/// First video after an app start, no fixed-work reading yet: the test read 28.46 ms first +
/// 7.63 ms further outputs. Raised by 1.6 for playback it is 45.5 ms (busy share 1.09): plain from 0.
#[test]
fn fix297_first_video_without_fixed_reading_starts_plain_by_the_playback_factor() {
    const V1_PERF: limit::Cost = limit::Cost {
        first_us: 28_460.0,
        extra_us: 7_630.0,
    };
    let prior = |fps| {
        Some(limit::prior_pair_us(
            V1_PERF,
            1.0,
            limit::FixedWork::default(),
            FILM_FPS,
            fps,
            3,
        ))
    };
    assert!(
        (limit::prior_pair_us(V1_PERF, 1.0, limit::FixedWork::default(), FILM_FPS, 60.0, 3)
            - 45_536.0)
            .abs()
            < 1.0
    );
    let mut rig = ladder296_rig(None, |_| 0, prior);
    rig.feed(&s10e_0285_frames(3));
    let logs = rig.host.logs.join("\n");
    assert_eq!(
        rig.host.retargets.first(),
        Some(&(FILM_FPS, 0)),
        "plain from output 0\n{logs}"
    );
    assert_eq!(rig.program.rung(), 2, "{logs}");
    let start = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Segment start rung"))
        .expect("start line");
    assert!(
        start.starts_with("Segment start rung 2 (23.976 fps)")
            && start.contains("performance test prediction")
            && start.contains("45.5 ms per source pair, busy share 1.09"),
        "{start}"
    );
    assert!(
        !logs.contains("frames dropped in the last window"),
        "{logs}"
    );
}

#[test]
fn ladder296_main_phone_start_rungs_unchanged() {
    // Fast phone (limit.rs pass timing): Max at the 120 and 60 Hz modes, with the slow phone's fixed
    // work as an upper bound and the pass timing as the test cost. With x1.6 it is 31.0 ms per pair
    // at 119.88 fps (busy share 0.74): rung 0 still fits. Default backend NPU: no prediction.
    let config = || Config {
        target_fps: 120.0,
        hdr: false,
        ladder_rates: vec![120.0, 60.0],
        drops_counted: true,
        generated_level: 0,
        reduced_search: false,
    };
    for prior in [None, Some(())] {
        let mut host = TestHost::default();
        if prior.is_some() {
            host.prior_fn = |fps| {
                let main = limit::Cost {
                    first_us: 2_280.0 + 149.0 + 1_080.0,
                    extra_us: 149.0 + 1_080.0,
                };
                let fixed = limit::FixedWork {
                    source_us: 1_800.0,
                    plain_output_us: 1_200.0,
                    present_us: 3_300.0,
                };
                Some(limit::prior_pair_us(main, 1.0, fixed, FILM_FPS, fps, 0))
            };
            let share = (host.prior_fn)(5.0 * FILM_FPS).expect("prior") * FILM_FPS / 1e6;
            assert!((share - 0.74).abs() < 0.01, "{share}");
        }
        let mut rig = Rig::with_host(config(), host);
        rig.feed(&s10e_0285_frames(2));
        let logs = rig.host.logs.join("\n");
        assert!(rig.host.retargets.is_empty(), "{prior:?}: {logs}");
        assert_eq!(rig.program.rung(), 0, "{logs}");
        // 120 Hz snaps to 5 x 23.976.
        assert!(
            logs.contains("Segment start rung 0 (119.880 fps)"),
            "{logs}"
        );
    }
}

/// Vulkan path, Saver: 62.5 ms at 60 fps at 0.5 s, then at 30 fps ramp windows of 47.0 ms
/// (busy share 1.13) and 41.0 ms (0.98) with 10-14 drops, plain at 1.5 s. At plain the model
/// at 30 fps with the interpolating fixed work reads about 38 ms (0.91).
fn v1_cost(pts: i64, fps: f64, _low: bool) -> Option<f64> {
    (pts >= 400_000).then_some(if fps > 31.0 {
        62_500.0
    } else if pts < 1_250_000 {
        47_000.0
    } else if pts < 1_750_000 {
        41_000.0
    } else {
        38_000.0
    })
}

fn v1_drops(pts: i64) -> i64 {
    match pts {
        p if p < 250_000 => 0,
        p if p < 750_000 => 11,
        p if p < 1_250_000 => 21,
        _ => 35,
    }
}

#[test]
fn ladder296_v1_cost_retry_predicted_far_over_is_skipped() {
    let mut rig = ladder296_rig(Some(v1_cost), v1_drops, |_| None);
    rig.feed(&s10e_0285_frames(80));
    let logs = rig.host.logs.join("\n");
    assert!(logs.contains("Ladder keeps the worst ramp window as the cost at 30.000 fps at 1500500 us: 47.0 ms per source pair (busy share 1.13)"), "{logs}");
    let skip = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Cost retry 1 of 3 skipped"))
        .expect("skip");
    assert!(
        skip.contains("busy share 1.13 over the skip cutoff 1.10")
            && skip.contains("worst ramp window"),
        "{skip}"
    );
    let at = pts_in(skip).expect("pts");
    assert!((31_000_000..33_000_000).contains(&at), "{skip}");
    assert!(
        logs.contains("Cost retry failed (1 of 3): next retry after 60 s at the source rate"),
        "{logs}"
    );
    assert!(!logs.contains("23.976 -> 30.000"), "{logs}");
    assert_eq!(rig.program.rung(), 2);

    // Control: a ramp only up to 1.05 (under the skip share) is retried.
    let mut rig = ladder296_rig(
        Some(|pts, fps, _| {
            (pts >= 400_000).then_some(if fps > 31.0 { 62_500.0 } else { 43_800.0 })
        }),
        v1_drops,
        |_| None,
    );
    rig.feed(&s10e_0285_frames(40));
    assert!(
        rig.host
            .logs
            .iter()
            .any(|l| l.starts_with("Output rate 23.976 -> 30.000")
                && l.contains("cost retry 1 of 3")),
        "{:?}",
        rig.host.logs
    );
}

/// Vulkan path, Saver: plain by 1.5 s, the cost model then predicts 42.9 ms per pair at 30 fps
/// (busy share 1.03) at every rate. With the GL cutoff 1.10 the 30 s retry is made and fails by
/// drops in its ramp. The Vulkan path's cutoff is the worker share 1.00: the retry is skipped,
/// logged, and the back-off goes on.
fn v1_plain_cost(pts: i64, _fps: f64, _low: bool) -> Option<f64> {
    (pts >= 400_000).then_some(42_900.0)
}

#[test]
fn fix297_vulkan_retry_predicted_over_the_worker_share_is_skipped() {
    let mut host = TestHost::default();
    host.cost_at_fn = Some(v1_plain_cost);
    host.drop_fn = v1_drops;
    host.skip_share = rate::LADDER_COST_RETRY_SKIP_SHARE_WORKER;
    let mut rig = Rig::with_host(s10e_saver_config(), host);
    rig.feed(&s10e_0285_frames(100));
    let logs = rig.host.logs.join("\n");
    let skip = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Cost retry 1 of 3 skipped"))
        .expect("skip");
    assert!(
        skip.contains("42.9 ms per source pair")
            && skip.contains("busy share 1.03 over the skip cutoff 1.00"),
        "{skip}"
    );
    assert!(
        logs.contains("Cost retry failed (1 of 3): next retry after 60 s at the source rate"),
        "{logs}"
    );
    let skip2 = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Cost retry 2 of 3 skipped"))
        .expect("second skip");
    assert!(
        pts_in(skip2).expect("pts") - pts_in(skip).expect("pts") >= 60_000_000,
        "{skip}\n{skip2}"
    );
    let plain_at = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Output rate 30.000 -> 23.976"))
        .and_then(|l| pts_in(l))
        .expect("plain");
    assert!(plain_at < 5_000_000, "{logs}");
    assert!(!logs.contains("23.976 -> 30.000"), "{logs}");
    assert_eq!(rig.program.rung(), 2);

    // Control: the same run with FISP's cutoff 1.10 (GL path) makes the retry.
    let mut host = TestHost::default();
    host.cost_at_fn = Some(v1_plain_cost);
    host.drop_fn = v1_drops;
    let mut rig = Rig::with_host(s10e_saver_config(), host);
    rig.feed(&s10e_0285_frames(40));
    assert!(
        rig.host
            .logs
            .iter()
            .any(|l| l.starts_with("Output rate 23.976 -> 30.000")
                && l.contains("cost retry 1 of 3")),
        "{:?}",
        rig.host.logs
    );
}

// One measured try per stream size while only the performance test predicts a rung, and
// a kept ramp bound also holds every higher rate.

/// Vulkan path, Saver: the engine is never measured at plain, so every prediction is the test with
/// the plain fixed reading (61.6 ms, busy share 1.48). Without one measured try, 30 fps is never
/// tried. A real retry costs 55.2 ms in the ramp (21-24 drops a window), then 42.9 ms at plain.
fn v1_298_cost(pts: i64, _fps: f64, _low: bool) -> Option<f64> {
    match pts {
        p if p < 30_200_000 => None,
        p if p < 31_200_000 => Some(55_200.0),
        _ => Some(42_900.0),
    }
}

fn v1_298_drops(pts: i64) -> i64 {
    match pts {
        p if p < 30_300_000 => 0,
        p if p < 30_800_000 => 21,
        _ => 45,
    }
}

fn v1_298_host() -> TestHost {
    let mut host = TestHost::default();
    host.prior_fn = |_| Some(61_600.0);
    host.skip_share = rate::LADDER_COST_RETRY_SKIP_SHARE_WORKER;
    host
}

#[test]
fn fix298_v1_one_measured_try_then_retries_skip_by_the_measured_cost() {
    let mut host = v1_298_host();
    host.cost_at_fn = Some(v1_298_cost);
    host.drop_fn = v1_298_drops;
    let mut rig = Rig::with_host(s10e_saver_config(), host);
    rig.feed(&s10e_0285_frames(100));
    let logs = rig.host.logs.join("\n");
    assert_eq!(
        rig.host.retargets.first(),
        Some(&(FILM_FPS, 0)),
        "plain from output 0\n{logs}"
    );
    let made = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Cost retry 1 of 3 made at"))
        .expect("made");
    assert!(
        made.contains("61.6 ms per source pair (performance test prediction")
            && made
                .contains("busy share 1.48 over the skip cutoff 1.00: no engine measurement yet"),
        "{made}"
    );
    assert!(
        (29_500_000..31_000_000).contains(&pts_in(made).expect("pts")),
        "{made}"
    );
    let ups: Vec<&String> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.starts_with("Output rate 23.976 -> 30.000"))
        .collect();
    assert_eq!(ups.len(), 1, "{logs}");
    assert!(
        ups[0].contains("cost retry 1 of 3")
            && ups[0].contains("no engine measurement yet (one measured try)"),
        "{}",
        ups[0]
    );
    // It fails in the ramp; the measured cost is kept as the bound and in the ladder memory.
    assert!(
        logs.contains("Ladder keeps the worst ramp window as the cost at 30.000 fps")
            && logs.contains("55.2 ms per source pair (busy share 1.32)"),
        "{logs}"
    );
    assert!(
        logs.contains("Ladder memory keeps the measured busy share 1.32 at 30.000 fps"),
        "{logs}"
    );
    assert!(
        logs.contains("Cost retry failed (1 of 3): next retry after 60 s at the source rate"),
        "{logs}"
    );
    let skip = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Cost retry 2 of 3 skipped"))
        .expect("skip");
    assert!(
        skip.contains("55.2 ms per source pair (worst ramp window")
            && skip.contains("busy share 1.32 over the skip cutoff 1.00"),
        "{skip}"
    );
    assert!(!logs.contains("Cost retry 2 of 3 made"), "{logs}");
    assert_eq!(rig.program.rung(), 2);

    // A second stream of the same size in the same app process (a new program with this process's
    // ladder memory): its engine is unmeasured again, but no unmeasured try is made; the start rung
    // and the 30 s retry read the measured cost.
    let mut host = v1_298_host();
    host.learned = rig.host.learned.clone();
    let mut second = Rig::with_host(s10e_saver_config(), host);
    second.feed(&s10e_0285_frames(40));
    let logs = second.host.logs.join("\n");
    assert!(
        logs.contains("measured busy share [30.000 fps 1.32], unmeasured try made [30.000 fps]"),
        "{logs}"
    );
    let start = second
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Segment start rung"))
        .expect("start line");
    assert!(
        start.starts_with("Segment start rung 2 (23.976 fps)")
            && start.contains("cost measured earlier in this app process"),
        "{start}"
    );
    let skip = second
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Cost retry 1 of 3 skipped"))
        .expect("skip");
    assert!(
        skip.contains("55.2 ms per source pair (cost measured earlier in this app process, ladder memory), busy share 1.32 over the skip cutoff 1.00"),
        "{skip}"
    );
    assert!(
        !logs.contains("made at") && !logs.contains("23.976 -> 30.000"),
        "{logs}"
    );

    // A backend without a prediction (NPU: no performance test, no cost model) shares the memory key
    // but does not read the GPU's measured cost.
    let mut host = TestHost::default();
    host.learned = rig.host.learned.clone();
    let mut npu = Rig::with_host(s10e_saver_config(), host);
    npu.feed(&s10e_0285_frames(3));
    let start = npu
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Segment start rung"))
        .expect("start line");
    assert!(
        start.starts_with("Segment start rung 0 (60.000 fps)")
            && start.contains("no cost known yet"),
        "{start}"
    );
}

/// GL path, Saver: plain from the start by the test (40.5 ms), the 30 s retry fails in its ramp
/// (44.9 ms) and its bound is kept. The model at plain then fits 60 fps, so a bound that held only
/// its own rate would let clean time step up to 30 and then 60 fps.
fn g1_298_cost(pts: i64, _fps: f64, _low: bool) -> Option<f64> {
    match pts {
        p if p < 30_200_000 => None,
        p if p < 31_200_000 => Some(44_900.0),
        _ => Some(30_000.0),
    }
}

fn g1_298_drops(pts: i64) -> i64 {
    match pts {
        p if p < 30_300_000 => 0,
        p if p < 30_800_000 => 7,
        _ => 20,
    }
}

#[test]
fn fix298_g1_failed_retry_keeps_its_bound_and_only_retry_2_returns() {
    let mut host = TestHost::default();
    host.cost_at_fn = Some(g1_298_cost);
    host.drop_fn = g1_298_drops;
    host.prior_fn = |_| Some(40_500.0);
    let mut rig = Rig::with_host(s10e_saver_config(), host);
    rig.feed(&s10e_0285_frames(100));
    let logs = rig.host.logs.join("\n");
    let ups: Vec<&String> = rig
        .host
        .logs
        .iter()
        .filter(|l| l.starts_with("Output rate 23.976 -> 30.000"))
        .collect();
    assert!(
        ups[0].contains("cost retry 1 of 3")
            && ups[0].contains("40.5 ms per source pair measured before"),
        "{logs}"
    );
    assert!(
        logs.contains("Ladder keeps the worst ramp window as the cost at 30.000 fps")
            && logs.contains("44.9 ms per source pair (busy share 1.08)"),
        "{logs}"
    );
    assert!(
        logs.contains("Cost retry failed (1 of 3): next retry after 60 s at the source rate"),
        "{logs}"
    );
    assert!(
        !rig.host
            .logs
            .iter()
            .any(|l| l.starts_with("Output rate 23.976 -> 30.000") && l.contains("no drops for")),
        "{logs}"
    );
    let held = rig
        .host
        .logs
        .iter()
        .find(|l| l.starts_with("Ladder up held") && pts_in(l).is_some_and(|p| p > 40_000_000))
        .expect("held");
    assert!(
        held.contains("30.000 fps needs 44.9 ms per pair") && held.contains("worst ramp window"),
        "{held}"
    );
    // The next try is retry 2, 60 s at the source rate later; nothing reaches 60 fps before it.
    assert_eq!(ups.len(), 2, "{logs}");
    assert!(ups[1].contains("cost retry 2 of 3"), "{}", ups[1]);
    let retry2 = pts_in(ups[1]).expect("pts");
    assert!(retry2 >= 90_000_000, "{}", ups[1]);
    assert!(
        !rig.host
            .logs
            .iter()
            .any(|l| l.contains("-> 60.000 fps") && pts_in(l).is_some_and(|p| p < retry2)),
        "{logs}"
    );
}
