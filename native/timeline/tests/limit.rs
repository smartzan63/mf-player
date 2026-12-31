//! Performance limit on real measured costs.
//!
//! Slow phone (Mali GPU, 1080p pass timing): fine flow 1/4 41 ms, 1/8 11, coarse 11, cut 1,
//! pyramid 0.6, mid 1, warp 5.5 per output: first output 71.1 ms, each further output 6.5 ms.
//! The live model measured 74.4 ms per pair at medium, 60 fps. Reduced search: the analysis
//! share 0.27 from the same pass timing, so first 6.5 + 64.6 x 0.27 ms; further outputs kept at
//! 6.5 ms (inferred, not measured).
//! Fast phone (Adreno GPU, 1080p pass timing): analysis 2.28 ms normal, 0.99 ms reduced;
//! mid 0.149 / 0.045 ms; warp 1.08 / 1.10 ms.

use smooth_timeline::limit::{self, Applies, Conditions, Cost, Measured, POSITIONS};
use smooth_timeline::rungs_for;

const FILM: f64 = 24000.0 / 1001.0;

fn s10e() -> Measured {
    Measured {
        normal: Cost::new(71_100.0, 6_500.0),
        reduced: Cost::new(6_500.0 + 64_600.0 * 0.27, 6_500.0),
    }
}

fn main_phone() -> Measured {
    Measured {
        normal: Cost::new(2_280.0 + 149.0 + 1_080.0, 149.0 + 1_080.0),
        reduced: Cost::new(990.0 + 45.0 + 1_100.0, 45.0 + 1_100.0),
    }
}

/// The slow phone's fixed 60 Hz panel: target / n down to 20 fps (spec, frame rate ladder).
const S10E_LADDER: [f64; 3] = [60.0, 30.0, 20.0];
/// Assumed: the fast phone's ladder at "max": 120 Hz and 60 Hz modes.
const MAIN_LADDER: [f64; 2] = [120.0, 60.0];

/// Worker work outside the engine model, from the slow phone's pass timing (decoder input
/// 1.8 ms, present 3.3 ms per output) and a source copy of 1.2 ms. The fast phone's numbers are
/// not measured: the slow phone's are an upper bound for it.
const S10E_FIXED: limit::FixedWork = limit::FixedWork {
    source_us: 1_800.0,
    plain_output_us: 1_200.0,
    present_us: 3_300.0,
};

#[test]
fn fixed_work_per_pair_counts_sources_copies_and_presents() {
    // Saver (level 3) at 30 fps: 1.25 outputs per pair, 1 generated: 1.8 + 0.25 x 1.2 + 1.25 x 3.3.
    let us = limit::fixed_pair_us(S10E_FIXED, FILM, 30.0, 3);
    assert!(
        (us - (1_800.0 + 0.2513 * 1_200.0 + 1.2513 * 3_300.0)).abs() < 5.0,
        "{us}"
    );
    // Plain (the source rate): one conversion, one copy, one present.
    assert!((limit::fixed_pair_us(S10E_FIXED, FILM, FILM, 3) - 6_300.0).abs() < 1e-6);
    // Max (level 0) at 60 fps: 60 / 23.976 hits a source frame almost never, so nearly every
    // output is generated and no copy is counted.
    let max = limit::fixed_pair_us(S10E_FIXED, FILM, 60.0, 0);
    assert!((max - (1_800.0 + 2.5025 * 3_300.0)).abs() < 20.0, "{max}");
    assert_eq!(limit::fixed_pair_us(S10E_FIXED, 0.0, 30.0, 3), 0.0);
}

#[test]
fn s10e_saver_30_fps_is_over_the_busy_margin_and_plain_fits() {
    // Saver at 30 fps: the engine model of 33 ms per pair fits alone (0.79), but with the fixed
    // work the worker is over the margin, and such a run drops frames.
    let interval = 1e6 / FILM;
    assert!(limit::busy_share(33_000.0, interval) <= 0.85);
    let at30 = limit::busy_share(
        33_000.0 + limit::fixed_pair_us(S10E_FIXED, FILM, 30.0, 3),
        interval,
    );
    assert!((at30 - 0.94).abs() < 0.005 && at30 > 0.85, "{at30}");
    let at60 = limit::busy_share(
        33_000.0 + limit::fixed_pair_us(S10E_FIXED, FILM, 60.0, 3),
        interval,
    );
    assert!(at60 > 0.85, "{at60}");
    let plain = limit::busy_share(limit::fixed_pair_us(S10E_FIXED, FILM, FILM, 3), interval);
    assert!(plain < 0.2, "{plain}");
}

#[test]
fn main_phone_1080p_keeps_every_rung_with_the_fixed_work() {
    // Fast phone at 1080p (pass timing above), Max at 120 and 60 fps, with the slow phone's fixed
    // work as an upper bound: both still fit, so its rungs stay.
    let interval = 1e6 / FILM;
    for fps in MAIN_LADDER {
        let pair = limit::pair_us(main_phone().normal.unwrap(), FILM, fps, 0);
        let share = limit::busy_share(
            pair + limit::fixed_pair_us(S10E_FIXED, FILM, fps, 0),
            interval,
        );
        assert!(share <= 0.85, "{fps} fps: {share}");
    }
    assert_eq!(limit::busy_share(1.0, 0.0), f64::INFINITY);
}

#[test]
fn ladder296_prediction_uses_the_interpolating_fixed_reading_over_a_plain_one() {
    // The plain fixed reading can be well above the interpolating one at a held 30 fps.
    // Assumed: the plain reading splits like the pass-timing terms, x2.6 (16.4 ms at plain).
    let to = |w: limit::FixedWork| {
        [
            Some(w.source_us),
            Some(w.plain_output_us),
            Some(w.present_us),
        ]
    };
    let plain = limit::FixedWork {
        source_us: 4_680.0,
        plain_output_us: 3_120.0,
        present_us: 8_580.0,
    };
    let both = limit::FixedReadings {
        interpolating: to(S10E_FIXED),
        plain: to(plain),
    };
    let (work, reading) = limit::fixed_for(&both, FILM, 30.0);
    assert_eq!(reading, limit::FixedReading::Interpolating);
    let at30 = limit::fixed_pair_us(work, FILM, 30.0, 3);
    assert!((at30 - 6_230.0).abs() < 20.0, "{at30}");
    // Only a plain reading: used, and named a plain reading (the window line and a log say so).
    let only_plain = limit::FixedReadings {
        interpolating: [None; 3],
        plain: to(plain),
    };
    let (work, reading) = limit::fixed_for(&only_plain, FILM, 30.0);
    assert_eq!(reading, limit::FixedReading::Plain);
    let from_plain = limit::fixed_pair_us(work, FILM, 30.0, 3);
    assert!(
        from_plain > 14_000.0 && from_plain < 17_500.0,
        "{from_plain}"
    );
    // At plain itself the plain reading; nothing measured: 0.
    let (work, reading) = limit::fixed_for(&both, FILM, FILM);
    assert_eq!(reading, limit::FixedReading::Plain);
    assert!((limit::fixed_pair_us(work, FILM, FILM, 3) - 16_380.0).abs() < 1e-6);
    let (work, reading) = limit::fixed_for(&limit::FixedReadings::default(), FILM, 30.0);
    assert_eq!(
        (work, reading),
        (limit::FixedWork::default(), limit::FixedReading::None)
    );
    // Busy share at 30 fps with the engine at 33 ms: 0.94 from the interpolating reading, 1.18
    // from the plain one.
    let interval = 1e6 / FILM;
    assert!((limit::busy_share(33_000.0 + at30, interval) - 0.94).abs() < 0.01);
    assert!(limit::busy_share(33_000.0 + from_plain, interval) > 1.1);
}

#[test]
fn ladder296_prior_adds_scaled_engine_cost_and_fixed_work() {
    let perf = Cost::new(28_630.0, 7_810.0).unwrap();
    // Saver at 30 fps: one generated output per pair. The engine term is raised by the
    // playback factor 1.6 (45.8 ms, busy share 1.10: the test reading alone no longer fits).
    let f = limit::PRIOR_PLAYBACK_FACTOR;
    assert_eq!(f, 1.6);
    assert!(
        (limit::prior_pair_us(perf, 1.0, limit::FixedWork::default(), FILM, 30.0, 3)
            - 28_630.0 * f)
            .abs()
            < 1.0
    );
    let scaled = limit::prior_pair_us(perf, 0.5, S10E_FIXED, FILM, 30.0, 3);
    assert!(
        (scaled - (14_315.0 * f + limit::fixed_pair_us(S10E_FIXED, FILM, 30.0, 3))).abs() < 1.0,
        "{scaled}"
    );
    // At the source rate: the fixed work only.
    assert!((limit::prior_pair_us(perf, 1.0, S10E_FIXED, FILM, FILM, 3) - 6_300.0).abs() < 1e-6);
}

#[test]
fn early_swapchain_wait_does_not_cap_24_to_60() {
    // A 517 ms window had 31 acquires taking 350.8 ms, at least 34 ms
    // of queue lead, and a 36.7 ms total prediction per source pair.
    // Replay the average wait with the remaining work held constant.
    let wait = 350_800 / 31;
    let other = 36_700.0 - 2.5 * wait as f64;
    let cost = |lead_ns| {
        let work = limit::FixedWork {
            present_us: limit::present_work_us(wait, wait, lead_ns) as f64,
            ..Default::default()
        };
        other + limit::fixed_pair_us(work, 24.0, 60.0, 3)
    };
    assert!(cost(34_000_000) < limit::budget_us(24.0));
    assert!(cost(0) > limit::budget_us(24.0));
}

#[test]
fn present_keeps_submit_time_and_wait_beyond_queue_lead() {
    use limit::present_work_us;
    assert_eq!(present_work_us(13_000, 11_000, 34_000_000), 2_000);
    assert_eq!(present_work_us(13_000, 11_000, 3_000_999), 10_000);
    assert_eq!(present_work_us(13_000, 11_000, -1), 13_000);
    assert_eq!(present_work_us(40_000, 0, 50_000_000), 40_000);
}

#[test]
fn work_mean_needs_four_samples_and_follows_new_ones() {
    let mut m = limit::WorkMean::default();
    for _ in 0..3 {
        m.add(2_000.0);
    }
    assert_eq!(m.us(), None);
    m.add(2_000.0);
    assert_eq!(m.us(), Some(2_000.0));
    m.add(3_000.0);
    assert!((m.us().unwrap() - 2_100.0).abs() < 1e-9);
}

#[test]
fn prediction_matches_the_s10e_live_measurement() {
    let us = limit::pair_us(s10e().normal.unwrap(), FILM, 60.0, 2);
    assert!(
        (us - 74_400.0).abs() < 500.0,
        "medium at 60 fps: {us} us, live model measured 74.4 ms"
    );
}

#[test]
fn s10e_sustains_only_saver_and_at_60() {
    let plan = limit::plan(&s10e(), 1.0, FILM, &S10E_LADDER);
    assert_eq!(rungs_for(&S10E_LADDER, FILM), vec![60.0, 30.0, FILM]);
    let saver = plan[0].unwrap();
    assert_eq!(saver.rung, Some(0), "saver {saver:?}");
    for (i, p) in plan.iter().enumerate().skip(1) {
        let p = p.unwrap();
        assert_eq!(p.rung, None, "{} {p:?}", POSITIONS[i].name);
        // The lock line quotes the cost at the lowest interpolating rung (30 fps): over the budget.
        assert!(
            p.pair_us > limit::budget_us(FILM),
            "{} {p:?}",
            POSITIONS[i].name
        );
    }
    assert_eq!(limit::best(&plan), Some(0));
    assert_eq!(limit::max_allowed(limit::best(&plan), false, true), 0);
}

#[test]
fn main_phone_sustains_max_at_120() {
    let plan = limit::plan(&main_phone(), 1.0, FILM, &MAIN_LADDER);
    for (i, p) in plan.iter().enumerate() {
        assert_eq!(p.unwrap().rung, Some(0), "{} {p:?}", POSITIONS[i].name);
    }
    assert_eq!(limit::best(&plan), Some(4));
    assert_eq!(limit::max_allowed(Some(4), false, true), 4);
}

#[test]
fn pixel_scale_moves_4k_down() {
    let scale = limit::pixel_scale(3840, 2160);
    assert_eq!(scale, 4.0);
    // Fast phone at 4K: Max needs 4 x 7.2 ms at 120 fps, within the 35.4 ms budget.
    let plan = limit::plan(&main_phone(), scale, FILM, &MAIN_LADDER);
    let max = plan[4].unwrap();
    assert_eq!(max.rung, Some(0), "{max:?}");
    assert!((max.pair_us - 28_784.0).abs() < 1.0, "{max:?}");
    assert_eq!(limit::best(&plan), Some(4));
    // Six times the clip's pixels: Max steps down to 60 fps, Saver keeps 120.
    let plan = limit::plan(&main_phone(), 6.0, FILM, &MAIN_LADDER);
    assert_eq!(plan[4].unwrap().rung, Some(1), "{:?}", plan[4]);
    assert_eq!(plan[0].unwrap().rung, Some(0), "{:?}", plan[0]);
    assert_eq!(limit::best(&plan), Some(4));
    // Slow phone at 4K: nothing fits, only Saver stays selectable.
    let plan = limit::plan(&s10e(), scale, FILM, &S10E_LADDER);
    assert_eq!(limit::best(&plan), None);
    assert_eq!(limit::max_allowed(None, false, true), 0);
}

#[test]
fn unmeasured_positions_have_no_step() {
    let m = Measured {
        normal: s10e().normal,
        reduced: None,
    };
    let plan = limit::plan(&m, 1.0, FILM, &S10E_LADDER);
    assert_eq!(plan[0], None);
    assert_eq!(limit::best(&plan), None);
    assert_eq!(Cost::new(f64::NAN, 1.0), None);
    assert_eq!(Cost::new(-1.0, 1.0), None);
}

#[test]
fn bypass_and_inapplicable_results_unlock_everything() {
    assert_eq!(limit::max_allowed(Some(0), true, true), 4);
    assert_eq!(limit::max_allowed(None, true, true), 4);
    assert_eq!(limit::max_allowed(Some(1), false, false), 4);
    assert_eq!(limit::max_allowed(Some(2), false, true), 2);
}

#[test]
fn stored_result_under_other_conditions() {
    let stored = Conditions {
        engine_version: 285,
        power_save: false,
        refresh_hz: 120.0,
        charging: true,
    };
    assert_eq!(limit::applies(&stored, &stored), Applies::Yes);
    assert_eq!(
        limit::applies(
            &stored,
            &Conditions {
                charging: false,
                ..stored
            }
        ),
        Applies::Yes
    );
    assert_eq!(
        limit::applies(
            &stored,
            &Conditions {
                refresh_hz: 120.2,
                ..stored
            }
        ),
        Applies::Yes
    );
    assert_eq!(
        limit::applies(
            &stored,
            &Conditions {
                power_save: true,
                ..stored
            }
        ),
        Applies::PowerSave
    );
    assert_eq!(
        limit::applies(
            &stored,
            &Conditions {
                refresh_hz: 60.0,
                ..stored
            }
        ),
        Applies::Refresh
    );
    assert_eq!(
        limit::applies(
            &stored,
            &Conditions {
                refresh_hz: f64::NAN,
                ..stored
            }
        ),
        Applies::Refresh
    );
    // An engine change outranks the others: the test runs again.
    assert_eq!(
        limit::applies(
            &stored,
            &Conditions {
                engine_version: 286,
                power_save: true,
                ..stored
            }
        ),
        Applies::Rerun
    );
}

#[test]
fn npu_fit_recovers_both_terms() {
    let c = s10e().normal.unwrap();
    let (l3, l0) = (
        limit::pair_us(c, FILM, 60.0, 3),
        limit::pair_us(c, FILM, 60.0, 0),
    );
    let fit = limit::fit_from_levels(FILM, 60.0, l3, l0).unwrap();
    assert!(
        (fit.first_us - c.first_us).abs() < 1e-6 && (fit.extra_us - c.extra_us).abs() < 1e-6,
        "{fit:?}"
    );
    assert_eq!(limit::fit_from_levels(FILM, 60.0, f64::NAN, l0), None);
    // A level-0 pass faster than level 3 (noise) clamps the further output at zero.
    assert_eq!(
        limit::fit_from_levels(FILM, 60.0, l3, l3 * 0.5)
            .unwrap()
            .extra_us,
        0.0
    );
}

#[test]
fn unmeasured_further_output_is_filled_in() {
    // Slow phone, normal pass with a degraded governor: one output per pair, `extra` never measured.
    let m = Measured::from_costs([71_100.0, f64::NAN, 23_942.0, 6_500.0]);
    assert_eq!(m.normal, Cost::new(71_100.0, 6_500.0));
    let m = Measured::from_costs([71_100.0, f64::NAN, f64::NAN, f64::NAN]);
    assert_eq!(m.normal, Cost::new(71_100.0, 7_110.0));
    assert_eq!(m.reduced, None);
    let m = Measured::from_costs([3_509.0, 1_229.0, 2_135.0, f64::NAN]);
    assert_eq!(m.reduced, Cost::new(2_135.0, 1_229.0));
    assert_eq!(Measured::from_costs([f64::NAN; 4]), Measured::default());
}

/// The slow phone as `PerformanceTest` stores it (`gpu=normal first,extra,reduced first,extra`):
/// the pass costs above, display at 60 Hz, power saving off, and the player's target refresh
/// 60.000004 Hz (float noise of 60).
#[test]
fn s10e_stored_result_locks_the_slider_above_saver() {
    let measured = Measured::from_costs([71_100.0, 6_500.0, 6_500.0 + 64_600.0 * 0.27, 6_500.0]);
    let stored = Conditions {
        engine_version: 285,
        power_save: false,
        refresh_hz: 60.0,
        charging: false,
    };
    let now = Conditions {
        engine_version: 285,
        power_save: false,
        refresh_hz: 60.000004,
        charging: true,
    };
    assert_eq!(limit::applies(&stored, &now), Applies::Yes);
    let best = limit::best(&limit::plan(&measured, 1.0, FILM, &S10E_LADDER));
    assert_eq!(best, Some(0));
    let max = limit::max_allowed(best, false, true);
    assert_eq!(max, 0);
    // FrameRatePopup: a move above the limit snaps back to max(current, limit); from Medium (2)
    // a drag to Max (4) ends at Medium, and the lock line names Low.
    let snap = |current: usize, progress: usize| {
        if progress > max && progress > current {
            current.max(max)
        } else {
            progress
        }
    };
    assert_eq!(snap(2, 4), 2);
    assert_eq!(snap(0, 1), 0);
    assert_eq!(snap(2, 1), 1);
    assert_eq!(limit::max_allowed(best, true, true), 4);
    // Measured at 60 Hz, compared with a 120 Hz target: not applied. The test stores the
    // target's refresh rate, the same number the popup compares.
    let at_120 = Conditions {
        refresh_hz: 120.0,
        ..now
    };
    assert_eq!(limit::applies(&stored, &at_120), Applies::Refresh);
}

#[test]
fn a_failed_test_is_not_retried_by_the_same_build() {
    // A failure that stores nothing would run the test again at every video open.
    let (engine, build) = (285, 2861);
    // Nothing stored: runs.
    assert!(limit::first_run_needed(-1, -1, -1, -1, engine, build));
    // Failed with this engine and build: not again on its own (Settings reruns it).
    assert!(!limit::first_run_needed(
        -1, -1, engine, build, engine, build
    ));
    // Failed with another build: a newer build runs it once.
    assert!(limit::first_run_needed(-1, -1, engine, 2851, engine, build));
    // Failed with an older engine version: runs.
    assert!(limit::first_run_needed(-1, -1, 284, build, engine, build));
    // A result of this engine or a cancel for it: not again, whatever failed before.
    assert!(!limit::first_run_needed(
        engine, -1, engine, 2851, engine, build
    ));
    assert!(!limit::first_run_needed(-1, engine, -1, -1, engine, build));
    // An older result with a failure of this build: not again.
    assert!(!limit::first_run_needed(
        284, -1, engine, build, engine, build
    ));
}

// Performance hint rule. Slow phone playback (Saver, Vulkan path): 42 to 47.5 ms per source
// pair at 30 fps against a 35.4 ms budget, reduced search active. Fast phone: the 1080p model
// above.

#[test]
fn perf_hint_rule_engages_on_the_s10e() {
    let interval = 1_000_000.0 / FILM;
    // 0.85 x 41708.3 us.
    assert!((limit::budget_us(FILM) - 35_452.1).abs() < 1.0);
    // Saver runs the reduced search: limited whatever the cost.
    assert!(limit::perf_hint_rule(true, None));
    assert!(limit::perf_hint_rule(true, Some((10_000.0, interval))));
    // The playback measurement at the top rung's reach: over the budget.
    for pair in [42_000.0, 47_500.0] {
        assert!(
            limit::perf_hint_rule(false, Some((pair, interval))),
            "{pair}"
        );
    }
    // The full search at the top rung (60 fps, medium): 74.4 ms.
    let top = limit::pair_us(s10e().normal.unwrap(), FILM, 60.0, 2);
    assert!(limit::perf_hint_rule(false, Some((top, interval))), "{top}");
}

#[test]
fn perf_hint_rule_stays_off_on_the_main_phone() {
    let interval = 1_000_000.0 / FILM;
    // Max (level 0) at the top rung 120 fps, both searches: inside the budget.
    for cost in [main_phone().normal.unwrap(), main_phone().reduced.unwrap()] {
        let top = limit::pair_us(cost, FILM, 120.0, 0);
        assert!(top < limit::budget_us(FILM), "{top}");
        assert!(
            !limit::perf_hint_rule(false, Some((top, interval))),
            "{top}"
        );
    }
    // The NPU engine has no cost model: never limited by cost.
    assert!(!limit::perf_hint_rule(false, None));
    // Exactly at the budget still fits (the ladder's own comparison is <=).
    assert!(!limit::perf_hint_rule(
        false,
        Some((limit::budget_us(FILM), interval))
    ));
}

#[test]
fn perf_hint_property_overrides_the_rule() {
    // Property unset: the latched rule; 0: never; 1: always; a lost surface closes it in every case.
    assert!(!limit::perf_hint_wanted(None, false, false));
    assert!(limit::perf_hint_wanted(None, true, false));
    assert!(!limit::perf_hint_wanted(Some(false), true, false));
    assert!(limit::perf_hint_wanted(Some(true), false, false));
    assert!(!limit::perf_hint_wanted(Some(true), true, true));
    assert!(!limit::perf_hint_wanted(None, true, true));
}
