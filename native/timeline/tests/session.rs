//! The session glue (Media3 processor contract around the program) against a
//! fake GPU: a simulated Media3 caller registers frames while it may,
//! delivers them, and renders every available output once, in order.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::*;
use smooth_timeline::session::{Backend, Notice, Session, DROP_OUTPUT_FRAME, MAX_IMAGES};

#[derive(Default)]
struct Fake {
    notices: Vec<Notice>,
    /// Live inputs (held by the session) and every release.
    live: BTreeSet<u64>,
    released: Vec<u64>,
    images: BTreeMap<usize, (i32, i32)>,
    next_image: usize,
    /// What each image shows: Some(input id) or the engine output index (as -1 - k).
    content: BTreeMap<usize, i64>,
    presents: Vec<(usize, i64, i64)>,
    engine: Option<(f64, f64)>,
    queued: Vec<i64>,
    ended: bool,
    engines: usize,
    fail_convert: bool,
}

impl Backend for Fake {
    fn create_engine(
        &mut self,
        _w: i32,
        _h: i32,
        source: f64,
        target: f64,
        _level: i32,
    ) -> Result<(), String> {
        self.engine = Some((source, target));
        self.queued.clear();
        self.ended = false;
        self.engines += 1;
        Ok(())
    }
    fn end_engine(&mut self) {
        self.ended = true;
    }
    fn destroy_engine(&mut self) {
        self.engine = None;
    }
    fn queue(&mut self, input: u64, pts_us: i64) -> Result<(), String> {
        assert!(
            self.live.contains(&input),
            "queued input {input} is not held"
        );
        assert!(self.engine.is_some());
        self.queued.push(pts_us);
        Ok(())
    }
    fn render(&mut self, index: i32, image: usize) -> Result<bool, String> {
        let (source, target) = self.engine.expect("engine");
        let pos = index as f64 * source / target;
        let need = if (pos - pos.round()).abs() <= 1e-6 {
            pos.round()
        } else {
            pos.floor() + 1.0
        } as usize;
        let ready =
            need < self.queued.len() || (self.ended && (pos.floor() as usize) < self.queued.len());
        if ready {
            assert!(self.images.contains_key(&image));
            self.content.insert(image, -1 - i64::from(index));
        }
        Ok(ready)
    }
    fn retarget(&mut self, _fps: f64, _index: i32) -> Result<f64, String> {
        Ok(f64::NAN)
    }
    fn create_image(&mut self, w: i32, h: i32) -> Result<usize, String> {
        self.next_image += 1;
        self.images.insert(self.next_image, (w, h));
        Ok(self.next_image)
    }
    fn destroy_image(&mut self, image: usize) {
        assert!(self.images.remove(&image).is_some());
    }
    fn convert(&mut self, input: u64, image: usize) -> Result<(), String> {
        assert!(
            self.live.contains(&input),
            "converted input {input} is not held"
        );
        if self.fail_convert {
            return Err("conversion failed".into());
        }
        self.content.insert(image, input as i64);
        Ok(())
    }
    fn release_input(&mut self, input: u64) {
        assert!(
            self.live.remove(&input),
            "input {input} released twice or never held"
        );
        self.released.push(input);
    }
    fn present(&mut self, image: usize, desired_ns: i64) -> Result<(), String> {
        self.presents
            .push((image, desired_ns, self.content[&image]));
        Ok(())
    }
    fn notify(&mut self, notice: Notice) {
        self.notices.push(notice);
    }
}

/// Simulated Media3: delivers `pts` frame by frame as admission allows and
/// renders each available output right away (or holds `hold` of them).
struct Caller {
    s: Session<Fake>,
    next_id: u64,
    rendered: usize,
    max_held_seen: usize,
}

impl Caller {
    fn new(target_fps: f64) -> Self {
        let mut s = Session::new(config(target_fps), Fake::default());
        s.register_stream(W, H, 23.976, 0);
        Caller {
            s,
            next_id: 0,
            rendered: 0,
            max_held_seen: 0,
        }
    }
    fn deliver(&mut self, pts_us: i64) -> bool {
        if !self.s.register_frame() {
            return false;
        }
        assert!(self.s.pending_frames() >= 1);
        self.next_id += 1;
        self.s.backend_mut().live.insert(self.next_id);
        self.s.input(self.next_id, pts_us, W, H, 0);
        self.max_held_seen = self.max_held_seen.max(self.s.held_inputs());
        true
    }
    fn render_all(&mut self) {
        while self.s.available_outputs() > 0 {
            assert!(self.s.render_output(1_000 + self.rendered as i64, 0));
            self.rendered += 1;
        }
    }
    /// Feeds every frame, rendering as it goes; panics on a stall.
    fn play(&mut self, pts: &[i64]) {
        for &p in pts {
            let mut tries = 0;
            while !self.deliver(p) {
                self.render_all();
                tries += 1;
                assert!(tries < 3, "admission stalled at {p} with nothing to render");
            }
            self.render_all();
        }
    }
    fn outputs(&self) -> Vec<i64> {
        self.s
            .backend()
            .notices
            .iter()
            .filter_map(|n| {
                if let Notice::OutputAvailable(p) = n {
                    Some(*p)
                } else {
                    None
                }
            })
            .collect()
    }
    /// Ended once, after the last announced output (later status notices are fine).
    fn ended_after_outputs(&self) -> bool {
        let n = &self.s.backend().notices;
        let ended: Vec<usize> = (0..n.len()).filter(|&i| n[i] == Notice::Ended).collect();
        let last_out = n
            .iter()
            .rposition(|x| matches!(x, Notice::OutputAvailable(_)));
        ended.len() == 1 && last_out.is_none_or(|o| o < ended[0])
    }
    fn count(&self, pred: impl Fn(&Notice) -> bool) -> usize {
        self.s.backend().notices.iter().filter(|n| pred(n)).count()
    }
}

fn cfr24(n: i64) -> Vec<i64> {
    (0..n).map(|k| cfr(k, 24000, 1001)).collect()
}

#[test]
fn film_to_60_plays_to_the_end_with_every_input_returned_once() {
    let pts = read_pts("steady-pts-us.txt");
    let mut c = Caller::new(60.0);
    c.play(&pts);
    c.s.end_of_input(0);
    c.render_all();
    let out = c.outputs();
    assert!(
        out.windows(2).all(|w| w[0] < w[1]),
        "output PTS strictly increasing"
    );
    assert_eq!(
        *out.last().unwrap(),
        *pts.last().unwrap(),
        "the last input PTS is the last output"
    );
    assert!(c.ended_after_outputs());
    assert_eq!(
        c.rendered,
        out.len(),
        "one renderOutputFrame per available output"
    );
    assert_eq!(c.s.backend().presents.len(), out.len());
    assert_eq!(c.s.held_inputs(), 0);
    assert!(c.s.backend().live.is_empty());
    assert_eq!(c.s.backend().released.len(), pts.len());
    assert_eq!(c.s.backend().engines, 1);
    assert!(
        c.max_held_seen + 1 < MAX_IMAGES,
        "held {} of {MAX_IMAGES}",
        c.max_held_seen
    );
    // About 60/23.976 outputs per input.
    assert!(
        out.len() as f64 > pts.len() as f64 * 2.4,
        "{} outputs for {} inputs",
        out.len(),
        pts.len()
    );
    assert!(
        c.s.output_images() <= 5,
        "{} output images",
        c.s.output_images()
    );
}

#[test]
fn output_size_and_rate_are_reported_at_registration() {
    let c = Caller::new(60.0);
    let n = &c.s.backend().notices;
    assert!(n.contains(&Notice::OutputSize(W, H)));
    assert!(n.contains(&Notice::OutputFrameRate(23.976)));
}

#[test]
fn held_outputs_stop_admission_and_rendering_resumes_it() {
    let pts = cfr24(60);
    let mut c = Caller::new(60.0);
    let mut delivered = 0;
    while delivered < pts.len() && c.deliver(pts[delivered]) {
        delivered += 1;
        assert!(c.s.held_inputs() + (c.s.pending_frames() as usize) < MAX_IMAGES);
    }
    assert!(delivered < pts.len(), "admission never closed");
    let held = c.s.available_outputs();
    assert!(
        held > 0 && held <= 4,
        "{held} outputs available while Media3 holds them"
    );
    assert!(!c.s.register_frame(), "still closed without a render");
    c.render_all();
    c.play(&pts[delivered..]);
    c.s.end_of_input(0);
    c.render_all();
    assert_eq!(c.count(|n| *n == Notice::Ended), 1);
    assert!(c.s.backend().live.is_empty());
}

#[test]
fn flush_drops_available_outputs_and_inputs_then_playback_restarts() {
    let pts = cfr24(40);
    let mut c = Caller::new(60.0);
    for &p in &pts[..20] {
        if !c.deliver(p) {
            break;
        }
    }
    assert!(c.s.available_outputs() > 0);
    let before = c.outputs().len();
    c.s.flush();
    assert_eq!(c.s.available_outputs(), 0);
    assert_eq!(c.s.pending_frames(), 0);
    assert_eq!(c.s.held_inputs(), 0);
    assert!(c.s.backend().live.is_empty());
    assert!(c.s.backend().engine.is_none(), "engine destroyed on flush");
    assert_eq!(
        c.outputs().len(),
        before,
        "no output announced by the flush"
    );
    assert!(!c.s.render_output(5, 0), "nothing left to render");
    // Seek target: later timestamps play from detection again.
    let later: Vec<i64> = pts[20..].iter().map(|p| p + 10_000_000).collect();
    c.play(&later);
    c.s.end_of_input(0);
    c.render_all();
    assert_eq!(c.count(|n| *n == Notice::Ended), 1);
    assert_eq!(c.s.backend().engines, 2);
    assert!(c.outputs()[before..].iter().all(|&p| p >= later[0]));
}

#[test]
fn source_at_target_rate_bypasses_with_every_frame_unchanged() {
    let pts: Vec<i64> = (0..30).map(|k| cfr(k, 60, 1)).collect();
    let mut c = Caller::new(60.0);
    c.play(&pts);
    c.s.end_of_input(0);
    c.render_all();
    assert_eq!(c.outputs(), pts);
    assert_eq!(c.s.backend().engines, 0);
    let shown: Vec<i64> = c.s.backend().presents.iter().map(|p| p.2).collect();
    assert_eq!(
        shown,
        (1..=30).collect::<Vec<i64>>(),
        "each input shown once, in order"
    );
    assert!(c.count(|n| matches!(n, Notice::Status { bypassed: true, .. })) >= 1);
    assert_eq!(c.count(|n| *n == Notice::Ended), 1);
}

#[test]
fn dropped_outputs_are_released_without_a_present() {
    let pts = cfr24(30);
    let mut c = Caller::new(60.0);
    for &p in &pts {
        while !c.deliver(p) {
            assert!(c.s.available_outputs() > 0);
            while c.s.available_outputs() > 0 {
                assert!(c.s.render_output(DROP_OUTPUT_FRAME, 0));
            }
        }
    }
    assert!(c.s.backend().presents.is_empty());
    assert!(!c.outputs().is_empty());
}

#[test]
fn render_time_is_the_desired_present_time() {
    let pts = cfr24(12);
    let mut c = Caller::new(60.0);
    c.play(&pts);
    let p = &c.s.backend().presents;
    assert!(!p.is_empty());
    assert!(p.iter().enumerate().all(|(i, x)| x.1 == 1_000 + i as i64));
}

#[test]
fn last_input_off_the_output_clock_is_shown_at_its_pts() {
    // 23.976 -> 60: frame 13 sits at 542.208 ms, between outputs 32 (533.333) and 33 (550).
    let pts = cfr24(14);
    let mut c = Caller::new(60.0);
    c.play(&pts);
    c.s.end_of_input(0);
    c.render_all();
    let out = c.outputs();
    assert_eq!(out[out.len() - 2], cfr(32, 60, 1));
    assert_eq!(*out.last().unwrap(), pts[13]);
    let last = c.s.backend().presents.last().unwrap();
    assert_eq!(last.2, 14, "the tail shows the last input itself");
    assert!(c.ended_after_outputs());
    assert!(c.s.backend().live.is_empty());
}

#[test]
fn a_conversion_failure_reports_one_error_and_returns_every_input() {
    let pts: Vec<i64> = (0..10).map(|k| cfr(k, 60, 1)).collect();
    let mut c = Caller::new(60.0);
    c.s.backend_mut().fail_convert = true;
    for &p in &pts {
        c.deliver(p);
    }
    assert_eq!(c.count(|n| matches!(n, Notice::Error { .. })), 1);
    assert_eq!(c.count(|n| matches!(n, Notice::Status { text, bypassed: true } if text.starts_with("Interpolation error: "))), 1);
    assert!(c.s.backend().live.is_empty());
    assert!(!c.s.register_frame(), "no input accepted after the error");
    assert!(c.outputs().is_empty(), "no broken frame announced");
}

#[test]
fn release_returns_inputs_and_destroys_images_and_engine() {
    let pts = cfr24(10);
    let mut c = Caller::new(60.0);
    for &p in &pts {
        if !c.deliver(p) {
            break;
        }
    }
    c.s.release();
    assert!(c.s.backend().live.is_empty());
    assert!(c.s.backend().images.is_empty());
    assert!(c.s.backend().engine.is_none());
}
