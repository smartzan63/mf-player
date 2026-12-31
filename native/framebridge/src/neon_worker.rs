//! Bounded integer search for the standard 60x34 luma level. No Vulkan handles cross threads.
use std::time::Instant;
use std::{
    io,
    mem::size_of,
    sync::mpsc::{self, Receiver, SyncSender},
    thread::{self, JoinHandle},
};
type Mask = [u64; 16];
const PLANE: usize = 60 * 34 * 4;
type Pair = Box<[u8; 2 * PLANE]>;
extern "C" {
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut Mask) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const Mask) -> i32;

}
fn allowed() -> io::Result<Mask> {
    let mut mask = [0; 16];
    // SAFETY: pid 0 is the calling thread. The mask is writable and sized in bytes.
    if unsafe { sched_getaffinity(0, size_of::<Mask>(), &mut mask) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(mask)
}
fn cores(m: &Mask) -> Vec<usize> {
    (0..1024)
        .filter(|i| m[i / 64] & (1u64 << (i % 64)) != 0)
        .collect()
}
fn fastest(m: &Mask, mut capacity: impl FnMut(usize) -> Option<u32>) -> Option<Mask> {
    let mut best = 0;
    let mut result = [0; 16];
    for cpu in cores(m) {
        let cap = capacity(cpu)?;
        if cap == 0 {
            return None;
        }
        if cap > best {
            best = cap;
            result = [0; 16];
        }
        if cap == best {
            result[cpu / 64] |= 1 << (cpu % 64);
        }
    }
    (best > 0).then_some(result)
}
fn configure(selected: Mask) -> io::Result<()> {
    // SAFETY: selected is initialized and only the calling thread is affected.
    if unsafe { sched_setaffinity(0, size_of::<Mask>(), &selected) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if allowed()? != selected {
        return Err(io::Error::other("affinity readback mismatch"));
    }
    Ok(())
}
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex, OnceLock,
};
// Adjacent pairs share the first published copy of each padded plane.
type Plane = [u16; 4160];
// Winner and runner-up for both directions, including reverse-store padding.
const SCORE_WORDS: usize = 2 * 2 * 34 * 72;
type Best = Box<[u32; SCORE_WORDS]>;
struct Source {
    bytes: Box<[u8; PLANE]>,
    samples: OnceLock<Box<Plane>>,
}
impl Source {
    fn prepare(&self) -> Box<Plane> {
        let mut p = Box::new([0; 4160]);
        // SAFETY: PLANE bytes in, 4160 u16 samples out.
        unsafe { mf_prepare_plane(self.bytes.as_ptr(), p.as_mut_ptr()) };
        p
    }
    fn plane(&self) -> &Plane {
        self.samples.get_or_init(|| self.prepare())
    }
    fn speculate(&self) {
        // Publish only after preparation. A fast worker can start independently.
        if self.samples.get().is_none() {
            let _ = self.samples.set(self.prepare());
        }
    }
}
extern "C" {
    fn mf_prepare_plane(ptr: *const u8, p: *mut u16);
    fn mf_range_costs(a: *const u16, b: *const u16, best: *mut u32, first: i32, end: i32);
    fn mf_reduce_costs(dst: *mut u32, src: *const u32);
    fn mf_pack_costs(best: *const u32, out: *mut u8);
}
struct Job {
    sources: [Arc<Source>; 2],
    next: AtomicUsize,
    partial: Mutex<Option<(usize, Best)>>,
    tx: SyncSender<(Pair, Instant)>,
    cancel: Arc<AtomicBool>,
}
impl Job {
    fn execute(&self) -> usize {
        const COUNT: usize = 81;
        const CHUNK: usize = 3;
        let mut first = self.next.fetch_add(CHUNK, Ordering::Relaxed);
        if first >= COUNT {
            return 0;
        }
        let mut best = Box::new([u32::MAX; SCORE_WORDS]);
        let a = self.sources[0].plane();
        let b = self.sources[1].plane();
        let mut n = 0;
        while first < COUNT {
            if self.cancel.load(Ordering::Relaxed) {
                return n;
            }
            let end = (first + CHUNK).min(COUNT);
            // Only this thread writes this scratch field. The index allocation is
            // independent of completion order. Tie order is encoded in the score.
            // SAFETY: two padded planes, private score storage and a subset of 0..81.
            unsafe {
                mf_range_costs(
                    a.as_ptr(),
                    b.as_ptr(),
                    best.as_mut_ptr(),
                    first as i32,
                    end as i32,
                )
            };
            n += end - first;
            first = self.next.fetch_add(CHUNK, Ordering::Relaxed);
        }
        if n < COUNT {
            let mut partial = self.partial.lock().unwrap();
            let total = if let Some((prev, old)) = partial.take() {
                // SAFETY: distinct score buffers of equal length.
                unsafe { mf_reduce_costs(best.as_mut_ptr(), old.as_ptr()) };
                prev + n
            } else {
                n
            };
            if total < COUNT {
                *partial = Some((total, best));
                return n;
            }
        }
        let mut out = Box::new([0; PLANE * 2]);
        // SAFETY: both full fields fit in two PLANE-sized outputs.
        unsafe { mf_pack_costs(best.as_ptr(), out.as_mut_ptr()) };
        let _ = self.tx.try_send((out, Instant::now()));
        n
    }
}
#[derive(Clone, Copy, PartialEq, Debug, Default)]
enum Mode {
    #[default]
    Gpu,
    One,
    Two,
    Assisted,
}

const WINDOW: usize = 40;
const WARM: usize = 4;
#[derive(Clone, Copy, Debug)]
struct Score {
    mode: Mode,
    median: u64,
    tail: u64,
    misses: usize,
}

#[derive(Default)]
struct Schedule {
    mode: Mode,
    trial: Vec<Mode>,
    scores: Vec<Score>,
    samples: Vec<u64>,
    misses: usize,
    generation: u64,
    limit: Option<Score>,
}
impl Schedule {
    fn new(auto: bool, two: bool, helper: bool) -> Self {
        let mut s = Self::default();
        if !auto {
            s.mode = if two { Mode::Two } else { Mode::One };
            return s;
        }
        // pop() visits the candidates between two GPU reference windows.
        s.trial.push(Mode::Gpu);
        if helper {
            s.trial.push(Mode::Assisted);
        }
        if two {
            s.trial.push(Mode::Two);
        }
        s.trial.push(Mode::One);
        s
    }
    // Require a 2% median margin over both GPU windows, no p95 loss,
    // and at most 5% misses. These are policy margins, not energy estimates.
    fn choose(&self) -> Option<Score> {
        let mut gpu = self.scores.iter().filter(|x| x.mode == Mode::Gpu);
        let a = gpu.next()?;
        let b = gpu.next()?;
        let median = a.median.min(b.median);
        let tail = a.tail.min(b.tail);
        let eligible = self.scores.iter().filter(|x| {
            x.mode != Mode::Gpu
                && x.misses <= WINDOW / 20
                && x.median * 100 <= median * 98
                && x.tail <= tail
        });
        let solo = eligible.clone().find(|x| x.mode == Mode::One);
        // An extra runnable thread must justify itself against the solo worker too.
        eligible
            .filter(|x| {
                x.mode == Mode::One
                    || solo
                        .is_none_or(|one| x.median * 100 <= one.median * 98 && x.tail <= one.tail)
            })
            .min_by_key(|x| (x.median, x.tail))
            .copied()
    }
    fn add(&mut self, us: u64, miss: bool) {
        if self.trial.is_empty() && self.scores.is_empty() && self.limit.is_none() {
            return;
        }
        if self.samples.len() >= WARM && miss {
            self.misses += 1;
        }
        self.samples.push(us);
        if self.samples.len() < WARM + WINDOW {
            return;
        }
        let window = &mut self.samples[WARM..];
        window.sort_unstable();
        let score = Score {
            mode: self.mode,
            median: window[WINDOW / 2],
            tail: window[WINDOW * 95 / 100 - 1],
            misses: self.misses,
        };
        self.samples.clear();
        self.misses = 0;
        if let Some(selected) = self.limit {
            if score.misses <= WINDOW / 20 && score.tail <= selected.tail * 5 / 4 {
                return;
            }
            self.limit = None;
            self.mode = Mode::Gpu;
        } else {
            self.scores.push(score);
            if let Some(mode) = self.trial.pop() {
                self.mode = mode;
            } else {
                self.limit = self.choose();
                self.mode = self.limit.map_or(Mode::Gpu, |s| s.mode);
                self.scores.clear();
            }
        }
        self.generation += 1;
        crate::neural::log(&format!(
            "Motion calibration: {score:?} us, next {:?}, trials left {:?}",
            self.mode, self.trial
        ));
    }
}

struct Pending {
    id: u64,
    rx: Receiver<(Pair, Instant)>,
    cancel: Arc<AtomicBool>,
}
impl Drop for Pending {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub struct Worker {
    threads: Vec<JoinHandle<()>>,
    queues: Vec<SyncSender<Arc<Job>>>,
    helper: Option<SyncSender<Arc<Source>>>,
    last: Option<(u64, Arc<Source>)>,
    pending: Vec<Option<Pending>>,
    input: Vec<Option<(u64, u64, u64)>>,
    schedule: Schedule,
    original: Mask,
    trial_fps: Option<f64>,
    paused: bool,
    rejected: u64,
    late: u64,
    missing: u64,
    unused: u64,
    ready: u64,
    slack_us: u64,
}
type Lane<T> = (JoinHandle<()>, SyncSender<Arc<T>>);
fn spawn<T: Send + Sync + 'static>(mask: Mask, name: String, run: fn(&T)) -> io::Result<Lane<T>> {
    let (tx, rx) = mpsc::sync_channel::<Arc<T>>(2);
    let (ready, status) = mpsc::sync_channel(1);
    let h = thread::Builder::new().name(name).spawn(move || {
        let init = configure(mask);
        let ok = init.is_ok();
        if ready.send(init).is_err() || !ok {
            return;
        }
        while let Ok(item) = rx.recv() {
            run(&item);
        }
    })?;
    if let Err(e) = status
        .recv()
        .unwrap_or_else(|_| Err(io::Error::other("worker stopped")))
    {
        let _ = h.join();
        return Err(e);
    }
    Ok((h, tx))
}

impl Worker {
    pub fn start(limit: usize, slots: usize) -> io::Result<Self> {
        let before = allowed()?;
        let mask = fastest(&before, |n| {
            std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{n}/cpu_capacity"))
                .ok()?
                .trim()
                .parse()
                .ok()
        })
        .ok_or_else(|| io::Error::other("CPU capacity unknown"))?;
        let auto = limit == usize::MAX;
        let mut w = Worker::default();
        w.pending.resize_with(slots, || None);
        w.input.resize(slots, None);
        w.original = before;
        let fast = cores(&mask);
        for i in 0..fast.len().min(limit).min(2) {
            let (h, q) = spawn(mask, format!("mf-neon-{i}"), |job: &Job| {
                if !job.cancel.load(Ordering::Relaxed) {
                    job.execute();
                }
            })?;
            w.queues.push(q);
            w.threads.push(h);
        }
        let other = std::array::from_fn(|i| before[i] & !mask[i]);
        if auto && other != [0; 16] {
            match spawn(other, "mf-plane".into(), Source::speculate) {
                Ok((h, q)) => {
                    w.threads.push(h);
                    w.helper = Some(q);
                }
                Err(e) => crate::neural::log(&format!("Plane helper unavailable: {e}")),
            }
        }
        w.schedule = Schedule::new(auto, w.queues.len() > 1, w.helper.is_some());
        crate::neural::log(&format!(
            "Motion workers: auto={auto} fast={fast:?} threads={} preparation={:?}",
            w.queues.len(),
            cores(&other)
        ));
        Ok(w)
    }
    pub fn active(&self) -> bool {
        !self.paused && self.schedule.mode != Mode::Gpu
    }
    fn clear(&mut self) {
        self.last = None;
        self.input.fill(None);
        for p in &mut self.pending {
            *p = None;
        }
        self.schedule.samples.clear();
        self.schedule.misses = 0;
    }
    pub fn disable(&mut self) {
        self.clear();
        self.schedule = Schedule::default();
    }
    pub fn pause(&mut self, paused: bool) {
        self.clear();
        self.paused = paused || allowed().ok() != Some(self.original);
    }
    pub fn retarget(&mut self, source: f64, old: f64, new: f64) {
        // Never carry frames or partial timing windows across a change. A short
        // ladder retry can still resume completed trials at the same rate.
        self.clear();
        if new <= source {
            if old > source {
                self.trial_fps = Some(old);
            }
            return;
        }
        let previous = if old > source {
            Some(old)
        } else {
            self.trial_fps
        };
        self.trial_fps = Some(new);
        if previous == Some(new) {
            return;
        }
        if self.schedule.limit.is_some()
            || !self.schedule.scores.is_empty()
            || !self.schedule.trial.is_empty()
        {
            self.schedule = Schedule::new(true, self.queues.len() > 1, self.helper.is_some());
        }
    }
    pub fn queued(&mut self, frame: u64, slot: usize, us: u64) {
        self.input[slot] = Some((frame, self.schedule.generation, us));
    }
    pub fn measured(&mut self, frame: u64, slot: usize, us: u64, hit: bool) {
        if let Some((id, generation, input)) = self.input[slot].take() {
            if frame == id && generation == self.schedule.generation && !self.paused {
                let miss = self.active() && !hit;
                self.schedule.add(input + us, miss);
                if generation != self.schedule.generation {
                    self.clear();
                }
            }
        }
    }
    pub fn enqueue(&mut self, frame: u64, slot: usize, bytes: &[u8]) {
        if self.pending[slot].take().is_some() {
            self.unused += 1;
        }
        let mut raw = Box::new([0; PLANE]);
        raw.copy_from_slice(bytes);
        let next = Arc::new(Source {
            bytes: raw,
            samples: OnceLock::new(),
        });
        if self.schedule.mode == Mode::Assisted {
            if let Some(q) = &self.helper {
                let _ = q.try_send(next.clone());
            }
        }
        let Some((id, old)) = self.last.replace((frame, next.clone())) else {
            return;
        };
        if id + 1 != frame {
            return;
        }
        let (tx, rx) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Arc::new(Job {
            sources: [old, next],
            next: AtomicUsize::new(0),
            partial: Mutex::new(None),
            tx,
            cancel: cancel.clone(),
        });
        let mut sent = false;
        let n = if self.schedule.mode == Mode::Two {
            2
        } else {
            1
        };
        for q in self.queues.iter().take(n) {
            sent |= q.try_send(job.clone()).is_ok();
        }
        if sent {
            self.pending[slot] = Some(Pending {
                id: frame,
                rx,
                cancel,
            });
        } else {
            self.rejected += 1;
        }
    }
    pub fn result(&mut self, slot: usize, frame: u64) -> Option<Pair> {
        if !self.active() {
            return None;
        }
        let p = self.pending.get_mut(slot)?;
        if p.as_ref().is_none_or(|x| x.id != frame) {
            self.missing += 1;
            return None;
        }
        let p = p.take()?;
        match p.rx.try_recv() {
            Ok((out, when)) => {
                self.ready += 1;
                self.slack_us += when.elapsed().as_micros() as u64;
                Some(out)
            }
            Err(mpsc::TryRecvError::Empty) => {
                self.late += 1;
                None
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.rejected += 1;
                None
            }
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.clear();
        self.helper.take();
        self.queues.clear();
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
        crate::neural::log(&format!("Motion workers: mode={:?} ready={} late={} rejected={} missing={} unused={} mean_slack_us={}",self.schedule.mode,self.ready,self.late,self.rejected,self.missing,self.unused,self.slack_us/self.ready.max(1)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn close_runner_up_survives_worker_reduction() {
        let a = [0; 4160];
        let mut b = [0; 4160];
        let mut raw = [0; PLANE];
        // Half of this impulse is inside the patch at (20, 10). Zero
        // costs 9.00 and moving right costs 9.01, in different ranges.
        raw[4 * (10 * 60 + 18)] = 18;
        let mut first: Best = Box::new([u32::MAX; SCORE_WORDS]);
        let mut second = first.clone();
        let mut out = [0; PLANE * 2];
        // SAFETY: complete padded planes, separate score buffers and both output fields.
        unsafe {
            mf_prepare_plane(raw.as_ptr(), b.as_mut_ptr());
            mf_range_costs(a.as_ptr(), b.as_ptr(), first.as_mut_ptr(), 0, 41);
            mf_range_costs(a.as_ptr(), b.as_ptr(), second.as_mut_ptr(), 41, 81);
            mf_reduce_costs(first.as_mut_ptr(), second.as_ptr());
            mf_pack_costs(first.as_ptr(), out.as_mut_ptr());
        }
        let i = 4 * (10 * 60 + 20);
        assert_eq!(&out[i..i + 4], &[4, 4, 1, 0]);
    }

    #[test]
    fn bounded_queue_and_slot_reuse() {
        let (tx, rx) = mpsc::sync_channel(1);
        let mut w = Worker::default();
        w.queues.push(tx);
        w.pending.resize_with(2, || None);
        w.schedule = Schedule::new(false, false, false);
        let flat = [0; PLANE];
        w.enqueue(0, 0, &flat);
        w.enqueue(1, 1, &flat);

        w.enqueue(2, 0, &flat);
        assert!(w.result(0, 2).is_none());
        let first = rx.try_recv().unwrap();
        assert_eq!(first.execute(), 81);
        assert!(w.result(1, 3).is_none());
        let field = w.result(1, 1).unwrap();
        // The nearest nonzero displacement costs 9.01 on a flat plane.
        let [lo, hi] = 901u16.to_le_bytes();
        assert!(field
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [4, 4, lo, hi]));
        assert!(w.result(1, 1).is_none());
        w.enqueue(3, 1, &flat);
        let late = rx.try_recv().unwrap();
        w.enqueue(7, 1, &flat);
        assert_eq!(late.execute(), 0);
        assert!(w.result(1, 3).is_none());
        assert!(w.result(1, 7).is_none());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn calibration_and_fallback() {
        let mut s = Schedule::new(true, true, true);
        for (mode, us, misses) in [
            (Mode::Gpu, 100, 0),
            (Mode::One, 95, 0),
            (Mode::Two, 85, 3),
            (Mode::Assisted, 90, 1),
            (Mode::Gpu, 98, 0),
        ] {
            assert_eq!(s.mode, mode);
            for i in 0..WINDOW + WARM {
                s.add(us, i >= WARM && i < WARM + misses);
            }
        }
        assert_eq!(s.mode, Mode::Assisted);
        for _ in 0..WINDOW + WARM {
            s.add(115, false);
        }
        assert_eq!(s.mode, Mode::Gpu);
    }
    #[test]
    fn rejects_tail_regression_and_small_gains() {
        let mut s = Schedule::new(true, true, false);
        for (us, tail) in [(100, 100), (80, 105), (99, 99), (100, 100)] {
            for i in 0..WINDOW + WARM {
                s.add(if i >= WINDOW { tail } else { us }, false);
            }
        }
        assert_eq!(s.mode, Mode::Gpu);
    }
    #[test]
    fn marginal_partner_savings_do_not_wake_a_second_worker() {
        let mut s = Schedule::new(true, true, true);
        for us in [21578, 18386, 19463, 18340, 22038] {
            for _ in 0..WINDOW + WARM {
                s.add(us, false);
            }
        }
        assert_eq!(s.mode, Mode::One);
    }
    #[test]
    fn short_rung_retry_reuses_only_completed_windows() {
        let mut w = Worker::default();
        w.schedule = Schedule::new(true, true, true);
        w.input.resize(1, None);
        for _ in 0..WINDOW + WARM + 1 {
            w.schedule.add(100, false);
        }
        w.queued(8, 0, 50);
        w.retarget(24., 30., 24.);
        w.retarget(24., 24., 30.);
        w.measured(8, 0, 800, false);
        assert!(w.schedule.samples.is_empty());
        assert_eq!(w.schedule.scores.len(), 1);
        assert_eq!(w.schedule.mode, Mode::One);
        w.retarget(24., 30., 60.);
        assert!(w.schedule.scores.is_empty());
        assert_eq!(w.schedule.mode, Mode::Gpu);
        w.disable();
        w.retarget(24., 60., 30.);
        assert!(!w.active() && w.schedule.trial.is_empty());
    }
    #[test]
    fn late_work_is_cancelled() {
        let (tx, rx) = mpsc::sync_channel(1);
        let mut w = Worker::default();
        w.queues.push(tx);
        w.pending.resize_with(2, || None);
        w.schedule = Schedule::new(false, false, false);
        for i in 0..2 {
            w.enqueue(i, i as usize, &[0; PLANE]);
        }
        assert!(w.result(1, 1).is_none());
        assert_eq!(rx.try_recv().unwrap().execute(), 0);
        assert_eq!(w.late, 1);
    }
    #[test]
    fn mask() {
        let mut m = [0; 16];
        m[0] = 0x7f;
        assert_eq!(
            cores(&fastest(&m, |i| Some([253, 253, 253, 253, 587, 587, 1024, 1024][i])).unwrap()),
            [6]
        );
        m[0] = 0xff;
        assert_eq!(
            cores(&fastest(&m, |i| Some(if i >= 6 { 1024 } else { 253 })).unwrap()),
            [6, 7]
        );
        assert!(fastest(&m, |_| None).is_none());
        assert!(fastest(&[0; 16], |_| Some(1)).is_none());
    }
}
