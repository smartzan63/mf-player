//! ADPF performance hint: tells Android that the thread rendering a cost-limited
//! stream must finish each source pair within the ladder's budget. The NDK API
//! (API 33) is loaded with dlopen, so older systems only lose the hint.
//! `debug.smooth.perf_hint=1` forces the session on, `=0` keeps it off.

use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use smooth_timeline::limit;

use crate::neural;

/// `adb shell setprop debug.smooth.perf_hint 0|1`; anything else: the rule.
const PROPERTY: &CStr = c"debug.smooth.perf_hint";

type GetManager = unsafe extern "C" fn() -> *mut c_void;
type CreateSession = unsafe extern "C" fn(*mut c_void, *const i32, usize, i64) -> *mut c_void;
type ReportActual = unsafe extern "C" fn(*mut c_void, i64) -> i32;
type CloseSession = unsafe extern "C" fn(*mut c_void);

struct Api {
    manager: *mut c_void,
    create: CreateSession,
    report: ReportActual,
    close: CloseSession,
}

// SAFETY: the manager is a process-wide singleton the NDK hands out to any thread.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

extern "C" {
    fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    fn gettid() -> i32;
}

/// The API, or why it is missing; loaded once per process.
fn api() -> &'static Result<Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: plain dynamic loading; signatures follow the NDK header (API 33).
        unsafe {
            let lib = dlopen(c"libandroid.so".as_ptr(), 2);
            if lib.is_null() {
                return Err("dlopen(libandroid.so) failed".into());
            }
            let sym = |name: &CStr| {
                let p = dlsym(lib, name.as_ptr());
                if p.is_null() {
                    Err(format!(
                        "libandroid lacks {} (API < 33)",
                        name.to_string_lossy()
                    ))
                } else {
                    Ok(p)
                }
            };
            let get_manager = std::mem::transmute::<*mut c_void, GetManager>(sym(
                c"APerformanceHint_getManager",
            )?);
            let create = std::mem::transmute::<*mut c_void, CreateSession>(sym(
                c"APerformanceHint_createSession",
            )?);
            let report = std::mem::transmute::<*mut c_void, ReportActual>(sym(
                c"APerformanceHint_reportActualWorkDuration",
            )?);
            let close = std::mem::transmute::<*mut c_void, CloseSession>(sym(
                c"APerformanceHint_closeSession",
            )?);
            let manager = get_manager();
            if manager.is_null() {
                return Err("APerformanceHint_getManager returned null".into());
            }
            Ok(Api {
                manager,
                create,
                report,
                close,
            })
        }
    })
}

/// Logs `line` the first time any engine of this process fails to get a session.
fn log_unavailable_once(line: &str) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        neural::log(line);
    }
}

/// [`PROPERTY`]: `Some(false)` for `0`, `Some(true)` for `1`, `None` otherwise (and off Android).
fn property() -> Option<bool> {
    #[cfg(target_os = "android")]
    {
        extern "C" {
            fn __system_property_get(
                name: *const std::ffi::c_char,
                value: *mut std::ffi::c_char,
            ) -> std::ffi::c_int;
        }
        // PROP_VALUE_MAX is 92 bytes including the NUL.
        let mut value = [0 as std::ffi::c_char; 92];
        // SAFETY: NUL-terminated name, buffer of PROP_VALUE_MAX bytes.
        let n = unsafe { __system_property_get(PROPERTY.as_ptr(), value.as_mut_ptr()) };
        // c_char is i8 on x86 and u8 on ARM, so the cast is needed on some ABIs.
        #[allow(clippy::unnecessary_cast)]
        let first = value[0] as u8;
        match (n, first) {
            (1, b'0') => Some(false),
            (1, b'1') => Some(true),
            _ => None,
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = PROPERTY;
        None
    }
}

/// Reported pairs since the last window line.
#[derive(Default)]
struct Window {
    pairs: u32,
    sum_ns: i64,
    max_ns: i64,
    over: u32,
    errors: u32,
}

pub struct Hint {
    force: Option<bool>,
    /// The ladder evaluated the rule at least once (only playback engines have a ladder).
    evaluated: bool,
    latched: bool,
    paused: bool,
    /// Session creation failed or the API is missing: off for this engine.
    unavailable: bool,
    session: *mut c_void,
    tid: i32,
    target_ns: i64,
    /// The source pair being accumulated (its base frame) and its cost so far.
    pair: Option<(u64, i64)>,
    window: Window,
    total_pairs: u64,
    opened: u32,
}

impl Hint {
    /// Reads the property; `source_fps` gives the budget (`limit::budget_us`), the session's target.
    pub fn new(source_fps: f64) -> Self {
        let force = property();
        let target_ns = (limit::budget_us(source_fps) * 1000.0).round() as i64;
        neural::log(&format!(
            "Performance hint (ADPF): {}; target {:.1} ms per source pair",
            match force {
                Some(false) => "off (debug.smooth.perf_hint=0)",
                Some(true) => "forced on at the first ladder evaluation (debug.smooth.perf_hint=1)",
                None => "off until the ladder finds the stream cost-limited",
            },
            target_ns as f64 / 1e6
        ));
        Hint {
            force,
            evaluated: false,
            latched: false,
            paused: false,
            unavailable: false,
            session: std::ptr::null_mut(),
            tid: 0,
            target_ns,
            pair: None,
            window: Window::default(),
            total_pairs: 0,
            opened: 0,
        }
    }

    /// The ladder's rule: the first `limited` latches it for this engine. Runs on the render thread.
    pub fn rule(&mut self, limited: bool, reason: &str) {
        if limited && !self.latched {
            self.latched = true;
            neural::log(&format!("Performance hint rule met: {reason}"));
        }
        self.evaluated = true;
        self.apply();
    }

    /// A lost (`true`) or new (`false`) surface on the Vulkan frame path.
    pub fn pause(&mut self, paused: bool) {
        if self.paused != paused {
            self.paused = paused;
            self.apply();
        }
    }

    /// Opens or closes the session as [`limit::perf_hint_wanted`] says, on the calling thread.
    fn apply(&mut self) {
        // Force on waits for the first ladder evaluation: engines without a ladder never open one.
        let wanted = self.evaluated
            && limit::perf_hint_wanted(self.force, self.latched, self.paused)
            && !self.unavailable;
        if wanted && self.session.is_null() {
            self.open();
        } else if !wanted && !self.session.is_null() {
            self.close(if self.paused {
                "surface lost"
            } else {
                "no longer wanted"
            });
        }
    }

    fn open(&mut self) {
        let api = match api() {
            Ok(api) => api,
            Err(e) => {
                self.unavailable = true;
                log_unavailable_once(&format!(
                    "Performance hint unavailable: {e}; carrying on without it"
                ));
                return;
            }
        };
        // SAFETY: gettid has no preconditions.
        let tid = unsafe { gettid() };
        // SAFETY: valid manager, one tid of this process, positive target.
        let session = unsafe { (api.create)(api.manager, &tid, 1, self.target_ns) };
        if session.is_null() {
            self.unavailable = true;
            log_unavailable_once(&format!("Performance hint unavailable: APerformanceHint_createSession returned null (tid {tid}); carrying on without it"));
            return;
        }
        self.session = session;
        self.tid = tid;
        self.opened += 1;
        self.pair = None;
        neural::log(&format!(
            "Performance hint session open: tid {tid}, target {:.1} ms per source pair",
            self.target_ns as f64 / 1e6
        ));
    }

    fn close(&mut self, why: &str) {
        if self.session.is_null() {
            return;
        }
        if let Ok(api) = api() {
            // SAFETY: a live session of this API, closed once.
            unsafe { (api.close)(self.session) };
        }
        self.session = std::ptr::null_mut();
        self.pair = None;
        neural::log(&format!(
            "Performance hint session closed ({why}): tid {}, {} source pairs reported",
            self.tid, self.total_pairs
        ));
    }

    /// An output of the pair starting at source `base` is about to be produced: a new base first
    /// reports the finished pair's summed cost as the actual work duration.
    pub fn begin_output(&mut self, base: u64) {
        if self.session.is_null() || self.pair.is_some_and(|(b, _)| b == base) {
            return;
        }
        if let Some((_, sum)) = self.pair.take() {
            self.report(sum);
        }
        self.pair = Some((base, 0));
    }

    /// The cost of that output (`VulkanEngine::add_cost`), added to its pair.
    pub fn output(&mut self, cost: Duration) {
        if let (false, Some((_, sum))) = (self.session.is_null(), self.pair.as_mut()) {
            *sum = sum.saturating_add(i64::try_from(cost.as_nanos()).unwrap_or(i64::MAX));
        }
    }

    fn report(&mut self, ns: i64) {
        if ns <= 0 {
            return;
        }
        // SAFETY: gettid has no preconditions.
        let tid = unsafe { gettid() };
        if tid != self.tid {
            // The session's thread list must name the worker: reopen it on this thread.
            self.close("render thread changed");
            self.open();
            if self.session.is_null() {
                return;
            }
        }
        let Ok(api) = api() else { return };
        // SAFETY: a live session; positive duration.
        let rc = unsafe { (api.report)(self.session, ns) };
        let w = &mut self.window;
        w.pairs += 1;
        w.sum_ns += ns;
        w.max_ns = w.max_ns.max(ns);
        w.over += u32::from(ns > self.target_ns);
        w.errors += u32::from(rc != 0);
        self.total_pairs += 1;
    }

    /// `perf_hint window second=N ...` with the pairs reported since the last
    /// line, or None while no session is open and nothing was reported.
    pub fn window_line(&mut self, second: u64) -> Option<String> {
        let w = std::mem::take(&mut self.window);
        if self.session.is_null() && w.pairs == 0 {
            return None;
        }
        let mean_ms = if w.pairs > 0 {
            w.sum_ns as f64 / f64::from(w.pairs) / 1e6
        } else {
            f64::NAN
        };
        Some(format!(
            "perf_hint window second={second} session={} target_ms={:.1} pairs={} actual_ms mean={mean_ms:.1} max={:.1} over={} errors={}",
            if self.session.is_null() { "closed" } else { "open" },
            self.target_ns as f64 / 1e6,
            w.pairs,
            w.max_ns as f64 / 1e6,
            w.over,
            w.errors
        ))
    }
}

impl Drop for Hint {
    fn drop(&mut self) {
        self.close("engine ended");
        neural::log(&format!(
            "Performance hint at engine end: rule {}, property {}, sessions opened {}, source pairs reported {}",
            if self.latched { "met" } else { "never met" },
            match self.force {
                Some(true) => "1",
                Some(false) => "0",
                None => "unset",
            },
            self.opened,
            self.total_pairs
        ));
    }
}
