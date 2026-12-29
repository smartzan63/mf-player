//! MF Player QNN HTP context/session wrapper.
//!
//! Safe ownership layer over the shim ABI declared in `qnn_session.h`. Rust
//! never sees Qualcomm structures or function tables: only the shim's own
//! `#[repr(C)]` descriptors below, whose sizes are const-asserted against the
//! `QNN_SESSION_*_SIZE` constants in the header.
//!
//! Every FFI call is serialised through one process-wide mutex, so a
//! background capability probe and a GL-thread session never touch vendor
//! state concurrently. `Session` holds a raw pointer and is therefore neither
//! `Send` nor `Sync`; use it on the thread that created it.
//!
//! Linking: the parent build must compile `qnn_session.c` against the QNN SDK
//! headers and link it (plus `libdl`) into this crate's native library. No
//! `#[link]` attribute is emitted here.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt::Write as _;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};
use std::sync::{Mutex, MutexGuard};

/// Environment variable read by [`SessionOptions::from_env`]:
/// `basic` or `detailed` enables per-execute HTP profiling.
pub const PROFILE_ENV: &str = "SMOOTH_PLAYER_QNN_PROFILE";

/// Environment variable read by [`SessionOptions::from_env`]: `max`,
/// `balanced`, `low_balanced` or `off` (see [`PowerProfile`]). Unset selects
/// the default, [`PowerProfile::Maximum`]; any other value is an error.
pub const POWER_ENV: &str = "SMOOTH_NPU_POWER";

static QNN_LOCK: Mutex<()> = Mutex::new(());

fn vendor_lock() -> MutexGuard<'static, ()> {
    // The guarded data is `()`, so a poisoned lock carries no broken state.
    QNN_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    pub const ABI_VERSION: u32 = 1;
    pub const MAX_TENSORS: usize = 16;
    pub const MAX_RANK: usize = 8;
    pub const MAX_NAME: usize = 128;
    pub const ERROR_CAPACITY: usize = 1024;

    pub const E_ARGUMENT: c_int = -1;
    pub const E_LOADER: c_int = -2;
    pub const E_PROVIDER: c_int = -3;
    pub const E_BINARY: c_int = -4;
    pub const E_METADATA: c_int = -5;
    pub const E_QNN: c_int = -6;
    pub const E_POISONED: c_int = -7;
    pub const E_BUFFER: c_int = -8;
    pub const E_PROFILE: c_int = -9;
    pub const E_ALLOC: c_int = -10;

    pub const DTYPE_FLOAT16: u32 = 1;
    pub const DTYPE_FLOAT32: u32 = 2;

    pub const FLAG_KEEP_ENVIRONMENT: u32 = 0x1;
    pub const FLAG_VENDOR_LOG: u32 = 0x2;
    // Power profile flags: mutually exclusive (the shim rejects >1).
    pub const FLAG_HIGH_PERFORMANCE: u32 = 0x4;
    pub const FLAG_POWER_BALANCED: u32 = 0x8;
    pub const FLAG_POWER_LOW_BALANCED: u32 = 0x10;

    pub const HAS_HOST_RPC_US: u32 = 0x01;
    pub const HAS_HTP_RPC_US: u32 = 0x02;
    pub const HAS_ACCEL_US: u32 = 0x04;
    pub const HAS_ACCEL_CYCLES: u32 = 0x08;
    pub const HAS_EXECUTE_US: u32 = 0x10;
    pub const HAS_HVX_THREADS: u32 = 0x20;

    #[repr(C)]
    pub struct RawSession {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct Options {
        pub abi_version: u32,
        pub profile_level: u32,
        pub flags: u32,
        pub reserved: u32,
        pub max_binary_bytes: u64,
    }

    #[repr(C)]
    pub struct TensorDesc {
        pub name: [c_char; MAX_NAME],
        pub dtype: u32,
        pub rank: u32,
        pub dims: [u32; MAX_RANK],
        pub byte_size: u64,
    }

    #[repr(C)]
    pub struct Info {
        pub abi_version: u32,
        pub provider_backend_id: u32,
        pub provider_core: [u32; 3],
        pub provider_backend: [u32; 3],
        pub system_api: [u32; 3],
        pub metadata_api: u32,
        pub binary_info_version: u32,
        pub graph_info_version: u32,
        pub binary_backend_id: u32,
        pub binary_core: [u32; 3],
        pub binary_backend: [u32; 3],
        pub num_inputs: u32,
        pub num_outputs: u32,
        pub profile_level: u32,
        pub num_updateable_tensors: u32,
        pub reserved: u32,
        pub provider_name: [c_char; 64],
        pub backend_build_id: [c_char; 128],
        pub binary_build_id: [c_char; 128],
        pub soc_version: [c_char; 64],
        pub graph_name: [c_char; MAX_NAME],
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct Profile {
        pub events_read: u32,
        pub present_flags: u32,
        pub event_count: u32,
        pub node_event_count: u32,
        pub positive_node_event_count: u32,
        pub hvx_threads: u32,
        pub wall_ns: u64,
        pub execute_count: u64,
        pub host_rpc_us: u64,
        pub htp_rpc_us: u64,
        pub accel_us: u64,
        pub accel_cycles: u64,
        pub execute_us: u64,
    }

    const _: () = assert!(std::mem::size_of::<Options>() == 24);
    const _: () = assert!(std::mem::size_of::<TensorDesc>() == 176);
    const _: () = assert!(std::mem::size_of::<Info>() == 616);
    const _: () = assert!(std::mem::size_of::<Profile>() == 80);

    unsafe extern "C" {
        pub fn qnn_session_abi_version() -> u32;
        pub fn qnn_session_open(
            runtime_directory: *const c_char,
            binary_path: *const c_char,
            options: *const Options,
            out_session: *mut *mut RawSession,
            err: *mut c_char,
            err_capacity: usize,
        ) -> c_int;
        pub fn qnn_session_get_info(session: *const RawSession, out: *mut Info) -> c_int;
        pub fn qnn_session_get_tensor(
            session: *const RawSession,
            is_output: u32,
            index: u32,
            out: *mut TensorDesc,
        ) -> c_int;
        pub fn qnn_session_execute(
            session: *mut RawSession,
            inputs: *const *const c_void,
            input_sizes: *const u64,
            input_count: u32,
            outputs: *const *mut c_void,
            output_sizes: *const u64,
            output_count: u32,
            err: *mut c_char,
            err_capacity: usize,
        ) -> c_int;
        pub fn qnn_session_register(
            session: *mut RawSession,
            is_output: u32,
            index: u32,
            fd: i32,
            total: u64,
            offset: u64,
            out_id: *mut u32,
            err: *mut c_char,
            err_capacity: usize,
        ) -> c_int;
        pub fn qnn_session_deregister_all(
            session: *mut RawSession,
            err: *mut c_char,
            err_capacity: usize,
        ) -> c_int;
        pub fn qnn_session_execute_registered(
            session: *mut RawSession,
            input_ids: *const u32,
            input_count: u32,
            output_ids: *const u32,
            output_count: u32,
            err: *mut c_char,
            err_capacity: usize,
        ) -> c_int;
        pub fn qnn_session_last_profile(session: *const RawSession, out: *mut Profile) -> c_int;
        pub fn qnn_session_is_poisoned(session: *const RawSession) -> c_int;
        pub fn qnn_session_close(
            session: *mut RawSession,
            err: *mut c_char,
            err_capacity: usize,
        ) -> c_int;
    }
}

fn rc_name(rc: c_int) -> &'static str {
    match rc {
        ffi::E_ARGUMENT => "argument",
        ffi::E_LOADER => "loader",
        ffi::E_PROVIDER => "provider",
        ffi::E_BINARY => "binary",
        ffi::E_METADATA => "metadata",
        ffi::E_QNN => "qnn",
        ffi::E_POISONED => "poisoned",
        ffi::E_BUFFER => "buffer",
        ffi::E_PROFILE => "profile",
        ffi::E_ALLOC => "alloc",
        _ => "unknown",
    }
}

fn bytes_of(chars: &[c_char]) -> &[u8] {
    // SAFETY: c_char and u8 have identical size and alignment.
    unsafe { std::slice::from_raw_parts(chars.as_ptr().cast::<u8>(), chars.len()) }
}

/// Lossy text for diagnostic fields; stops at the first NUL or the bound.
fn lossy_text(chars: &[c_char]) -> String {
    let bytes = bytes_of(chars);
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Strict text for identifiers: must be NUL-terminated within the bound.
fn strict_text(chars: &[c_char], what: &str) -> Result<String, String> {
    let bytes = bytes_of(chars);
    let end = bytes
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("{what}: not NUL-terminated within {} bytes", bytes.len()))?;
    String::from_utf8(bytes[..end].to_vec()).map_err(|_| format!("{what}: not UTF-8"))
}

fn error_text(buffer: &[c_char], stage: &str, rc: c_int) -> String {
    let detail = lossy_text(buffer);
    format!("qnn {stage} failed rc={rc} ({}): {detail}", rc_name(rc))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    Float16,
    Float32,
}

impl DataType {
    pub fn element_size(self) -> usize {
        match self {
            DataType::Float16 => 2,
            DataType::Float32 => 4,
        }
    }
}

/// Immutable application I/O tensor descriptor copied from the binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    name: String,
    dims: Vec<u32>,
    data_type: DataType,
    byte_size: usize,
}

impl TensorInfo {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn dims(&self) -> &[u32] {
        &self.dims
    }
    pub fn data_type(&self) -> DataType {
        self.data_type
    }
    pub fn byte_size(&self) -> usize {
        self.byte_size
    }

    fn from_raw(raw: &ffi::TensorDesc, role: &str, index: usize) -> Result<Self, String> {
        let what = format!("{role}[{index}]");
        let name = strict_text(&raw.name, &what)?;
        let data_type = match raw.dtype {
            ffi::DTYPE_FLOAT16 => DataType::Float16,
            ffi::DTYPE_FLOAT32 => DataType::Float32,
            other => return Err(format!("{what} {name}: unknown dtype {other}")),
        };
        let rank = raw.rank as usize;
        if rank == 0 || rank > ffi::MAX_RANK {
            return Err(format!("{what} {name}: rank {rank} out of range"));
        }
        let dims = raw.dims[..rank].to_vec();
        let mut elements: u64 = 1;
        for &d in &dims {
            if d == 0 {
                return Err(format!("{what} {name}: zero dimension in {dims:?}"));
            }
            elements = elements
                .checked_mul(u64::from(d))
                .ok_or_else(|| format!("{what} {name}: element count overflow"))?;
        }
        let expected = elements
            .checked_mul(data_type.element_size() as u64)
            .ok_or_else(|| format!("{what} {name}: byte size overflow"))?;
        if expected != raw.byte_size || expected > u64::from(u32::MAX) {
            return Err(format!(
                "{what} {name}: byte size {} disagrees with dims {dims:?} ({expected})",
                raw.byte_size
            ));
        }
        let byte_size = usize::try_from(expected)
            .map_err(|_| format!("{what} {name}: byte size does not fit usize"))?;
        Ok(TensorInfo {
            name,
            dims,
            data_type,
            byte_size,
        })
    }

    fn shape_text(&self) -> String {
        let kind = match self.data_type {
            DataType::Float16 => "f16",
            DataType::Float32 => "f32",
        };
        format!("{}:{kind}{:?}", self.name, self.dims)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profiling {
    #[default]
    Off,
    Basic,
    Detailed,
}

/// Scoped HTP DCVS_V3 vote on the enumerated on-chip NSP core, created after
/// the device and destroyed before device teardown. The values are requests
/// to the HTP DCVS (logged by the shim as `requested_dcvs_v3`); nothing here
/// measures clocks or power. All voting profiles keep PERFORMANCE_MODE, leave
/// sleep enabled and configure no RPC polling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PowerProfile {
    /// Highest vote: DCVS off, bus/core corners MAX, sleep latency 40 us.
    /// TODO: choose the production default from power measurements; until then
    /// the highest vote stays the default.
    #[default]
    Maximum,
    /// DCVS on, bus/core corners NOM_PLUS, sleep latency 1000 us.
    Balanced,
    /// DCVS on, bus/core corners NOM, sleep latency 1000 us.
    LowBalanced,
    /// No power config id and no vote (`SMOOTH_NPU_POWER=off`).
    Unspecified,
}

impl PowerProfile {
    /// Parses a [`POWER_ENV`] value.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "max" => Ok(PowerProfile::Maximum),
            "balanced" => Ok(PowerProfile::Balanced),
            "low_balanced" => Ok(PowerProfile::LowBalanced),
            "off" => Ok(PowerProfile::Unspecified),
            other => Err(format!(
                "{POWER_ENV}={other:?} is not one of max, balanced, low_balanced, off"
            )),
        }
    }

    /// Unset selects the default; set but unreadable or unknown is an error.
    pub fn from_env() -> Result<Self, String> {
        match std::env::var(POWER_ENV) {
            Ok(value) => Self::parse(&value),
            Err(std::env::VarError::NotPresent) => Ok(PowerProfile::default()),
            Err(std::env::VarError::NotUnicode(_)) => Err(format!("{POWER_ENV} is not UTF-8")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            PowerProfile::Maximum => "maximum",
            PowerProfile::Balanced => "balanced",
            PowerProfile::LowBalanced => "low_balanced",
            PowerProfile::Unspecified => "unspecified",
        }
    }

    /// Exactly one shim power flag, or none for `Unspecified`.
    fn flag(self) -> u32 {
        match self {
            PowerProfile::Maximum => ffi::FLAG_HIGH_PERFORMANCE,
            PowerProfile::Balanced => ffi::FLAG_POWER_BALANCED,
            PowerProfile::LowBalanced => ffi::FLAG_POWER_LOW_BALANCED,
            PowerProfile::Unspecified => 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SessionOptions {
    /// Scoped HTP power vote, released before device teardown.
    pub power: PowerProfile,
    pub profiling: Profiling,
    /// Route QNN vendor log (WARN and above) to stderr.
    pub vendor_log: bool,
    /// Never modify ADSP_LIBRARY_PATH; fail if it lacks the runtime directory.
    pub keep_environment: bool,
    /// 0 selects the shim default (256 MiB); the shim limit is 1 GiB.
    pub max_binary_bytes: u64,
}

impl SessionOptions {
    /// Defaults, with profiling taken from `SMOOTH_PLAYER_QNN_PROFILE` and
    /// the power profile from `SMOOTH_NPU_POWER` (unset = Maximum). An
    /// unknown power value fails instead of silently picking a profile.
    pub fn from_env() -> Result<Self, String> {
        let profiling = match std::env::var(PROFILE_ENV).as_deref() {
            Ok("basic") => Profiling::Basic,
            Ok("detailed") => Profiling::Detailed,
            _ => Profiling::Off,
        };
        let power = PowerProfile::from_env()?;
        Ok(SessionOptions {
            profiling,
            power,
            ..SessionOptions::default()
        })
    }
}

/// Evidence from the latest successful execute. Event-derived fields are
/// `None`/0 unless `events_read` is true, i.e. the QNN profile of that very
/// execute was actually read.
#[derive(Clone, Debug, Default)]
pub struct ExecutionProfile {
    pub events_read: bool,
    pub wall_ns: u64,
    pub execute_count: u64,
    pub event_count: u32,
    pub node_event_count: u32,
    pub positive_node_event_count: u32,
    pub host_rpc_us: Option<u64>,
    pub htp_rpc_us: Option<u64>,
    pub accel_us: Option<u64>,
    pub accel_cycles: Option<u64>,
    pub execute_us: Option<u64>,
    pub hvx_threads: Option<u32>,
}

impl ExecutionProfile {
    fn from_raw(raw: &ffi::Profile) -> Self {
        let read = raw.events_read == 1;
        let pick = |bit: u32, value: u64| (read && raw.present_flags & bit != 0).then_some(value);
        ExecutionProfile {
            events_read: read,
            wall_ns: raw.wall_ns,
            execute_count: raw.execute_count,
            event_count: if read { raw.event_count } else { 0 },
            node_event_count: if read { raw.node_event_count } else { 0 },
            positive_node_event_count: if read {
                raw.positive_node_event_count
            } else {
                0
            },
            host_rpc_us: pick(ffi::HAS_HOST_RPC_US, raw.host_rpc_us),
            htp_rpc_us: pick(ffi::HAS_HTP_RPC_US, raw.htp_rpc_us),
            accel_us: pick(ffi::HAS_ACCEL_US, raw.accel_us),
            accel_cycles: pick(ffi::HAS_ACCEL_CYCLES, raw.accel_cycles),
            execute_us: pick(ffi::HAS_EXECUTE_US, raw.execute_us),
            hvx_threads: (read && raw.present_flags & ffi::HAS_HVX_THREADS != 0)
                .then_some(raw.hvx_threads),
        }
    }

    /// True only when profile events were read and an HTP accelerator time
    /// event (cycles or microseconds) reported a positive value.
    pub fn has_positive_htp_accelerator_time(&self) -> bool {
        self.events_read && (self.accel_cycles.unwrap_or(0) > 0 || self.accel_us.unwrap_or(0) > 0)
    }
}

/// Provider, binary and graph identity observed while opening.
#[derive(Clone, Debug)]
pub struct SessionInfo {
    pub provider_name: String,
    pub provider_backend_id: u32,
    pub provider_core: [u32; 3],
    pub provider_backend: [u32; 3],
    pub backend_build_id: String,
    pub system_api: [u32; 3],
    pub metadata_api: u32,
    pub binary_info_version: u32,
    pub graph_info_version: u32,
    pub binary_backend_id: u32,
    pub binary_core: [u32; 3],
    pub binary_backend: [u32; 3],
    pub binary_build_id: String,
    pub soc_version: String,
    pub graph_name: String,
    pub profile_level: u32,
    pub num_updateable_tensors: u32,
}

fn version_text(v: [u32; 3]) -> String {
    format!("{}.{}.{}", v[0], v[1], v[2])
}

pub struct Session {
    raw: Option<NonNull<ffi::RawSession>>,
    inputs: Vec<TensorInfo>,
    outputs: Vec<TensorInfo>,
    info: SessionInfo,
    poisoned: bool,
    last_profile: Option<ExecutionProfile>,
    /// Power profile requested at open (the shim logs the configured vote).
    power: PowerProfile,
    // Raw vendor handles are thread-affine by policy: !Send + !Sync.
    _not_send_sync: PhantomData<*mut ()>,
}

impl Session {
    pub fn open_with_options(
        runtime_directory: &str,
        binary_path: &str,
        options: &SessionOptions,
    ) -> Result<Session, String> {
        let runtime = CString::new(runtime_directory)
            .map_err(|_| "runtime_directory contains NUL".to_string())?;
        let binary =
            CString::new(binary_path).map_err(|_| "binary_path contains NUL".to_string())?;
        let mut flags = options.power.flag();
        if options.keep_environment {
            flags |= ffi::FLAG_KEEP_ENVIRONMENT;
        }
        if options.vendor_log {
            flags |= ffi::FLAG_VENDOR_LOG;
        }
        let raw_options = ffi::Options {
            abi_version: ffi::ABI_VERSION,
            profile_level: match options.profiling {
                Profiling::Off => 0,
                Profiling::Basic => 1,
                Profiling::Detailed => 2,
            },
            flags,
            reserved: 0,
            max_binary_bytes: options.max_binary_bytes,
        };

        let raw = {
            let _guard = vendor_lock();
            // SAFETY: no pointers are passed; the function only returns a constant.
            let abi = unsafe { ffi::qnn_session_abi_version() };
            if abi != ffi::ABI_VERSION {
                return Err(format!(
                    "qnn shim ABI {abi}, wrapper expects {}",
                    ffi::ABI_VERSION
                ));
            }
            let mut err = [0 as c_char; ffi::ERROR_CAPACITY];
            let mut out: *mut ffi::RawSession = ptr::null_mut();
            // SAFETY: strings are NUL-terminated and outlive the call; `out`
            // and `err` are valid writable locations of the stated sizes.
            let rc = unsafe {
                ffi::qnn_session_open(
                    runtime.as_ptr(),
                    binary.as_ptr(),
                    &raw_options,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                return Err(error_text(&err, "open", rc));
            }
            NonNull::new(out).ok_or_else(|| "qnn open returned success with NULL".to_string())?
        };

        // From here on Drop releases the native session on any error. The
        // lock guard below is released before `?` can run Drop.
        let mut session = Session {
            raw: Some(raw),
            inputs: Vec::new(),
            outputs: Vec::new(),
            info: SessionInfo::empty(),
            poisoned: false,
            last_profile: None,
            power: options.power,
            _not_send_sync: PhantomData,
        };
        let described = {
            let _guard = vendor_lock();
            Self::read_description(raw)
        };
        let (info, inputs, outputs) = described?;
        session.info = info;
        session.inputs = inputs;
        session.outputs = outputs;
        Ok(session)
    }

    /// Caller must hold the vendor lock.
    fn read_description(
        raw: NonNull<ffi::RawSession>,
    ) -> Result<(SessionInfo, Vec<TensorInfo>, Vec<TensorInfo>), String> {
        // SAFETY: Info is plain old data; all-zero is a valid value.
        let mut info: ffi::Info = unsafe { std::mem::zeroed() };
        // SAFETY: `raw` is a live session; `info` is writable.
        let rc = unsafe { ffi::qnn_session_get_info(raw.as_ptr(), &mut info) };
        if rc != 0 {
            return Err(format!("qnn get_info failed rc={rc} ({})", rc_name(rc)));
        }
        if info.abi_version != ffi::ABI_VERSION {
            return Err(format!("qnn info ABI {} unexpected", info.abi_version));
        }
        let counts = [info.num_inputs as usize, info.num_outputs as usize];
        if counts.iter().any(|&n| n == 0 || n > ffi::MAX_TENSORS) {
            return Err(format!("qnn tensor counts {counts:?} out of range"));
        }
        let mut lists = [Vec::new(), Vec::new()];
        for (is_output, list) in lists.iter_mut().enumerate() {
            let role = if is_output == 1 { "output" } else { "input" };
            for index in 0..counts[is_output] {
                // SAFETY: TensorDesc is plain old data; all-zero is valid.
                let mut desc: ffi::TensorDesc = unsafe { std::mem::zeroed() };
                // SAFETY: index is below the reported count; `desc` is writable.
                let rc = unsafe {
                    ffi::qnn_session_get_tensor(
                        raw.as_ptr(),
                        is_output as u32,
                        index as u32,
                        &mut desc,
                    )
                };
                if rc != 0 {
                    return Err(format!("qnn get_tensor {role}[{index}] failed rc={rc}"));
                }
                list.push(TensorInfo::from_raw(&desc, role, index)?);
            }
        }
        let [inputs, outputs] = lists;
        let session_info = SessionInfo {
            provider_name: lossy_text(&info.provider_name),
            provider_backend_id: info.provider_backend_id,
            provider_core: info.provider_core,
            provider_backend: info.provider_backend,
            backend_build_id: lossy_text(&info.backend_build_id),
            system_api: info.system_api,
            metadata_api: info.metadata_api,
            binary_info_version: info.binary_info_version,
            graph_info_version: info.graph_info_version,
            binary_backend_id: info.binary_backend_id,
            binary_core: info.binary_core,
            binary_backend: info.binary_backend,
            binary_build_id: lossy_text(&info.binary_build_id),
            soc_version: lossy_text(&info.soc_version),
            graph_name: strict_text(&info.graph_name, "graph name")?,
            profile_level: info.profile_level,
            num_updateable_tensors: info.num_updateable_tensors,
        };
        Ok((session_info, inputs, outputs))
    }

    pub fn inputs(&self) -> &[TensorInfo] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[TensorInfo] {
        &self.outputs
    }

    /// Evidence of the latest successful execute, if any.
    pub fn last_profile(&self) -> Option<&ExecutionProfile> {
        self.last_profile.as_ref()
    }

    /// Runs the graph once, synchronously. Buffers are ordered as
    /// `inputs()`/`outputs()`, sized exactly `byte_size()` and aligned to the
    /// element size. Contract errors leave the session usable; any vendor
    /// failure poisons it and the caller must fall back to Vulkan.
    pub fn execute(&mut self, inputs: &[&[u8]], outputs: &mut [&mut [u8]]) -> Result<(), String> {
        let raw = self
            .raw
            .ok_or_else(|| "qnn session already closed".to_string())?;
        if self.poisoned {
            return Err("qnn session poisoned by an earlier failure".to_string());
        }
        check_buffers(
            "input",
            &self.inputs,
            inputs.iter().map(|b| (b.as_ptr() as usize, b.len())),
        )?;
        check_buffers(
            "output",
            &self.outputs,
            outputs.iter().map(|b| (b.as_ptr() as usize, b.len())),
        )?;
        let input_ptrs: Vec<*const c_void> = inputs.iter().map(|b| b.as_ptr().cast()).collect();
        let input_sizes: Vec<u64> = inputs.iter().map(|b| b.len() as u64).collect();
        let output_ptrs: Vec<*mut c_void> =
            outputs.iter_mut().map(|b| b.as_mut_ptr().cast()).collect();
        let output_sizes: Vec<u64> = outputs.iter().map(|b| b.len() as u64).collect();
        // SAFETY: pointer arrays and size arrays have exactly the counts
        // passed; each buffer is borrowed (outputs mutably and exclusively)
        // for the duration of this synchronous call.
        self.run(raw, |raw, err, cap| unsafe {
            ffi::qnn_session_execute(
                raw,
                input_ptrs.as_ptr(),
                input_sizes.as_ptr(),
                input_ptrs.len() as u32,
                output_ptrs.as_ptr(),
                output_sizes.as_ptr(),
                output_ptrs.len() as u32,
                err,
                cap,
            )
        })
    }

    /// Registers bytes `offset..offset + byte_size` of the rpcmem shared
    /// buffer `fd` (`total` bytes) for input or output `index`
    /// (zero copy); the returned id names it in
    /// [`execute_registered`](Self::execute_registered). A failure leaves the
    /// session usable.
    pub fn register(
        &mut self,
        is_output: bool,
        index: usize,
        fd: i32,
        total: usize,
        offset: usize,
    ) -> Result<u32, String> {
        let raw = self
            .raw
            .ok_or_else(|| "qnn session already closed".to_string())?;
        let mut err = [0 as c_char; ffi::ERROR_CAPACITY];
        let mut id = 0u32;
        let rc = {
            let _guard = vendor_lock();
            // SAFETY: `raw` is live; `id` and `err` are writable locations of the stated sizes.
            unsafe {
                ffi::qnn_session_register(
                    raw.as_ptr(),
                    u32::from(is_output),
                    index as u32,
                    fd,
                    total as u64,
                    offset as u64,
                    &mut id,
                    err.as_mut_ptr(),
                    err.len(),
                )
            }
        };
        if rc != 0 {
            return Err(error_text(&err, "register", rc));
        }
        Ok(id)
    }

    /// Deregisters every registered buffer (also after a failure); close does
    /// the same. Must run before the buffers are freed.
    pub fn deregister_all(&mut self) -> Result<(), String> {
        let Some(raw) = self.raw else { return Ok(()) };
        let mut err = [0 as c_char; ffi::ERROR_CAPACITY];
        let rc = {
            let _guard = vendor_lock();
            // SAFETY: `raw` is live; `err` is writable.
            unsafe { ffi::qnn_session_deregister_all(raw.as_ptr(), err.as_mut_ptr(), err.len()) }
        };
        if rc != 0 {
            return Err(error_text(&err, "deregister", rc));
        }
        Ok(())
    }

    /// [`execute`](Self::execute) with every tensor bound to registered
    /// memory: one id per tensor, ordered as `inputs()`/`outputs()`. The
    /// caller keeps the inputs unchanged and the outputs unread for the call.
    pub fn execute_registered(&mut self, inputs: &[u32], outputs: &[u32]) -> Result<(), String> {
        let raw = self
            .raw
            .ok_or_else(|| "qnn session already closed".to_string())?;
        if self.poisoned {
            return Err("qnn session poisoned by an earlier failure".to_string());
        }
        // SAFETY: the id arrays have exactly the counts passed.
        self.run(raw, |raw, err, cap| unsafe {
            ffi::qnn_session_execute_registered(
                raw,
                inputs.as_ptr(),
                inputs.len() as u32,
                outputs.as_ptr(),
                outputs.len() as u32,
                err,
                cap,
            )
        })
    }

    /// One synchronous execute through `call` under the vendor lock, then the
    /// poisoned flag and, on success, the profile.
    fn run(
        &mut self,
        raw: NonNull<ffi::RawSession>,
        call: impl FnOnce(*mut ffi::RawSession, *mut c_char, usize) -> c_int,
    ) -> Result<(), String> {
        let mut err = [0 as c_char; ffi::ERROR_CAPACITY];
        let mut profile = ffi::Profile::default();
        let (rc, poisoned) = {
            let _guard = vendor_lock();
            let rc = call(raw.as_ptr(), err.as_mut_ptr(), err.len());
            // SAFETY: `raw` is live; `profile` is writable.
            let poisoned = unsafe { ffi::qnn_session_is_poisoned(raw.as_ptr()) } != 0;
            if rc == 0 {
                // SAFETY: as above.
                unsafe { ffi::qnn_session_last_profile(raw.as_ptr(), &mut profile) };
            }
            (rc, poisoned)
        };
        self.poisoned |= poisoned;
        if rc != 0 {
            return Err(error_text(&err, "execute", rc));
        }
        self.last_profile = Some(ExecutionProfile::from_raw(&profile));
        Ok(())
    }

    /// One-line human description: provider, versions, tensors, and the
    /// last execute's evidence. States `profile=not_read` when no profile
    /// events were read.
    pub fn description(&self) -> String {
        let i = &self.info;
        let mut text = format!(
            "qnn_htp provider={} backend_id={} core={} backend={} build={} system={} \
             metadata_api={} binary_info=v{} graph_info=v{} binary_backend_id={} \
             binary_core={} binary_backend={} binary_build={} soc={} graph={} updateable={}",
            i.provider_name,
            i.provider_backend_id,
            version_text(i.provider_core),
            version_text(i.provider_backend),
            i.backend_build_id,
            version_text(i.system_api),
            i.metadata_api,
            i.binary_info_version,
            i.graph_info_version,
            i.binary_backend_id,
            version_text(i.binary_core),
            version_text(i.binary_backend),
            i.binary_build_id,
            i.soc_version,
            i.graph_name,
            i.num_updateable_tensors,
        );
        let shapes = |list: &[TensorInfo]| {
            list.iter()
                .map(TensorInfo::shape_text)
                .collect::<Vec<_>>()
                .join(",")
        };
        let _ = write!(
            text,
            " inputs=[{}] outputs=[{}]",
            shapes(&self.inputs),
            shapes(&self.outputs)
        );
        let _ = write!(
            text,
            " power_profile_requested={} profile_level={} poisoned={}",
            self.power.name(),
            i.profile_level,
            self.poisoned
        );
        match &self.last_profile {
            None => text.push_str(" last_execute=none"),
            Some(p) => {
                let _ = write!(
                    text,
                    " executes={} wall_us={}",
                    p.execute_count,
                    p.wall_ns / 1000
                );
                if !p.events_read {
                    text.push_str(" profile=not_read");
                } else {
                    let opt = |v: Option<u64>| v.map_or("absent".to_string(), |v| v.to_string());
                    let _ = write!(
                        text,
                        " profile=read events={} node_events={} positive_node_events={} \
                         host_rpc_us={} htp_rpc_us={} accel_us={} accel_cycles={} execute_us={} \
                         hvx_threads={} positive_htp_accel_time={}",
                        p.event_count,
                        p.node_event_count,
                        p.positive_node_event_count,
                        opt(p.host_rpc_us),
                        opt(p.htp_rpc_us),
                        opt(p.accel_us),
                        opt(p.accel_cycles),
                        opt(p.execute_us),
                        opt(p.hvx_threads.map(u64::from)),
                        p.has_positive_htp_accelerator_time(),
                    );
                }
            }
        }
        text
    }

    fn release(&mut self) -> Result<(), String> {
        let Some(raw) = self.raw.take() else {
            return Ok(());
        };
        let mut err = [0 as c_char; ffi::ERROR_CAPACITY];
        let rc = {
            let _guard = vendor_lock();
            // SAFETY: `raw` was produced by qnn_session_open and is released
            // exactly once because `self.raw` is now None.
            unsafe { ffi::qnn_session_close(raw.as_ptr(), err.as_mut_ptr(), err.len()) }
        };
        if rc != 0 {
            return Err(error_text(&err, "close", rc));
        }
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

impl SessionInfo {
    fn empty() -> Self {
        SessionInfo {
            provider_name: String::new(),
            provider_backend_id: 0,
            provider_core: [0; 3],
            provider_backend: [0; 3],
            backend_build_id: String::new(),
            system_api: [0; 3],
            metadata_api: 0,
            binary_info_version: 0,
            graph_info_version: 0,
            binary_backend_id: 0,
            binary_core: [0; 3],
            binary_backend: [0; 3],
            binary_build_id: String::new(),
            soc_version: String::new(),
            graph_name: String::new(),
            profile_level: 0,
            num_updateable_tensors: 0,
        }
    }
}

fn check_buffers(
    role: &str,
    expected: &[TensorInfo],
    actual: impl ExactSizeIterator<Item = (usize, usize)>,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "qnn {role} buffer count {} != expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (index, ((address, len), tensor)) in actual.zip(expected).enumerate() {
        if len != tensor.byte_size {
            return Err(format!(
                "qnn {role}[{index}] {} got {len} bytes, expected {}",
                tensor.shape_text(),
                tensor.byte_size
            ));
        }
        if address % tensor.data_type.element_size() != 0 {
            return Err(format!(
                "qnn {role}[{index}] {} buffer not aligned to {} bytes",
                tensor.shape_text(),
                tensor.data_type.element_size()
            ));
        }
    }
    Ok(())
}
