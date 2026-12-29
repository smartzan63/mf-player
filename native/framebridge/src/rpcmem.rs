//! FastRPC shared memory (`rpcmem`): blocks the HTP can read and
//! write without a host copy once QNN registered them (`qnn::Session::register`).
//! The symbols come from the vendor library `libcdsprpc.so`, which the manifest
//! declares as an optional native library and the device lists as public; it
//! is loaded once with `dlopen` and never unloaded. Values from `rpcmem.h`
//! (AOSP platform/external/fastrpc): `RPCMEM_DEFAULT_FLAGS` 1 (CPU-cached
//! mapping); the heap is the `system` dma-buf heap by id (see below). `rpcmem_init`/`deinit` are
//! not called: the header says not to when rpcmem comes from libcdsprpc.so.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;

const RTLD_NOW: c_int = 2;
/// The dma-buf `system` heap. The default heap (-1) sends allocations of
/// about 1 MB to `qcom,adsp` once a FastRPC session is open, and that heap
/// refuses them on some devices (DmabufHeapAlloc failed); smaller blocks and
/// QNN's own go to `system` either way.
const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
const RPCMEM_DEFAULT_FLAGS: u32 = 1;
/// Block sizes are rounded up to whole pages.
const PAGE: usize = 4096;

#[cfg_attr(target_os = "android", link(name = "dl"))]
extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

struct Api {
    alloc: unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void,
    free: unsafe extern "C" fn(*mut c_void),
    to_fd: unsafe extern "C" fn(*mut c_void) -> c_int,
}

fn dl_error() -> String {
    // SAFETY: dlerror returns NULL or a NUL-terminated thread-local string.
    unsafe {
        let e = dlerror();
        if e.is_null() {
            "no dlerror".into()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: plain dynamic loading; the handle is kept for the process lifetime.
        unsafe {
            let mut tried = Vec::new();
            let mut lib = std::ptr::null_mut();
            for name in [c"libcdsprpc.so", c"/vendor/lib64/libcdsprpc.so"] {
                lib = dlopen(name.as_ptr(), RTLD_NOW);
                if !lib.is_null() {
                    break;
                }
                tried.push(format!("{}: {}", name.to_string_lossy(), dl_error()));
            }
            if lib.is_null() {
                return Err(format!("dlopen libcdsprpc.so failed ({})", tried.join("; ")));
            }
            let sym = |name: &CStr| {
                let p = dlsym(lib, name.as_ptr());
                if p.is_null() { Err(format!("libcdsprpc.so lacks {}", name.to_string_lossy())) } else { Ok(p) }
            };
            let (alloc, free, to_fd) = (sym(c"rpcmem_alloc")?, sym(c"rpcmem_free")?, sym(c"rpcmem_to_fd")?);
            Ok(Api {
                alloc: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void>(alloc),
                free: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(free),
                to_fd: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> c_int>(to_fd),
            })
        }
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// One rpcmem allocation (a dma_buf): CPU mapping `ptr`, `fd` owned by the
/// allocation (callers `dup` it to hand it on). Freed on drop; whoever
/// registered or imported it must have let go first.
pub struct Block {
    ptr: *mut u8,
    size: usize,
    fd: i32,
}

impl Block {
    /// At least `size` bytes, rounded up to whole pages, system heap, default flags.
    pub fn alloc(size: usize, what: &str) -> Result<Block, String> {
        let api = api()?;
        let size = size.max(1).div_ceil(PAGE) * PAGE;
        let len =
            c_int::try_from(size).map_err(|_| format!("rpcmem {what}: {size} bytes too large"))?;
        // SAFETY: plain allocation call; a NULL result is handled.
        let ptr =
            unsafe { (api.alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, len) }.cast::<u8>();
        if ptr.is_null() {
            return Err(format!(
                "rpcmem_alloc {what} {size} bytes (system heap) returned NULL"
            ));
        }
        // Freed by drop if the fd lookup fails.
        let mut block = Block { ptr, size, fd: -1 };
        // SAFETY: `ptr` came from rpcmem_alloc and is live.
        block.fd = unsafe { (api.to_fd)(ptr.cast()) };
        if block.fd < 0 {
            return Err(format!("rpcmem_to_fd {what} returned {}", block.fd));
        }
        Ok(block)
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn fd(&self) -> i32 {
        self.fd
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: `ptr` came from rpcmem_alloc and is freed exactly once.
            unsafe { (api.free)(self.ptr.cast()) };
        }
    }
}
