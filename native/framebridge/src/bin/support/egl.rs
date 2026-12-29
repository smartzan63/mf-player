//! Headless Android EGL setup for the real GPU verification executable.
use std::{ffi::c_void, ptr};
#[link(name = "EGL")]
extern "C" {
    fn eglGetDisplay(native: *mut c_void) -> *mut c_void;
    fn eglInitialize(d: *mut c_void, major: *mut i32, minor: *mut i32) -> u32;
    fn eglChooseConfig(
        d: *mut c_void,
        attrs: *const i32,
        config: *mut *mut c_void,
        size: i32,
        count: *mut i32,
    ) -> u32;
    fn eglCreatePbufferSurface(d: *mut c_void, c: *mut c_void, attrs: *const i32) -> *mut c_void;
    fn eglCreateContext(
        d: *mut c_void,
        c: *mut c_void,
        shared: *mut c_void,
        attrs: *const i32,
    ) -> *mut c_void;
    fn eglMakeCurrent(d: *mut c_void, draw: *mut c_void, read: *mut c_void, c: *mut c_void) -> u32;
    fn eglDestroyContext(d: *mut c_void, c: *mut c_void) -> u32;
    fn eglDestroySurface(d: *mut c_void, s: *mut c_void) -> u32;
    fn eglTerminate(d: *mut c_void) -> u32;
    fn eglGetError() -> i32;
    fn eglCreateWindowSurface(
        d: *mut c_void,
        c: *mut c_void,
        w: *mut c_void,
        attrs: *const i32,
    ) -> *mut c_void;
    fn eglSwapBuffers(d: *mut c_void, s: *mut c_void) -> u32;
}
pub struct Context {
    display: *mut c_void,
    config: *mut c_void,
    surface: *mut c_void,
    context: *mut c_void,
    initialized: bool,
}
impl Context {
    pub fn new(version: i32) -> Result<Self, String> {
        Self::with_surfaces(version, false)
    }
    /// Also window-capable (EGL_WINDOW_BIT), for drawing into ANativeWindows (present case).
    #[allow(dead_code)]
    pub fn with_windows(version: i32) -> Result<Self, String> {
        Self::with_surfaces(version, true)
    }
    fn with_surfaces(version: i32, windows: bool) -> Result<Self, String> {
        unsafe {
            let mut state = Self {
                display: eglGetDisplay(ptr::null_mut()),
                config: ptr::null_mut(),
                surface: ptr::null_mut(),
                context: ptr::null_mut(),
                initialized: false,
            };
            if state.display.is_null() {
                return Err(format!("eglGetDisplay error={:x}", eglGetError()));
            }
            let (mut major, mut minor) = (0, 0);
            if eglInitialize(state.display, &mut major, &mut minor) == 0 {
                return Err(format!("eglInitialize error={:x}", eglGetError()));
            }
            state.initialized = true;
            let attrs = [
                0x3033,
                if windows { 5 } else { 1 },
                0x3040,
                if version >= 3 { 0x40 } else { 4 },
                0x3024,
                8,
                0x3023,
                8,
                0x3022,
                8,
                0x3021,
                8,
                0x3038,
            ];
            let (mut config, mut count) = (ptr::null_mut(), 0);
            if eglChooseConfig(state.display, attrs.as_ptr(), &mut config, 1, &mut count) == 0
                || count != 1
            {
                return Err(format!(
                    "eglChooseConfig count={count} error={:x}",
                    eglGetError()
                ));
            }
            state.config = config;
            state.surface = eglCreatePbufferSurface(
                state.display,
                config,
                [0x3057, 1, 0x3056, 1, 0x3038].as_ptr(),
            );
            if state.surface.is_null() {
                return Err(format!("eglCreatePbufferSurface error={:x}", eglGetError()));
            }
            state.context = eglCreateContext(
                state.display,
                config,
                ptr::null_mut(),
                [0x3098, version, 0x3038].as_ptr(),
            );
            if state.context.is_null() {
                return Err(format!("eglCreateContext error={:x}", eglGetError()));
            }
            if eglMakeCurrent(state.display, state.surface, state.surface, state.context) == 0 {
                return Err(format!("eglMakeCurrent error={:x}", eglGetError()));
            }
            Ok(state)
        }
    }
    #[allow(dead_code)]
    pub fn display(&self) -> *mut c_void {
        self.display
    }
    /// Window surface on `window` (null and the EGL error on failure, e.g. another producer connected).
    #[allow(dead_code)]
    pub unsafe fn window_surface(&self, window: *mut c_void) -> Result<*mut c_void, i32> {
        let s = eglCreateWindowSurface(self.display, self.config, window, [0x3038].as_ptr());
        if s.is_null() {
            Err(eglGetError())
        } else {
            Ok(s)
        }
    }
    /// Makes `surface` (null: the own pbuffer) current with the one context.
    #[allow(dead_code)]
    pub unsafe fn make_current(&self, surface: *mut c_void) {
        let s = if surface.is_null() {
            self.surface
        } else {
            surface
        };
        assert_ne!(
            eglMakeCurrent(self.display, s, s, self.context),
            0,
            "eglMakeCurrent error={:x}",
            eglGetError()
        );
    }
    #[allow(dead_code)]
    pub unsafe fn swap(&self, surface: *mut c_void) {
        assert_ne!(
            eglSwapBuffers(self.display, surface),
            0,
            "eglSwapBuffers error={:x}",
            eglGetError()
        );
    }
    #[allow(dead_code)]
    pub unsafe fn destroy_surface(&self, surface: *mut c_void) {
        eglDestroySurface(self.display, surface);
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            if self.initialized {
                eglMakeCurrent(
                    self.display,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
            }
            if !self.context.is_null() {
                eglDestroyContext(self.display, self.context);
            }
            if !self.surface.is_null() {
                eglDestroySurface(self.display, self.surface);
            }
            if self.initialized {
                eglTerminate(self.display);
            }
        }
    }
}
