// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The 3D renderer behind virtio-gpu: virglrenderer, which turns the guest's
//! Gallium command streams into OpenGL ES, on EGL contexts made here through
//! ANGLE (Vulkan by default, where it gives the guest OpenGL ES 3.1).
//!
//! Both libraries are loaded when a machine asks for 3D, not linked, so crate
//! builds and runs without them; a GPU that cannot start is 2D. They are found
//! by name: `CRATE_VIRGLRENDERER` and `CRATE_EGL` override the defaults
//! (`libvirglrenderer.1.dylib` and ANGLE's `EGL.framework` on a Mac, which
//! dyld finds through `DYLD_LIBRARY_PATH` and `DYLD_FRAMEWORK_PATH`; the
//! frameworks an iOS app embeds; the usual sonames elsewhere). ANGLE's
//! back end is `CRATE_ANGLE_PLATFORM` (vulkan, metal or default), or ANGLE's
//! own `ANGLE_DEFAULT_PLATFORM` when that is set.
//!
//! Everything here runs on the GPU's thread, which made the renderer:
//! virglrenderer calls back into this module for its GL contexts and fences on
//! that thread, from inside the calls made to it.
//!
//! Venus (`venus_factory`) starts virglrenderer with its Vulkan renderer too,
//! in its render server, which a build for iOS runs as a thread. It needs
//! virglrenderer's blob functions, and the guest is offered its capability
//! set only when they and the renderer started. virglrenderer starts once a
//! process (see `KEPT`), so a process that started it without Venus cannot
//! have it later.
//!
//! For the same reason the host's GPU, once lost, stays lost for the process
//! (see `LOST`): OpenGL is off from then on, and Venus goes on.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

use crate_core::display::Rect;
use crate_core::gpu::{
    BLOB_MEM_GUEST, Blob, BlobMap, Box3d, CAPSET_VENUS, CAPSET_VIRGL, CAPSET_VIRGL2, Capset,
    HostSlice, MAP_CACHE_CACHED, Renderer, RendererFactory, RendererResult, Resource3d, Timeline,
    Transfer,
};
use crate_core::{Error, Result, debug, error, info, warn};

/// A renderer for a virtio-gpu, made on the GPU's thread: OpenGL ES.
pub fn factory() -> RendererFactory {
    Box::new(|| Virgl::new(false).map(|v| Box::new(v) as Box<dyn Renderer>))
}

/// The same, with Vulkan through Venus when the host has it.
pub fn venus_factory() -> RendererFactory {
    Box::new(|| Virgl::new(true).map(|v| Box::new(v) as Box<dyn Renderer>))
}

type EglDisplay = *mut c_void;
type EglConfig = *mut c_void;
type EglContext = *mut c_void;
type EglSurface = *mut c_void;

const EGL_NONE: i32 = 0x3038;
const EGL_SUCCESS: i32 = 0x3000;
const EGL_CONTEXT_LOST: i32 = 0x300e;
const GL_CONTEXT_LOST: u32 = 0x0507;
const EGL_VENDOR: i32 = 0x3053;
const EGL_EXTENSIONS: i32 = 0x3055;
const EGL_OPENGL_ES_API: u32 = 0x30a0;
const EGL_RENDERABLE_TYPE: i32 = 0x3040;
const EGL_OPENGL_ES3_BIT: i32 = 0x40;
const EGL_SURFACE_TYPE: i32 = 0x3033;
const EGL_PBUFFER_BIT: i32 = 0x1;
const EGL_RED_SIZE: i32 = 0x3024;
const EGL_GREEN_SIZE: i32 = 0x3023;
const EGL_BLUE_SIZE: i32 = 0x3022;
const EGL_ALPHA_SIZE: i32 = 0x3021;
const EGL_WIDTH: i32 = 0x3057;
const EGL_HEIGHT: i32 = 0x3056;
const EGL_CONTEXT_MAJOR_VERSION: i32 = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: i32 = 0x30fb;
const EGL_CONTEXT_OPENGL_DEBUG: i32 = 0x31b0;
const GL_DEBUG_OUTPUT: u32 = 0x92e0;
const GL_DEBUG_OUTPUT_SYNCHRONOUS: u32 = 0x8242;
// EGL_ANGLE_platform_angle and its Vulkan and Metal extensions.
const EGL_PLATFORM_ANGLE_ANGLE: u32 = 0x3202;
const EGL_PLATFORM_ANGLE_TYPE_ANGLE: i32 = 0x3203;
const EGL_PLATFORM_ANGLE_TYPE_VULKAN_ANGLE: i32 = 0x3450;
const EGL_PLATFORM_ANGLE_TYPE_METAL_ANGLE: i32 = 0x3489;

const EGL_DRAW: i32 = 0x3059;
const EGL_READ: i32 = 0x305a;

const GL_RENDERER: u32 = 0x1f01;
const GL_VERSION: u32 = 0x1f02;
const GL_READ_FRAMEBUFFER: u32 = 0x8ca8;
const GL_COLOR_ATTACHMENT0: u32 = 0x8ce0;
const GL_TEXTURE_2D: u32 = 0x0de1;
const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8cd5;
const GL_PACK_ALIGNMENT: u32 = 0x0d05;
const GL_PACK_ROW_LENGTH: u32 = 0x0d02;
const GL_RGBA: u32 = 0x1908;
const GL_UNSIGNED_BYTE: u32 = 0x1401;

// virglrenderer.h
const VIRGL_RENDERER_USE_GLES: c_int = 1 << 4;
const VIRGL_RENDERER_VENUS: c_int = 1 << 6;
const VIRGL_RENDERER_RENDER_SERVER: c_int = 1 << 9;
const VIRGL_RENDERER_CALLBACKS_VERSION: c_int = 4;
const VIRGL_RENDERER_CONTEXT_FLAG_CAPSET_ID_MASK: u32 = 0xff;
const VIRGL_RENDERER_MAP_CACHE_MASK: u32 = 0x0f;

#[repr(C)]
struct GlContextParam {
    version: c_int,
    shared: bool,
    major: c_int,
    minor: c_int,
    compat: c_int,
}

#[repr(C)]
struct Callbacks {
    version: c_int,
    write_fence: extern "C" fn(*mut c_void, u32),
    create_gl_context: extern "C" fn(*mut c_void, c_int, *mut GlContextParam) -> *mut c_void,
    destroy_gl_context: extern "C" fn(*mut c_void, *mut c_void),
    make_current: extern "C" fn(*mut c_void, c_int, *mut c_void) -> c_int,
    get_drm_fd: Option<extern "C" fn(*mut c_void) -> c_int>,
    write_context_fence: Option<extern "C" fn(*mut c_void, u32, u32, u64)>,
    get_server_fd: Option<extern "C" fn(*mut c_void, u32) -> c_int>,
    get_egl_display: extern "C" fn(*mut c_void) -> *mut c_void,
}

/// virgl_renderer_resource_info.
#[repr(C)]
#[derive(Default)]
struct ResourceInfo {
    handle: u32,
    virgl_format: u32,
    width: u32,
    height: u32,
    depth: u32,
    flags: u32,
    tex_id: u32,
    stride: u32,
    drm_fourcc: c_int,
    fd: c_int,
}

/// virgl_renderer_resource_create_blob_args.
#[repr(C)]
struct BlobArgs {
    res_handle: u32,
    ctx_id: u32,
    blob_mem: u32,
    blob_flags: u32,
    blob_id: u64,
    size: u64,
    iovecs: *const libc::iovec,
    num_iovs: u32,
}

#[repr(C)]
struct VirglResourceArgs {
    handle: u32,
    target: u32,
    format: u32,
    bind: u32,
    width: u32,
    height: u32,
    depth: u32,
    array_size: u32,
    last_level: u32,
    nr_samples: u32,
    flags: u32,
}

/// A library opened with dlopen, closed never: its functions may still be
/// on some thread's stack, and libraries like these do not unload cleanly.
struct Library(*mut c_void);

impl Library {
    fn open(names: &[String]) -> Result<Library> {
        let mut tried = Vec::new();
        for name in names {
            let c =
                CString::new(name.as_str()).map_err(|_| Error::InvalidArgument(name.clone()))?;
            // SAFETY: dlopen with a valid string; RTLD_NOW resolves everything
            // now rather than failing later on a missing symbol.
            let handle = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if !handle.is_null() {
                debug!("virgl: loaded {name}");
                return Ok(Library(handle));
            }
            // SAFETY: dlerror returns NULL or a message valid until the next call.
            let why = unsafe { libc::dlerror() };
            let why = if why.is_null() {
                String::from("not found")
            } else {
                // SAFETY: as above.
                unsafe { CStr::from_ptr(why) }
                    .to_string_lossy()
                    .into_owned()
            };
            tried.push(format!("{name}: {why}"));
        }
        Err(Error::Unsupported(format!(
            "cannot load {}",
            tried.join("; ")
        )))
    }

    fn symbol(&self, name: &str) -> Result<*mut c_void> {
        let c = CString::new(name).unwrap();
        // SAFETY: a handle from dlopen and a valid string.
        let f = unsafe { libc::dlsym(self.0, c.as_ptr()) };
        if f.is_null() {
            Err(Error::Unsupported(format!("{name} is missing")))
        } else {
            Ok(f)
        }
    }
}

/// Declares a struct of C functions, and how to load it from something that
/// finds each by name.
macro_rules! functions {
    ($name:ident { $($f:ident: fn($($arg:ty),*) $(-> $ret:ty)?;)* }) => {
        #[allow(non_snake_case)]
        struct $name {
            $($f: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }

        impl $name {
            fn load(find: impl Fn(&str) -> Result<*mut c_void>) -> Result<Self> {
                Ok($name {
                    // SAFETY: each is the C function of that name, whose
                    // signature the declaration above follows.
                    $($f: unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(
                            find(stringify!($f))?,
                        )
                    },)*
                })
            }
        }
    };
}

functions!(EglFunctions {
    eglGetProcAddress: fn(*const c_char) -> *mut c_void;
    eglGetDisplay: fn(*mut c_void) -> EglDisplay;
    eglInitialize: fn(EglDisplay, *mut i32, *mut i32) -> u32;
    eglBindAPI: fn(u32) -> u32;
    eglChooseConfig: fn(EglDisplay, *const i32, *mut EglConfig, i32, *mut i32) -> u32;
    eglCreateContext: fn(EglDisplay, EglConfig, EglContext, *const i32) -> EglContext;
    eglDestroyContext: fn(EglDisplay, EglContext) -> u32;
    eglCreatePbufferSurface: fn(EglDisplay, EglConfig, *const i32) -> EglSurface;
    eglMakeCurrent: fn(EglDisplay, EglSurface, EglSurface, EglContext) -> u32;
    eglGetError: fn() -> i32;
    eglGetCurrentContext: fn() -> EglContext;
    eglGetCurrentSurface: fn(i32) -> EglSurface;
    eglQueryString: fn(EglDisplay, i32) -> *const c_char;
    eglReleaseThread: fn() -> u32;
});

functions!(VirglFunctions {
    virgl_renderer_init: fn(*mut c_void, c_int, *mut Callbacks) -> c_int;
    virgl_renderer_poll: fn();
    virgl_renderer_get_cursor_data: fn(u32, *mut u32, *mut u32) -> *mut c_void;
    virgl_renderer_resource_create: fn(*mut VirglResourceArgs, *mut libc::iovec, u32) -> c_int;
    virgl_renderer_resource_unref: fn(u32);
    virgl_renderer_context_create: fn(u32, u32, *const c_char) -> c_int;
    virgl_renderer_context_destroy: fn(u32);
    virgl_renderer_submit_cmd: fn(*mut c_void, c_int, c_int) -> c_int;
    virgl_renderer_transfer_read_iov: fn(u32, u32, u32, u32, u32, *mut Box3d, u64, *mut libc::iovec, c_int) -> c_int;
    virgl_renderer_transfer_write_iov: fn(u32, u32, c_int, u32, u32, *mut Box3d, u64, *mut libc::iovec, u32) -> c_int;
    virgl_renderer_get_cap_set: fn(u32, *mut u32, *mut u32);
    virgl_renderer_fill_caps: fn(u32, u32, *mut c_void);
    virgl_renderer_resource_attach_iov: fn(c_int, *mut libc::iovec, c_int) -> c_int;
    virgl_renderer_resource_detach_iov: fn(c_int, *mut *mut libc::iovec, *mut c_int);
    virgl_renderer_create_fence: fn(c_int, u32) -> c_int;
    virgl_renderer_ctx_attach_resource: fn(c_int, c_int);
    virgl_renderer_ctx_detach_resource: fn(c_int, c_int);
    virgl_renderer_resource_get_info: fn(c_int, *mut ResourceInfo) -> c_int;
    virgl_renderer_reset: fn();
});

// What Venus needs besides: virglrenderer 1.0 and later have them all.
functions!(BlobFunctions {
    virgl_renderer_context_create_with_flags: fn(u32, u32, u32, *const c_char) -> c_int;
    virgl_renderer_resource_create_blob: fn(*const BlobArgs) -> c_int;
    virgl_renderer_resource_map: fn(u32, *mut *mut c_void, *mut u64) -> c_int;
    virgl_renderer_resource_unmap: fn(u32) -> c_int;
    virgl_renderer_resource_get_map_info: fn(u32, *mut u32) -> c_int;
    virgl_renderer_context_create_fence: fn(u32, u32, u32, u64) -> c_int;
    virgl_renderer_context_poll: fn(u32);
});

// The OpenGL ES functions this module calls itself, from eglGetProcAddress.
functions!(GlFunctions {
    glGenFramebuffers: fn(i32, *mut u32);
    glBindFramebuffer: fn(u32, u32);
    glFramebufferTexture2D: fn(u32, u32, u32, u32, i32);
    glCheckFramebufferStatus: fn(u32) -> u32;
    glPixelStorei: fn(u32, i32);
    glReadPixels: fn(i32, i32, i32, i32, u32, u32, *mut c_void);
    glGetError: fn() -> u32;
    glGetString: fn(u32) -> *const c_char;
});

impl EglFunctions {
    /// A GLES or EGL extension function, by name.
    fn proc(&self, name: &str) -> Result<*mut c_void> {
        let c = CString::new(name).unwrap();
        // SAFETY: an EGL query.
        let f = unsafe { (self.eglGetProcAddress)(c.as_ptr()) };
        if f.is_null() {
            Err(Error::Unsupported(format!("{name} is missing")))
        } else {
            Ok(f)
        }
    }
}

type LogCallback = extern "C" fn(c_int, *const c_char, *mut c_void);
type SetLogCallback =
    unsafe extern "C" fn(Option<LogCallback>, *mut c_void, Option<extern "C" fn(*mut c_void)>);

/// What virglrenderer's callbacks reach: the EGL display and contexts.
struct Gl {
    egl: EglFunctions,
    display: EglDisplay,
    config: EglConfig,
    /// The context virglrenderer's own share with; also kept current while
    /// none of theirs is.
    primary: EglContext,
    /// A 1x1 surface for EGLs without surfaceless contexts; null otherwise.
    surface: EglSurface,
    /// Fences virglrenderer reported done, not yet collected.
    retired: RefCell<Vec<u32>>,
    /// Context fences reported done: context, ring, fence.
    retired_rings: RefCell<Vec<(u32, u32, u64)>>,
    /// CRATE_GL_DEBUG: debug contexts, their messages logged.
    debug: bool,
}

/// Set for the rest of the process once ANGLE reports its context lost, as
/// after a GPU timeout. Its device is gone then, and so is every GL object
/// virglrenderer made; nothing makes them again, since virglrenderer cannot
/// be started afresh (see `KEPT`). Resetting it then fails to make its host
/// context and leaves it NULL, and the reset after that crashes.
///
/// Nor can virglrenderer's GL code run at all. Every switch of context fails
/// and ANGLE's display answers no query, so libepoxy finds no EGL context and
/// sends any GL function it has not looked up before to the system's OpenGL,
/// which has no context either and crashes. Destroying a virgl context does
/// that, for one.
///
/// So from then on nothing reaches virglrenderer's GL code. There's no new GL
/// context, resource, blob or transfer, and no reset. The virgl contexts and
/// whatever OpenGL may hold stay as they are, never destroyed. The fences of
/// the device and of virgl contexts retire at once. Venus contexts have
/// devices of their own and go on. Later machines in the process get 2D.
static LOST: AtomicBool = AtomicBool::new(false);

fn lost() -> bool {
    LOST.load(Ordering::Acquire)
}

const GPU_LOST: &str = "the host's GPU was lost earlier in this process";

/// Marks the GPU lost, saying so the first time.
fn lose() {
    if !LOST.swap(true, Ordering::AcqRel) {
        error!(
            "virgl: the host's GPU stopped (its OpenGL context was lost, as after a GPU \
             timeout): OpenGL is off until the app starts again, and later machines get 2D"
        );
    }
}

impl Gl {
    /// EGL's last error, as text; one that says the context was lost marks
    /// the GPU lost.
    fn error(&self) -> String {
        // SAFETY: a plain EGL query.
        let code = unsafe { (self.egl.eglGetError)() };
        if code == EGL_CONTEXT_LOST {
            lose();
        }
        format!("EGL error {code:#x}")
    }

    fn create_context(&self, share: EglContext, major: i32, minor: i32) -> EglContext {
        let attribs = [
            EGL_CONTEXT_MAJOR_VERSION,
            major,
            EGL_CONTEXT_MINOR_VERSION,
            minor,
            EGL_CONTEXT_OPENGL_DEBUG,
            self.debug as i32,
            EGL_NONE,
        ];
        // SAFETY: a valid display and config, attributes ending in EGL_NONE.
        let context = unsafe {
            (self.egl.eglCreateContext)(self.display, self.config, share, attribs.as_ptr())
        };
        if self.debug && !context.is_null() {
            self.log_messages(context);
        }
        context
    }

    /// Has `context` report its GL errors and warnings to the log.
    fn log_messages(&self, context: EglContext) {
        let previous = self.current();
        if !self.make_current(context) {
            return;
        }
        if let (Ok(set), Ok(on)) = (
            self.egl.proc("glDebugMessageCallbackKHR"),
            self.egl.proc("glEnable"),
        ) {
            type SetCallback = unsafe extern "C" fn(DebugCallback, *const c_void);
            type Enable = unsafe extern "C" fn(u32);
            // SAFETY: the GLES functions of those names, called while
            // `context` is current; the callback lives forever.
            unsafe {
                let set = std::mem::transmute::<*mut c_void, SetCallback>(set);
                let on = std::mem::transmute::<*mut c_void, Enable>(on);
                set(gl_message, ptr::null());
                on(GL_DEBUG_OUTPUT);
                on(GL_DEBUG_OUTPUT_SYNCHRONOUS);
            }
        }
        self.restore(previous);
    }

    /// What is current now, to put back with `restore`.
    fn current(&self) -> (EglContext, EglSurface, EglSurface) {
        // SAFETY: plain EGL queries.
        unsafe {
            (
                (self.egl.eglGetCurrentContext)(),
                (self.egl.eglGetCurrentSurface)(EGL_DRAW),
                (self.egl.eglGetCurrentSurface)(EGL_READ),
            )
        }
    }

    fn restore(&self, (context, draw, read): (EglContext, EglSurface, EglSurface)) {
        // SAFETY: what `current` returned.
        unsafe { (self.egl.eglMakeCurrent)(self.display, draw, read, context) };
    }

    fn make_current(&self, context: EglContext) -> bool {
        // SAFETY: the display's own surface (or none) and context.
        unsafe { (self.egl.eglMakeCurrent)(self.display, self.surface, self.surface, context) != 0 }
    }
}

type DebugCallback = extern "C" fn(u32, u32, u32, u32, i32, *const c_char, *const c_void);

extern "C" fn gl_message(
    _source: u32,
    kind: u32,
    _id: u32,
    severity: u32,
    _length: i32,
    message: *const c_char,
    _: *const c_void,
) {
    if message.is_null() {
        return;
    }
    // SAFETY: GL passes a C string.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    warn!("GL ({kind:#x}, severity {severity:#x}): {text}");
}

extern "C" fn write_fence(cookie: *mut c_void, fence: u32) {
    // SAFETY: the cookie is the renderer's Gl, alive while virglrenderer is.
    let gl = unsafe { &*(cookie as *const Gl) };
    gl.retired.borrow_mut().push(fence);
}

extern "C" fn write_context_fence(cookie: *mut c_void, context: u32, ring: u32, fence: u64) {
    // SAFETY: as in write_fence.
    let gl = unsafe { &*(cookie as *const Gl) };
    gl.retired_rings.borrow_mut().push((context, ring, fence));
}

extern "C" fn create_gl_context(
    cookie: *mut c_void,
    _scanout: c_int,
    param: *mut GlContextParam,
) -> *mut c_void {
    // SAFETY: as in write_fence; virglrenderer passes a valid parameter block.
    let (gl, param) = unsafe { (&*(cookie as *const Gl), &*param) };
    // Every context shares with the primary, whatever `shared` says: fences
    // and textures cross between virglrenderer's contexts, and its fences
    // are waited on in another context than the one that made them.
    let context = gl.create_context(gl.primary, param.major, param.minor);
    if gl.debug {
        debug!(
            "virgl: created {context:?} ({}.{}, shared {})",
            param.major, param.minor, param.shared
        );
    }
    if context.is_null() {
        debug!(
            "virgl: no OpenGL ES {}.{} context: {}",
            param.major,
            param.minor,
            gl.error()
        );
    }
    context
}

extern "C" fn destroy_gl_context(cookie: *mut c_void, context: *mut c_void) {
    // SAFETY: as in write_fence.
    let gl = unsafe { &*(cookie as *const Gl) };
    // SAFETY: a context made by create_gl_context.
    unsafe { (gl.egl.eglDestroyContext)(gl.display, context) };
}

extern "C" fn make_current(cookie: *mut c_void, _scanout: c_int, context: *mut c_void) -> c_int {
    // SAFETY: as in write_fence.
    let gl = unsafe { &*(cookie as *const Gl) };
    if gl.debug {
        debug!("virgl: current {context:?}");
    }
    // Once the GPU is lost every switch fails, which was said once.
    if lost() {
        return -1;
    }
    if gl.make_current(context) {
        0
    } else {
        let error = gl.error();
        if !lost() {
            warn!("virgl: eglMakeCurrent({context:?}): {error}");
        }
        -1
    }
}

extern "C" fn get_egl_display(cookie: *mut c_void) -> *mut c_void {
    // SAFETY: as in write_fence.
    unsafe { &*(cookie as *const Gl) }.display
}

extern "C" fn log_message(level: c_int, message: *const c_char, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: virglrenderer passes a C string.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // Once the GPU is lost, its GL errors come with every command.
    if lost() {
        debug!("virglrenderer: {text}");
        return;
    }
    // virgl_log_level_flags: debug (0), info, warning, error.
    match level {
        3.. => error!("virglrenderer: {text}"),
        2 => warn!("virglrenderer: {text}"),
        1 => info!("virglrenderer: {text}"),
        _ => debug!("virglrenderer: {text}"),
    }
}

fn library_names(variable: &str, defaults: &[&str]) -> Vec<String> {
    match std::env::var(variable) {
        Ok(name) if !name.is_empty() => vec![name],
        _ => defaults.iter().map(|s| s.to_string()).collect(),
    }
}

#[cfg(target_os = "ios")]
const VIRGL_NAMES: &[&str] = &["@rpath/virglrenderer.1.framework/virglrenderer.1"];
#[cfg(target_os = "ios")]
const EGL_NAMES: &[&str] = &["@rpath/EGL.framework/EGL"];
#[cfg(target_os = "macos")]
const VIRGL_NAMES: &[&str] = &["libvirglrenderer.1.dylib"];
#[cfg(target_os = "macos")]
const EGL_NAMES: &[&str] = &["EGL.framework/Versions/Current/EGL", "libEGL.dylib"];
#[cfg(not(target_vendor = "apple"))]
const VIRGL_NAMES: &[&str] = &["libvirglrenderer.so.1"];
#[cfg(not(target_vendor = "apple"))]
const EGL_NAMES: &[&str] = &["libEGL.so.1"];

/// virglrenderer and the EGL state it runs on.
struct Inner {
    virgl: VirglFunctions,
    /// With Venus: started with it, and every function it needs there.
    blobs: Option<BlobFunctions>,
    functions: GlFunctions,
    /// The primary context's framebuffer for reading resources back.
    framebuffer: u32,
    /// Boxed: virglrenderer keeps pointers to both.
    gl: Box<Gl>,
    _callbacks: Box<Callbacks>,
    description: String,
    /// The backing handed to each resource, which is ours to free.
    backings: HashMap<u32, Box<[libc::iovec]>>,
    /// Fences made and not yet retired, oldest first.
    fences: VecDeque<u64>,
    /// The same for each context's rings.
    ring_fences: HashMap<(u32, u8), VecDeque<u64>>,
    /// The last fence of each ring of a context destroyed with fences
    /// pending, which the next poll counts done (`destroy_context`).
    dropped_rings: Vec<(Timeline, u64)>,
    /// Each context virglrenderer has, with its capability set.
    contexts: HashMap<u32, u32>,
    /// Resources OpenGL may hold: made by virgl, or attached to a virgl
    /// context (which may give it a texture). Once the GPU is lost they stay.
    gl_resources: HashSet<u32>,
    _libraries: [Library; 2],
}

impl Inner {
    /// Loads the libraries and starts virglrenderer, with Venus if asked and
    /// it can.
    fn start(venus: bool) -> Result<Self> {
        let egl_library = Library::open(&library_names("CRATE_EGL", EGL_NAMES))?;
        let virgl_library = Library::open(&library_names("CRATE_VIRGLRENDERER", VIRGL_NAMES))?;
        let egl = EglFunctions::load(|name| egl_library.symbol(name))?;
        let virgl = VirglFunctions::load(|name| virgl_library.symbol(name))?;
        let blobs = if venus {
            match BlobFunctions::load(|name| virgl_library.symbol(name)) {
                Ok(f) => Some(f),
                Err(e) => {
                    warn!("virgl: no Venus: {e}");
                    None
                }
            }
        } else {
            None
        };
        if let Ok(set_log) = virgl_library.symbol("virgl_set_log_callback") {
            // SAFETY: virglrenderer's function of that name.
            let set_log = unsafe { std::mem::transmute::<*mut c_void, SetLogCallback>(set_log) };
            // SAFETY: a callback valid for the life of the process.
            unsafe { set_log(Some(log_message), ptr::null_mut(), None) };
        }

        let (display, platform) = open_display(&egl)?;
        let (mut major, mut minor) = (0, 0);
        // SAFETY: a display from EGL and two out-parameters.
        if unsafe { (egl.eglInitialize)(display, &mut major, &mut minor) } == 0 {
            // SAFETY: as above.
            let error = unsafe { (egl.eglGetError)() };
            return Err(Error::Unsupported(format!("eglInitialize: {error:#x}")));
        }
        let query = |name: i32| {
            // SAFETY: an initialized display.
            let s = unsafe { (egl.eglQueryString)(display, name) };
            if s.is_null() {
                String::new()
            } else {
                // SAFETY: EGL returns a C string.
                unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
            }
        };
        let extensions = query(EGL_EXTENSIONS);
        debug!(
            "EGL {major}.{minor} from {}: {extensions}",
            query(EGL_VENDOR)
        );
        // SAFETY: a plain EGL call.
        unsafe { (egl.eglBindAPI)(EGL_OPENGL_ES_API) };
        let config_attribs = [
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_ES3_BIT,
            EGL_SURFACE_TYPE,
            EGL_PBUFFER_BIT,
            EGL_RED_SIZE,
            8,
            EGL_GREEN_SIZE,
            8,
            EGL_BLUE_SIZE,
            8,
            EGL_ALPHA_SIZE,
            8,
            EGL_NONE,
        ];
        let mut config = ptr::null_mut();
        let mut count = 0;
        // SAFETY: an initialized display, attributes ending in EGL_NONE, room
        // for one config.
        let chose = unsafe {
            (egl.eglChooseConfig)(display, config_attribs.as_ptr(), &mut config, 1, &mut count)
        };
        if chose == 0 || count == 0 {
            return Err(Error::Unsupported("no EGL config for OpenGL ES 3".into()));
        }
        let mut gl = Box::new(Gl {
            egl,
            display,
            config,
            primary: ptr::null_mut(),
            surface: ptr::null_mut(),
            retired: RefCell::new(Vec::new()),
            retired_rings: RefCell::new(Vec::new()),
            debug: std::env::var_os("CRATE_GL_DEBUG").is_some(),
        });
        if !extensions
            .split(' ')
            .any(|e| e == "EGL_KHR_surfaceless_context")
        {
            let attribs = [EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE];
            // SAFETY: an initialized display and its config.
            gl.surface =
                unsafe { (gl.egl.eglCreatePbufferSurface)(display, config, attribs.as_ptr()) };
            if gl.surface.is_null() {
                return Err(Error::Unsupported(format!("no surface: {}", gl.error())));
            }
        }
        gl.primary = [(3, 2), (3, 1), (3, 0)]
            .iter()
            .map(|&(major, minor)| gl.create_context(ptr::null_mut(), major, minor))
            .find(|c| !c.is_null())
            .ok_or_else(|| Error::Unsupported(format!("no OpenGL ES 3 context: {}", gl.error())))?;
        if !gl.make_current(gl.primary) {
            return Err(Error::Unsupported(format!(
                "eglMakeCurrent: {}",
                gl.error()
            )));
        }
        let functions = GlFunctions::load(|name| gl.egl.proc(name))?;
        let renderer = gl_string(&functions, GL_RENDERER);
        let version = gl_string(&functions, GL_VERSION);
        let mut framebuffer = 0;
        // SAFETY: the primary context is current.
        unsafe { (functions.glGenFramebuffers)(1, &mut framebuffer) };

        let mut callbacks = Box::new(Callbacks {
            version: VIRGL_RENDERER_CALLBACKS_VERSION,
            write_fence,
            create_gl_context,
            destroy_gl_context,
            make_current,
            get_drm_fd: None,
            write_context_fence: Some(write_context_fence),
            get_server_fd: None,
            get_egl_display,
        });
        let cookie = &*gl as *const Gl as *mut c_void;
        let mut blobs = blobs;
        let mut flags = VIRGL_RENDERER_USE_GLES;
        if blobs.is_some() {
            flags |= VIRGL_RENDERER_VENUS | VIRGL_RENDERER_RENDER_SERVER;
        }
        // SAFETY: the cookie and callbacks are boxed and live as long as the
        // renderer, which cleans up before dropping them.
        let mut status = unsafe { (virgl.virgl_renderer_init)(cookie, flags, &mut *callbacks) };
        if status != 0 && blobs.is_some() {
            warn!("virgl: virgl_renderer_init with Venus failed ({status}); trying without");
            blobs = None;
            // SAFETY: as above.
            status = unsafe {
                (virgl.virgl_renderer_init)(cookie, VIRGL_RENDERER_USE_GLES, &mut *callbacks)
            };
        }
        if status != 0 {
            gl.make_current(ptr::null_mut());
            // SAFETY: the context made above.
            unsafe { (gl.egl.eglDestroyContext)(display, gl.primary) };
            return Err(Error::Unsupported(format!(
                "virgl_renderer_init failed ({status})"
            )));
        }
        let venus_up = blobs.is_some() && {
            let (mut version, mut size) = (0, 0);
            // SAFETY: two out-parameters.
            unsafe { (virgl.virgl_renderer_get_cap_set)(CAPSET_VENUS, &mut version, &mut size) };
            size > 0
        };
        if blobs.is_some() && !venus_up {
            warn!("virgl: Venus started but has no capability set (no Vulkan driver?)");
        }
        Ok(Inner {
            virgl,
            blobs: blobs.filter(|_| venus_up),
            functions,
            framebuffer,
            gl,
            _callbacks: callbacks,
            description: format!(
                "virglrenderer{}, ANGLE {platform}: {renderer}, {version}",
                if venus_up { " with Venus" } else { "" }
            ),
            backings: HashMap::new(),
            fences: VecDeque::new(),
            ring_fences: HashMap::new(),
            dropped_rings: Vec::new(),
            contexts: HashMap::new(),
            gl_resources: HashSet::new(),
            _libraries: [egl_library, virgl_library],
        })
    }

    /// Whether `context` is a Venus context, which needs no OpenGL. Once the
    /// GPU is lost any other is left alone: a virgl context, or one
    /// virglrenderer doesn't have.
    fn venus_context(&self, context: u32) -> bool {
        self.contexts.get(&context) == Some(&CAPSET_VENUS)
    }

    /// Whether a call for `context` would run virglrenderer's GL code on a
    /// lost GPU.
    fn gl_lost(&self, context: u32) -> bool {
        lost() && !self.venus_context(context)
    }

    fn detach(&mut self, resource: u32) {
        if self.backings.contains_key(&resource) {
            let (mut iov, mut count) = (ptr::null_mut(), 0);
            // SAFETY: the resource has the backing this module attached,
            // freed below once virglrenderer has let go of it.
            unsafe {
                (self.virgl.virgl_renderer_resource_detach_iov)(
                    resource as c_int,
                    &mut iov,
                    &mut count,
                )
            };
            self.backings.remove(&resource);
        }
    }
}

/// A string from the current context.
fn gl_string(gl: &GlFunctions, name: u32) -> String {
    // SAFETY: a context is current.
    let s = unsafe { (gl.glGetString)(name) };
    if s.is_null() {
        String::new()
    } else {
        // SAFETY: GL returns a C string.
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

/// The display: ANGLE on the platform asked for, or EGL's default.
fn open_display(egl: &EglFunctions) -> Result<(EglDisplay, &'static str)> {
    let wanted = std::env::var("CRATE_ANGLE_PLATFORM").unwrap_or_default();
    let angle_env = std::env::var_os("ANGLE_DEFAULT_PLATFORM").is_some();
    let platform = match wanted.as_str() {
        "metal" => Some((EGL_PLATFORM_ANGLE_TYPE_METAL_ANGLE, "Metal")),
        "default" => None,
        "vulkan" => Some((EGL_PLATFORM_ANGLE_TYPE_VULKAN_ANGLE, "Vulkan")),
        _ if angle_env => None,
        _ => Some((EGL_PLATFORM_ANGLE_TYPE_VULKAN_ANGLE, "Vulkan")),
    };
    if let Some((kind, name)) = platform {
        if let Ok(get) = egl.proc("eglGetPlatformDisplayEXT") {
            type GetPlatformDisplay =
                unsafe extern "C" fn(u32, *mut c_void, *const i32) -> EglDisplay;
            // SAFETY: EGL_EXT_platform_base's signature, whose attributes are
            // EGLint (EGL 1.5's eglGetPlatformDisplay takes EGLAttrib).
            let get = unsafe { std::mem::transmute::<*mut c_void, GetPlatformDisplay>(get) };
            let attribs = [EGL_PLATFORM_ANGLE_TYPE_ANGLE, kind, EGL_NONE];
            // SAFETY: ANGLE's platform with attributes ending in EGL_NONE.
            let display =
                unsafe { get(EGL_PLATFORM_ANGLE_ANGLE, ptr::null_mut(), attribs.as_ptr()) };
            if !display.is_null() {
                return Ok((display, name));
            }
            warn!("virgl: ANGLE has no {name} display; trying EGL's default");
        }
    }
    // SAFETY: EGL_DEFAULT_DISPLAY.
    let display = unsafe { (egl.eglGetDisplay)(ptr::null_mut()) };
    if display.is_null() {
        // SAFETY: a plain EGL call.
        let error = unsafe { (egl.eglGetError)() };
        if error != EGL_SUCCESS {
            return Err(Error::Unsupported(format!("no EGL display: {error:#x}")));
        }
        return Err(Error::Unsupported("no EGL display".into()));
    }
    Ok((
        display,
        if angle_env {
            "(ANGLE_DEFAULT_PLATFORM)"
        } else {
            "default"
        },
    ))
}

impl Inner {
    /// Leaves the renderer ready for another machine, on another thread:
    /// every guest context and resource gone, no context current here.
    fn park(&mut self) -> Parked {
        self.reset();
        let current = self.gl.current();
        self.gl.make_current(ptr::null_mut());
        // SAFETY: a plain EGL call; this thread is done with EGL.
        unsafe { (self.gl.egl.eglReleaseThread)() };
        Parked(current)
    }

    /// Whether the primary context still works: whether it can be made
    /// current, and a GL call on it does not say the context was lost (a lost
    /// context can still be made current). False marks the GPU lost if it was.
    fn alive(&self) -> bool {
        if lost() {
            return false;
        }
        let gl = &self.gl;
        let previous = gl.current();
        let switch = previous.0 != gl.primary;
        if !switch || gl.make_current(gl.primary) {
            let f = &self.functions;
            // SAFETY: plain GL queries, with the primary current. `read`
            // takes its own errors on the primary, so the one to see here is
            // the one a lost context gives every call.
            let error = unsafe {
                (f.glGetString)(GL_VERSION);
                (f.glGetError)()
            };
            if error == GL_CONTEXT_LOST {
                lose();
            }
        } else {
            let error = gl.error();
            if !lost() {
                warn!("virgl: eglMakeCurrent(primary): {error}");
            }
        }
        if switch {
            gl.restore(previous);
        }
        !lost()
    }

    /// Takes the renderer up on this thread: what was current when it was
    /// parked is current again, as virglrenderer believes.
    fn resume(&mut self, parked: Parked) {
        self.gl.restore(parked.0);
        self.gl.retired.borrow_mut().clear();
        self.gl.retired_rings.borrow_mut().clear();
    }
}

/// What was current when a renderer was parked.
struct Parked((EglContext, EglSurface, EglSurface));

/// A parked renderer, waiting for the next machine.
struct Kept(Inner, Parked);

// SAFETY: a kept renderer is used by no thread: it was parked with no context
// current, and the thread that takes it resumes it before any use.
unsafe impl Send for Kept {}

/// virglrenderer stays for the life of the process once started:
/// virgl_renderer_cleanup waits for the thread of its render server, which
/// this build starts even without venus and which never finishes, so freeing
/// a machine would hang. A machine's renderer is parked here instead, and the
/// next machine gets it back.
static KEPT: std::sync::Mutex<Option<Kept>> = std::sync::Mutex::new(None);

/// The renderer a virtio-gpu uses: virglrenderer, started on the first use
/// and kept afterwards.
pub struct Virgl {
    inner: Option<Inner>,
    /// The guest is offered Venus.
    venus: bool,
}

impl Virgl {
    /// With `venus`, the guest is offered Vulkan as well when virglrenderer
    /// has it. virglrenderer itself starts with Venus whenever it can, for
    /// every machine: it starts once per process, and a machine that has
    /// Venus off must not leave every later one without it. A machine
    /// without it only has the capability set hidden (`capsets`).
    pub fn new(venus: bool) -> Result<Self> {
        if lost() {
            return Err(Error::Unsupported(GPU_LOST.into()));
        }
        let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner()).take();
        let inner = match kept {
            Some(Kept(mut inner, parked)) => {
                inner.resume(parked);
                if !inner.alive() {
                    let parked = inner.park();
                    *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Kept(inner, parked));
                    return Err(Error::Unsupported(GPU_LOST.into()));
                }
                if venus && inner.blobs.is_none() {
                    warn!("virgl: Venus didn't start in this process, so it has none now");
                }
                inner
            }
            None => Inner::start(true)?,
        };
        let venus = venus && inner.blobs.is_some();
        Ok(Virgl {
            inner: Some(inner),
            venus,
        })
    }

    fn inner(&mut self) -> &mut Inner {
        self.inner.as_mut().expect("a renderer")
    }
}

impl Drop for Virgl {
    fn drop(&mut self) {
        if let Some(mut inner) = self.inner.take() {
            let parked = inner.park();
            *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Kept(inner, parked));
        }
    }
}

fn status(what: &str, code: c_int) -> RendererResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{what}: {code}"))
    }
}

impl Renderer for Virgl {
    fn description(&self) -> String {
        self.inner
            .as_ref()
            .map(|i| i.description.clone())
            .unwrap_or_default()
    }

    fn capsets(&self) -> Vec<Capset> {
        let mut capsets = self.inner.as_ref().map(Inner::capsets).unwrap_or_default();
        if !self.venus {
            capsets.retain(|c| c.id != CAPSET_VENUS);
        }
        capsets
    }

    fn fill_capset(&mut self, id: u32, version: u32, out: &mut [u8]) {
        self.inner().fill_capset(id, version, out)
    }

    fn create_context(&mut self, context: u32, name: &[u8]) -> RendererResult<()> {
        self.inner().create_context(context, name)
    }

    fn create_context_of(&mut self, context: u32, capset: u32, name: &[u8]) -> RendererResult<()> {
        if capset == CAPSET_VENUS && !self.venus {
            return Err("no Venus".into());
        }
        self.inner().create_context_of(context, capset, name)
    }

    fn destroy_context(&mut self, context: u32) {
        self.inner().destroy_context(context)
    }

    fn attach_resource(&mut self, context: u32, resource: u32) {
        self.inner().attach_resource(context, resource)
    }

    fn detach_resource(&mut self, context: u32, resource: u32) {
        self.inner().detach_resource(context, resource)
    }

    fn create_resource(&mut self, resource: &Resource3d) -> RendererResult<()> {
        self.inner().create_resource(resource)
    }

    fn destroy_resource(&mut self, resource: u32) {
        self.inner().destroy_resource(resource)
    }

    unsafe fn attach_backing(
        &mut self,
        resource: u32,
        backing: Vec<HostSlice>,
    ) -> RendererResult<()> {
        // SAFETY: the caller's promise, passed on.
        unsafe { self.inner().attach_backing(resource, backing) }
    }

    fn detach_backing(&mut self, resource: u32) {
        self.inner().detach_backing(resource)
    }

    unsafe fn create_blob(&mut self, blob: &Blob, backing: Vec<HostSlice>) -> RendererResult<()> {
        // SAFETY: the caller's promise, passed on.
        unsafe { self.inner().create_blob(blob, backing) }
    }

    fn map_blob(&mut self, resource: u32) -> RendererResult<BlobMap> {
        self.inner().map_blob(resource)
    }

    fn unmap_blob(&mut self, resource: u32) {
        self.inner().unmap_blob(resource)
    }

    fn transfer_to_host(&mut self, transfer: &Transfer) -> RendererResult<()> {
        self.inner().transfer_to_host(transfer)
    }

    fn transfer_from_host(&mut self, transfer: &Transfer) -> RendererResult<()> {
        self.inner().transfer_from_host(transfer)
    }

    fn submit(&mut self, context: u32, commands: &mut [u32]) -> RendererResult<()> {
        self.inner().submit(context, commands)
    }

    fn create_fence(&mut self, fence: u64, context: u32, timeline: Timeline) -> RendererResult<()> {
        self.inner().create_fence(fence, context, timeline)
    }

    fn poll(&mut self) -> Vec<(Timeline, u64)> {
        self.inner().poll()
    }

    fn read(
        &mut self,
        resource: u32,
        rect: Rect,
        out: &mut [u8],
        stride: u32,
    ) -> RendererResult<()> {
        self.inner().read(resource, rect, out, stride)
    }

    fn cursor_image(&mut self, resource: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.inner().cursor_image(resource)
    }

    fn reset(&mut self) {
        self.inner().reset()
    }
}

/// The renderer's work, which `Virgl` passes on.
impl Inner {
    fn capsets(&self) -> Vec<Capset> {
        [CAPSET_VIRGL, CAPSET_VIRGL2, CAPSET_VENUS]
            .iter()
            .filter(|&&id| id != CAPSET_VENUS || self.blobs.is_some())
            .filter_map(|&id| {
                let (mut max_version, mut max_size) = (0, 0);
                // SAFETY: two out-parameters.
                unsafe {
                    (self.virgl.virgl_renderer_get_cap_set)(id, &mut max_version, &mut max_size)
                };
                (max_size > 0).then_some(Capset {
                    id,
                    max_version,
                    max_size,
                })
            })
            .collect()
    }

    fn fill_capset(&mut self, id: u32, version: u32, out: &mut [u8]) {
        // Filling a virgl set asks OpenGL. A lost GPU's sets stay empty, and
        // the guest has no OpenGL to try.
        if lost() && id != CAPSET_VENUS {
            return;
        }
        let (mut max_version, mut max_size) = (0, 0);
        // SAFETY: two out-parameters.
        unsafe { (self.virgl.virgl_renderer_get_cap_set)(id, &mut max_version, &mut max_size) };
        if max_size as usize > out.len() || max_size == 0 {
            return;
        }
        // SAFETY: `out` holds the set's max_size bytes.
        unsafe { (self.virgl.virgl_renderer_fill_caps)(id, version, out.as_mut_ptr().cast()) };
    }

    fn create_context(&mut self, context: u32, name: &[u8]) -> RendererResult<()> {
        if lost() {
            return Err(GPU_LOST.into());
        }
        // virglrenderer makes the new context's GL context current to set it
        // up, yet goes on believing the one before is current: the next
        // command for the earlier context would then run in the new GL
        // context, which has none of its vertex arrays and framebuffers. So
        // whatever was current goes back.
        let previous = self.gl.current();
        // SAFETY: a name of that many bytes.
        let code = unsafe {
            (self.virgl.virgl_renderer_context_create)(
                context,
                name.len() as u32,
                name.as_ptr().cast(),
            )
        };
        self.gl.restore(previous);
        status("context_create", code)?;
        self.contexts.insert(context, CAPSET_VIRGL);
        Ok(())
    }

    fn create_context_of(&mut self, context: u32, capset: u32, name: &[u8]) -> RendererResult<()> {
        let blobs = self.blobs.as_ref().ok_or("no contexts by capability set")?;
        // Venus has devices of its own; the virgl capability sets need GL.
        if lost() && capset != CAPSET_VENUS {
            return Err(GPU_LOST.into());
        }
        // As for create_context: what was current goes back.
        let previous = self.gl.current();
        // SAFETY: a name of that many bytes.
        let code = unsafe {
            (blobs.virgl_renderer_context_create_with_flags)(
                context,
                capset & VIRGL_RENDERER_CONTEXT_FLAG_CAPSET_ID_MASK,
                name.len() as u32,
                name.as_ptr().cast(),
            )
        };
        self.gl.restore(previous);
        status("context_create_with_flags", code)?;
        self.contexts
            .insert(context, capset & VIRGL_RENDERER_CONTEXT_FLAG_CAPSET_ID_MASK);
        Ok(())
    }

    fn destroy_context(&mut self, context: u32) {
        // virglrenderer frees a context's pending fences without retiring
        // them (proxy_context_destroy), so they are done now: else the guest
        // waits for them forever, holding what they used, and the device
        // keeps polling.
        let rings: Vec<u8> = self
            .ring_fences
            .keys()
            .filter(|&&(c, _)| c == context)
            .map(|&(_, ring)| ring)
            .collect();
        for ring in rings {
            if let Some(last) = self
                .ring_fences
                .remove(&(context, ring))
                .and_then(|q| q.back().copied())
            {
                self.dropped_rings
                    .push((Timeline::Ring { context, ring }, last));
            }
        }
        // Destroying a virgl context deletes its GL objects: on a lost GPU it
        // stays, and so does its id.
        if self.gl_lost(context) {
            return;
        }
        self.contexts.remove(&context);
        // SAFETY: virglrenderer checks the id.
        unsafe { (self.virgl.virgl_renderer_context_destroy)(context) };
    }

    fn attach_resource(&mut self, context: u32, resource: u32) {
        if !self.venus_context(context) {
            if lost() {
                return;
            }
            self.gl_resources.insert(resource);
        }
        // SAFETY: virglrenderer checks both ids.
        unsafe {
            (self.virgl.virgl_renderer_ctx_attach_resource)(context as c_int, resource as c_int)
        };
    }

    fn detach_resource(&mut self, context: u32, resource: u32) {
        // A virgl context may let go of the resource's last GL object.
        if self.gl_lost(context) {
            return;
        }
        // SAFETY: as above.
        unsafe {
            (self.virgl.virgl_renderer_ctx_detach_resource)(context as c_int, resource as c_int)
        };
    }

    fn create_resource(&mut self, r: &Resource3d) -> RendererResult<()> {
        if lost() {
            return Err(GPU_LOST.into());
        }
        let mut args = VirglResourceArgs {
            handle: r.id,
            target: r.target,
            format: r.format,
            bind: r.bind,
            width: r.width,
            height: r.height,
            depth: r.depth,
            array_size: r.array_size,
            last_level: r.last_level,
            nr_samples: r.nr_samples,
            flags: r.flags,
        };
        // SAFETY: valid arguments and no backing yet.
        let code =
            unsafe { (self.virgl.virgl_renderer_resource_create)(&mut args, ptr::null_mut(), 0) };
        status("resource_create", code)?;
        self.gl_resources.insert(r.id);
        Ok(())
    }

    fn destroy_resource(&mut self, resource: u32) {
        self.detach(resource);
        // Freeing it deletes its GL objects: on a lost GPU it stays, and so
        // does its id. Any other resource has none, in any context.
        if lost() && self.gl_resources.contains(&resource) {
            return;
        }
        self.gl_resources.remove(&resource);
        // SAFETY: virglrenderer checks the id.
        unsafe { (self.virgl.virgl_renderer_resource_unref)(resource) };
    }

    unsafe fn attach_backing(
        &mut self,
        resource: u32,
        backing: Vec<HostSlice>,
    ) -> RendererResult<()> {
        self.detach(resource);
        let mut iov: Box<[libc::iovec]> = backing
            .iter()
            .map(|s| libc::iovec {
                iov_base: s.ptr.cast(),
                iov_len: s.len,
            })
            .collect();
        // SAFETY: the caller keeps the slices valid until detach; the iovec
        // array is kept in `backings` until then.
        let code = unsafe {
            (self.virgl.virgl_renderer_resource_attach_iov)(
                resource as c_int,
                iov.as_mut_ptr(),
                iov.len() as c_int,
            )
        };
        status("attach_iov", code)?;
        self.backings.insert(resource, iov);
        Ok(())
    }

    fn detach_backing(&mut self, resource: u32) {
        self.detach(resource);
    }

    unsafe fn create_blob(&mut self, blob: &Blob, backing: Vec<HostSlice>) -> RendererResult<()> {
        // Host memory comes from the blob's context, which for virgl is GL.
        let gl = blob.mem != BLOB_MEM_GUEST && !self.venus_context(blob.context);
        if gl && lost() {
            return Err(GPU_LOST.into());
        }
        let blobs = self.blobs.as_ref().ok_or("no blob resources")?;
        let iov: Box<[libc::iovec]> = backing
            .iter()
            .map(|s| libc::iovec {
                iov_base: s.ptr.cast(),
                iov_len: s.len,
            })
            .collect();
        let args = BlobArgs {
            res_handle: blob.id,
            ctx_id: blob.context,
            blob_mem: blob.mem,
            blob_flags: blob.flags,
            blob_id: blob.blob_id,
            size: blob.size,
            iovecs: if iov.is_empty() {
                ptr::null()
            } else {
                iov.as_ptr()
            },
            num_iovs: iov.len() as u32,
        };
        // SAFETY: valid arguments; the caller keeps the slices valid until the
        // resource goes, and the iovec array is kept in `backings` until then.
        let code = unsafe { (blobs.virgl_renderer_resource_create_blob)(&args) };
        status("resource_create_blob", code)?;
        if !iov.is_empty() {
            self.backings.insert(blob.id, iov);
        }
        if gl {
            self.gl_resources.insert(blob.id);
        }
        Ok(())
    }

    fn map_blob(&mut self, resource: u32) -> RendererResult<BlobMap> {
        // A GL buffer is mapped with OpenGL.
        if lost() && self.gl_resources.contains(&resource) {
            return Err(GPU_LOST.into());
        }
        let blobs = self.blobs.as_ref().ok_or("no blob resources")?;
        let (mut map, mut len) = (ptr::null_mut(), 0u64);
        // SAFETY: two out-parameters.
        let code = unsafe { (blobs.virgl_renderer_resource_map)(resource, &mut map, &mut len) };
        status("resource_map", code)?;
        if map.is_null() || len == 0 {
            // SAFETY: undoing the map just made.
            unsafe { (blobs.virgl_renderer_resource_unmap)(resource) };
            return Err(format!("resource {resource} mapped to nothing"));
        }
        let mut info = 0u32;
        // SAFETY: an out-parameter.
        let code = unsafe { (blobs.virgl_renderer_resource_get_map_info)(resource, &mut info) };
        let caching = if code == 0 {
            info & VIRGL_RENDERER_MAP_CACHE_MASK
        } else {
            MAP_CACHE_CACHED
        };
        Ok(BlobMap {
            ptr: map.cast(),
            len,
            caching,
        })
    }

    fn unmap_blob(&mut self, resource: u32) {
        // As for map_blob: a lost GPU's GL buffer stays mapped.
        if lost() && self.gl_resources.contains(&resource) {
            return;
        }
        if let Some(blobs) = &self.blobs {
            // SAFETY: virglrenderer checks the id.
            unsafe { (blobs.virgl_renderer_resource_unmap)(resource) };
        }
    }

    fn transfer_to_host(&mut self, t: &Transfer) -> RendererResult<()> {
        if lost() {
            return Err(GPU_LOST.into());
        }
        let mut region = t.region;
        // SAFETY: no iovec: the resource's attached backing is used.
        let code = unsafe {
            (self.virgl.virgl_renderer_transfer_write_iov)(
                t.resource,
                t.context,
                t.level as c_int,
                t.stride,
                t.layer_stride,
                &mut region,
                t.offset,
                ptr::null_mut(),
                0,
            )
        };
        status("transfer_write", code)
    }

    fn transfer_from_host(&mut self, t: &Transfer) -> RendererResult<()> {
        if lost() {
            return Err(GPU_LOST.into());
        }
        let mut region = t.region;
        // SAFETY: as above.
        let code = unsafe {
            (self.virgl.virgl_renderer_transfer_read_iov)(
                t.resource,
                t.context,
                t.level,
                t.stride,
                t.layer_stride,
                &mut region,
                t.offset,
                ptr::null_mut(),
                0,
            )
        };
        status("transfer_read", code)
    }

    fn submit(&mut self, context: u32, commands: &mut [u32]) -> RendererResult<()> {
        if self.gl_lost(context) {
            return Err(GPU_LOST.into());
        }
        // SAFETY: a 4-byte-aligned buffer of that many words.
        let code = unsafe {
            (self.virgl.virgl_renderer_submit_cmd)(
                commands.as_mut_ptr().cast(),
                context as c_int,
                commands.len() as c_int,
            )
        };
        status("submit_cmd", code)
    }

    fn create_fence(&mut self, fence: u64, context: u32, timeline: Timeline) -> RendererResult<()> {
        if let Timeline::Ring { context, ring } = timeline {
            let blobs = self.blobs.as_ref().ok_or("no fences on rings")?;
            // A virgl context fences with OpenGL. On a lost GPU its fences
            // retire at the next poll.
            if !self.gl_lost(context) {
                // SAFETY: a plain call.
                let code = unsafe {
                    (blobs.virgl_renderer_context_create_fence)(context, 0, ring as u32, fence)
                };
                status("context_create_fence", code)?;
            }
            self.ring_fences
                .entry((context, ring))
                .or_default()
                .push_back(fence);
            return Ok(());
        }
        // Nothing will run on a lost GPU: the fence retires at the next poll.
        if lost() {
            self.fences.push_back(fence);
            return Ok(());
        }
        // virglrenderer's fences are 32 bits; poll matches them back up.
        // SAFETY: a plain call.
        let code =
            unsafe { (self.virgl.virgl_renderer_create_fence)(fence as u32 as c_int, context) };
        status("create_fence", code)?;
        self.fences.push_back(fence);
        Ok(())
    }

    fn poll(&mut self) -> Vec<(Timeline, u64)> {
        let mut done = std::mem::take(&mut self.dropped_rings);
        if lost() {
            // Every fence on the device's timeline is done: nothing more will
            // run, and the guest must not wait for it.
            done.extend(self.fences.drain(..).map(|f| (Timeline::Device, f)));
        } else {
            // SAFETY: a plain call; it may call write_fence.
            unsafe { (self.virgl.virgl_renderer_poll)() };
        }
        if lost() {
            // Nothing more runs in a virgl context: each ring's fences are
            // done, and the last retires the ones before it.
            let rings: Vec<(u32, u8)> = self
                .ring_fences
                .keys()
                .filter(|&&(c, _)| !self.venus_context(c))
                .copied()
                .collect();
            for (context, ring) in rings {
                let queue = self.ring_fences.remove(&(context, ring));
                if let Some(last) = queue.and_then(|q| q.back().copied()) {
                    done.push((Timeline::Ring { context, ring }, last));
                }
            }
        }
        if let Some(blobs) = &self.blobs {
            let mut contexts: Vec<u32> = self.ring_fences.keys().map(|&(c, _)| c).collect();
            contexts.sort_unstable();
            contexts.dedup();
            for context in contexts {
                // SAFETY: a plain call; it may call write_context_fence.
                unsafe { (blobs.virgl_renderer_context_poll)(context) };
            }
        }
        let retired = std::mem::take(&mut *self.gl.retired.borrow_mut());
        for low in retired {
            // In order: everything up to the one retired.
            if !self.fences.iter().any(|&f| f as u32 == low) {
                continue;
            }
            while let Some(f) = self.fences.pop_front() {
                done.push((Timeline::Device, f));
                if f as u32 == low {
                    break;
                }
            }
        }
        let rings = std::mem::take(&mut *self.gl.retired_rings.borrow_mut());
        for (context, ring, fence) in rings {
            let Ok(ring) = u8::try_from(ring) else {
                continue;
            };
            let key = (context, ring);
            let Some(queue) = self.ring_fences.get_mut(&key) else {
                continue;
            };
            if !queue.contains(&fence) {
                continue;
            }
            while let Some(f) = queue.pop_front() {
                if f == fence {
                    break;
                }
            }
            // The device retires the earlier ones with it.
            done.push((Timeline::Ring { context, ring }, fence));
            if queue.is_empty() {
                self.ring_fences.remove(&key);
            }
        }
        done
    }

    fn read(
        &mut self,
        resource: u32,
        rect: Rect,
        out: &mut [u8],
        stride: u32,
    ) -> RendererResult<()> {
        if lost() {
            return Err(GPU_LOST.into());
        }
        let mut info = ResourceInfo::default();
        // SAFETY: an out-parameter of the right type.
        let code =
            unsafe { (self.virgl.virgl_renderer_resource_get_info)(resource as c_int, &mut info) };
        status("resource_get_info", code)?;
        if info.tex_id == 0 {
            return Err(format!("resource {resource} has no texture"));
        }
        let gl = &self.gl;
        let f = &self.functions;
        // virglrenderer keeps track of which of its contexts is current, so
        // whatever was current goes back afterwards.
        let previous = gl.current();
        if !gl.make_current(gl.primary) {
            return Err(format!("eglMakeCurrent: {}", gl.error()));
        }
        // SAFETY: the primary context is current, its framebuffer reads the
        // resource's texture (shared with virglrenderer's contexts), and
        // `out` holds the rows at `stride`.
        let result = unsafe {
            (f.glBindFramebuffer)(GL_READ_FRAMEBUFFER, self.framebuffer);
            (f.glFramebufferTexture2D)(
                GL_READ_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                info.tex_id,
                0,
            );
            let complete = (f.glCheckFramebufferStatus)(GL_READ_FRAMEBUFFER);
            let result = if complete != GL_FRAMEBUFFER_COMPLETE {
                Err(format!("framebuffer status {complete:#x}"))
            } else {
                (f.glPixelStorei)(GL_PACK_ALIGNMENT, 4);
                (f.glPixelStorei)(GL_PACK_ROW_LENGTH, (stride / 4) as i32);
                (f.glReadPixels)(
                    rect.x as i32,
                    rect.y as i32,
                    rect.width as i32,
                    rect.height as i32,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    out.as_mut_ptr().cast(),
                );
                (f.glPixelStorei)(GL_PACK_ROW_LENGTH, 0);
                match (f.glGetError)() {
                    0 => Ok(()),
                    e => Err(format!("glReadPixels: GL error {e:#x}")),
                }
            };
            (f.glFramebufferTexture2D)(
                GL_READ_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                0,
                0,
            );
            (f.glBindFramebuffer)(GL_READ_FRAMEBUFFER, 0);
            result
        };
        gl.restore(previous);
        result
    }

    fn cursor_image(&mut self, resource: u32) -> Option<(u32, u32, Vec<u8>)> {
        if lost() {
            return None;
        }
        let (mut width, mut height) = (0, 0);
        // Reading the cursor back leaves another context current than the one
        // virglrenderer believes is, and its next command then runs in the
        // wrong context (whose vertex arrays it does not have). Whatever was
        // current goes back.
        let previous = self.gl.current();
        // SAFETY: two out-parameters; the data is malloc'd for the caller.
        let data = unsafe {
            (self.virgl.virgl_renderer_get_cursor_data)(resource, &mut width, &mut height)
        };
        self.gl.restore(previous);
        if data.is_null() {
            return None;
        }
        let len = width as usize * height as usize * 4;
        // SAFETY: width x height pixels of 4 bytes, then freed as asked.
        let pixels = unsafe { std::slice::from_raw_parts(data as *const u8, len) }.to_vec();
        // SAFETY: as above.
        unsafe { libc::free(data) };
        Some((width, height, pixels))
    }

    fn reset(&mut self) {
        let resources: Vec<u32> = self.backings.keys().copied().collect();
        for resource in resources {
            self.detach(resource);
        }
        self.fences.clear();
        self.ring_fences.clear();
        self.dropped_rings.clear();
        self.gl.retired.borrow_mut().clear();
        self.gl.retired_rings.borrow_mut().clear();
        // Resetting makes virglrenderer's host context again, which a lost
        // GPU cannot: it would be left NULL, and the next reset crash. So
        // the GPU is checked first, and a lost one is not reset. Its Venus
        // contexts go one by one; the virgl ones stay (see destroy_context).
        if !self.alive() {
            let venus: Vec<u32> = self
                .contexts
                .keys()
                .copied()
                .filter(|&c| self.venus_context(c))
                .collect();
            for context in venus {
                self.destroy_context(context);
            }
            return;
        }
        // SAFETY: a plain call.
        unsafe { (self.virgl.virgl_renderer_reset)() };
        self.contexts.clear();
        self.gl_resources.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a real virglrenderer with Venus and a Vulkan driver, which
    /// CRATE_VIRGLRENDERER and CRATE_EGL name (and DYLD_LIBRARY_PATH finds
    /// MoltenVK for): `cargo test -p crate-host -- --ignored venus`.
    #[test]
    #[ignore]
    fn venus_starts_with_its_capability_set_contexts_and_ring_fences() {
        let mut r = Virgl::new(true).expect("virglrenderer");
        eprintln!("{}", r.description());
        let capsets = r.capsets();
        eprintln!("{capsets:?}");
        let venus = capsets
            .iter()
            .find(|c| c.id == CAPSET_VENUS)
            .expect("a Venus capability set");
        let mut caps = vec![0u8; venus.max_size as usize];
        r.fill_capset(CAPSET_VENUS, venus.max_version, &mut caps);
        assert!(caps.iter().any(|&b| b != 0), "filled");
        r.create_context_of(1, CAPSET_VENUS, b"smoke")
            .expect("a Venus context");
        assert!(r.create_context_of(2, 99, b"no").is_err());
        let ring = Timeline::Ring {
            context: 1,
            ring: 0,
        };
        r.create_fence(7, 1, ring).expect("a ring fence");
        r.create_fence(8, 1, ring).expect("another");
        let start = std::time::Instant::now();
        let mut retired = Vec::new();
        while start.elapsed() < std::time::Duration::from_secs(5) {
            retired.extend(r.poll());
            if retired.contains(&(ring, 8)) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        eprintln!("retired {retired:?}");
        assert!(retired.contains(&(ring, 8)), "the later fence retires");
        r.destroy_context(1);
        r.reset();
    }

    /// A lost GPU (ANGLE's GL_CHROMIUM_lose_context standing in for a GPU
    /// timeout) turns OpenGL off for the process without a crash. It needs
    /// a process to itself, as the loss lasts for the process:
    /// `cargo test -p crate-host -- --ignored --exact virgl::tests::a_lost_gpu_turns_opengl_off_and_nothing_crashes`.
    #[test]
    #[ignore]
    fn a_destroyed_contexts_pending_ring_fences_are_done() {
        let mut r = Virgl::new(true).expect("virglrenderer");
        r.create_context_of(3, CAPSET_VENUS, b"gone")
            .expect("a Venus context");
        let ring = Timeline::Ring {
            context: 3,
            ring: 0,
        };
        r.create_fence(20, 3, ring).expect("a ring fence");
        r.create_fence(21, 3, ring).expect("another");
        // virglrenderer frees them without retiring them.
        r.destroy_context(3);
        let retired = r.poll();
        assert!(
            retired.contains(&(ring, 21)),
            "the last is done: {retired:?}"
        );
        r.reset();
    }

    #[test]
    #[ignore]
    fn a_machine_without_venus_leaves_it_to_the_next() {
        let first = Virgl::new(false).expect("virglrenderer");
        assert!(
            first.capsets().iter().all(|c| c.id != CAPSET_VENUS),
            "hidden from a machine without it"
        );
        drop(first);
        let next = Virgl::new(true).expect("virglrenderer");
        assert!(
            next.capsets().iter().any(|c| c.id == CAPSET_VENUS),
            "the next machine has it"
        );
    }

    #[test]
    #[ignore]
    fn a_lost_gpu_turns_opengl_off_and_nothing_crashes() {
        let mut r = Virgl::new(true).expect("virglrenderer");
        let venus = r.capsets().iter().any(|c| c.id == CAPSET_VENUS);
        // Before the loss: a virgl context with a texture and a ring fence,
        // and a resource in guest memory, in a Venus context too.
        r.create_context(1, b"before").expect("a GL context");
        let texture = Resource3d {
            id: 10,
            target: 2,    // PIPE_TEXTURE_2D
            format: 1,    // B8G8R8A8_UNORM
            bind: 1 << 1, // a render target
            width: 16,
            height: 16,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: 0,
        };
        r.create_resource(&texture).expect("a texture");
        r.attach_resource(1, 10);
        let mut memory = vec![0u8; 4096];
        let guest = Blob {
            id: 11,
            context: 0,
            mem: BLOB_MEM_GUEST,
            flags: 0,
            blob_id: 0,
            size: 4096,
        };
        let backing = vec![HostSlice {
            ptr: memory.as_mut_ptr(),
            len: memory.len(),
        }];
        // SAFETY: `memory` outlives the resource.
        unsafe { r.create_blob(&guest, backing) }.expect("a blob in guest memory");
        let ring = Timeline::Ring {
            context: 1,
            ring: 0,
        };
        r.create_fence(5, 1, ring).expect("a ring fence");
        if venus {
            r.create_context_of(2, CAPSET_VENUS, b"venus")
                .expect("a Venus context");
            r.attach_resource(2, 11);
        }
        {
            let gl = &r.inner().gl;
            let lose = gl
                .egl
                .proc("glLoseContextCHROMIUM")
                .expect("GL_CHROMIUM_lose_context");
            type Lose = unsafe extern "C" fn(u32, u32);
            const GL_GUILTY_CONTEXT_RESET: u32 = 0x8253;
            // ANGLE's stand-in lasts only while the context stays current
            // (a real loss fails every eglMakeCurrent too), so the primary
            // stays current for the reset to find it lost.
            assert!(gl.make_current(gl.primary));
            // SAFETY: the function of that name, with the primary current.
            unsafe {
                std::mem::transmute::<*mut c_void, Lose>(lose)(
                    GL_GUILTY_CONTEXT_RESET,
                    GL_GUILTY_CONTEXT_RESET,
                )
            };
        }
        assert!(!lost(), "not noticed until the GPU is next used");
        assert!(!r.inner().alive());
        assert!(lost());
        // A real loss fails every switch and leaves no EGL context current.
        // libepoxy then sends any GL function new to it to the system's
        // OpenGL, which crashes. From here on, so would this.
        assert!(r.inner().gl.make_current(ptr::null_mut()));

        assert!(r.create_context(3, b"after").is_err(), "no new GL context");
        assert!(r.create_context_of(4, CAPSET_VIRGL2, b"after").is_err());
        assert!(
            r.create_resource(&Resource3d { id: 12, ..texture })
                .is_err()
        );
        assert!(r.submit(1, &mut [0; 2]).is_err(), "nothing runs in virgl");
        assert!(r.map_blob(10).is_err());
        let mut out = [0u8; 4];
        assert!(r.read(10, Rect::new(0, 0, 1, 1), &mut out, 4).is_err());
        assert!(r.cursor_image(10).is_none());
        let mut caps = vec![0u8; 1 << 16];
        r.fill_capset(CAPSET_VIRGL2, 2, &mut caps);
        assert!(caps.iter().all(|&b| b == 0), "no OpenGL to offer");
        // The fences of the device and of virgl rings retire at the next
        // poll, in order.
        r.create_fence(6, 1, ring).expect("a ring fence");
        r.create_fence(7, 0, Timeline::Device).expect("a fence");
        r.create_fence(8, 0, Timeline::Device).expect("a fence");
        let retired = r.poll();
        assert_eq!(
            retired,
            [(Timeline::Device, 7), (Timeline::Device, 8), (ring, 6)]
        );
        // What OpenGL holds stays, and so do its ids; the rest goes.
        r.attach_resource(1, 11);
        r.detach_resource(1, 10);
        r.destroy_resource(10);
        r.destroy_resource(11);
        r.destroy_context(1);
        assert!(r.inner().gl_resources.contains(&10));
        if venus {
            assert!(
                r.create_context_of(1, CAPSET_VENUS, b"venus").is_err(),
                "a virgl context's id stays taken"
            );
            r.create_context_of(4, CAPSET_VENUS, b"venus")
                .expect("Venus goes on");
        }
        // A guest's reset would crash virglrenderer now; it is not made, and
        // the Venus contexts go one by one.
        r.reset();
        let contexts: Vec<u32> = r.inner().contexts.keys().copied().collect();
        assert_eq!(contexts, [1]);
        drop(r);
        drop(memory);
        assert!(Virgl::new(true).is_err(), "the next machine gets 2D");
    }
}
