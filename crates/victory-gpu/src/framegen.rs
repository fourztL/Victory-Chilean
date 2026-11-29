//! AMD FSR 3 frame generation through the FidelityFX API's frame interpolation
//! swap chain: one frame generated between each two the title renders. Off by
//! default; loaded at run time from a folder of the user's.
//!
//! Ported from the FSR module of the NVIDIA fork of this runtime
//! (`streamline/fsr.rs`, GPL-3), without DLSS or Streamline. What differs:
//! the title's upscaling hands us its depth and motion vectors with
//! [`note`], which copies them into textures of ours in one fixed state, and
//! every frame is matched to the present that follows it by the host list's
//! COM pointer ([`Ledger`]).
//!
//! - `VICTORY_FSR_FRAMEGEN=1` ([`asked`]): asks for it.
//! - `VICTORY_FSR_FRAMEGEN_DEBUG=1`: draws FidelityFX's tear and pacing lines.
//!
//! Anything missing (the DLLs, a signature, the swap chain, the line of
//! submissions) leaves our plain present as it was, with a warning in the log.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const LOADER: &str = "amd_fidelityfx_loader_dx12.dll";
const FRAMEGEN: &str = "amd_fidelityfx_framegeneration_dx12.dll";

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

// Structure types (ffx_api.h, ffx_framegeneration.h, ffx_api_dx12.h,
// ffx_api_framegeneration_dx12.h of FidelityFX SDK 2.x).
const CREATE_BACKEND_DX12: u64 = 0x0000_0002;
const CREATE_FRAMEGENERATION: u64 = 0x0002_0001;
const CONFIGURE_FRAMEGENERATION: u64 = 0x0002_0002;
const DISPATCH_PREPARE_V2: u64 = 0x0002_000c;
const CREATE_FRAMEGENERATION_VERSION: u64 = 0x0002_000e;
/// `ffxCreateContextDescFrameGenerationHudless` (a header and one format, laid
/// out as [`Version`]).
const CREATE_FRAMEGENERATION_HUDLESS: u64 = 0x0002_0009;
const CREATE_SWAPCHAIN_FOR_HWND_DX12: u64 = 0x0003_0006;
const CREATE_SWAPCHAIN_VERSION_DX12: u64 = 0x0003_000b;
const DISPATCH_WAIT_FOR_PRESENTS_DX12: u64 = 0x0003_0007;
/// The versions our structures are those of.
const FRAMEGENERATION_VERSION: u32 = (4 << 22) | 2;
const SWAPCHAIN_VERSION: u32 = 4 << 22;

// Frame generation context creation flags.
const FG_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FG_MV_JITTER_CANCELLATION: u32 = 1 << 2;
const FG_DEPTH_INVERTED: u32 = 1 << 3;
const FG_DEPTH_INFINITE: u32 = 1 << 4;
const FG_HIGH_DYNAMIC_RANGE: u32 = 1 << 5;
/// Dispatch flag: draws the tear and pacing lines (`VICTORY_FSR_FRAMEGEN_DEBUG=1`).
const FG_DRAW_DEBUG_TEAR_LINES: u32 = 1 << 0;
const FG_DRAW_DEBUG_PACING_LINES: u32 = 1 << 4;

/// The flags of the title's own FidelityFX upscaler (`Camera::flags`).
pub const UP_DISPLAY_RESOLUTION_MOTION_VECTORS: u32 = 1 << 1;
pub const UP_MOTION_VECTORS_JITTER_CANCELLATION: u32 = 1 << 2;
pub const UP_DEPTH_INVERTED: u32 = 1 << 3;
pub const UP_DEPTH_INFINITE: u32 = 1 << 4;

// Resource states and types.
const STATE_COMMON: u32 = 1 << 0;
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
const STATE_COMPUTE_READ: u32 = 1 << 2;
const STATE_PIXEL_READ: u32 = 1 << 3;
const STATE_COPY_SRC: u32 = 1 << 4;
const STATE_COPY_DEST: u32 = 1 << 5;
const STATE_RENDER_TARGET: u32 = 1 << 8;
const STATE_DEPTH_ATTACHMENT: u32 = 1 << 9;
const TYPE_TEXTURE2D: u32 = 2;
const USAGE_UAV: u32 = 1 << 1;
const USAGE_DEPTHTARGET: u32 = 1 << 2;
const USAGE_STENCILTARGET: u32 = 1 << 5;

const OK: u32 = 0;

/// The one state our copies of depth and motion vectors are left in
/// (`D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`): FidelityFX is told
/// this one, whatever state the title's textures were in.
const OWN_STATE: u32 = 0x40;

/// What the title's upscaling tells frame generation about the frame
/// (FidelityFX's terms, as the title gives them to its upscaler).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Camera {
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub render: [u32; 2],
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub reset: bool,
    /// The title's upscaler flags (`UP_*`).
    pub flags: u32,
    pub frame_ms: f32,
}

#[repr(C)]
struct Header {
    kind: u64,
    next: *mut Header,
}

impl Header {
    fn new(kind: u64) -> Self {
        Header { kind, next: std::ptr::null_mut() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Dims {
    width: u32,
    height: u32,
}

impl From<[u32; 2]> for Dims {
    fn from([width, height]: [u32; 2]) -> Self {
        Dims { width, height }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Floats {
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    width: i32,
    height: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ResourceDescription {
    kind: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mip_count: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: ResourceDescription,
    state: u32,
}

impl Resource {
    const NONE: Resource = Resource {
        resource: std::ptr::null_mut(),
        description: ResourceDescription { kind: 0, format: 0, width: 0, height: 0, depth: 0, mip_count: 0, flags: 0, usage: 0 },
        state: STATE_COMMON,
    };

    /// `ffxApiGetResourceDX12` of a 2D texture in D3D12 state `state`.
    fn texture(texture: &ID3D12Resource, state: u32) -> Resource {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let usage = match desc.Format {
            DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT => USAGE_DEPTHTARGET,
            DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => USAGE_DEPTHTARGET | USAGE_STENCILTARGET,
            _ => 0,
        } | if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) { USAGE_UAV } else { 0 };
        Resource {
            resource: texture.as_raw(),
            description: ResourceDescription {
                kind: TYPE_TEXTURE2D,
                format: surface_format(desc.Format),
                width: desc.Width as u32,
                height: desc.Height,
                depth: u32::from(desc.DepthOrArraySize),
                mip_count: u32::from(desc.MipLevels),
                flags: 0,
                usage,
            },
            state: ffx_state(state),
        }
    }
}

#[repr(C)]
struct CreateSwapChainForHwnd {
    header: Header,
    swap_chain: *mut *mut c_void,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen: *const c_void,
    factory: *mut c_void,
    queue: *mut c_void,
}

#[repr(C)]
struct Version {
    header: Header,
    version: u32,
}

#[repr(C)]
struct CreateFrameGeneration {
    header: Header,
    flags: u32,
    display_size: Dims,
    max_render_size: Dims,
    back_buffer_format: u32,
}

#[repr(C)]
struct CreateBackend {
    header: Header,
    device: *mut c_void,
}

type FrameGenerationCallback = unsafe extern "C" fn(params: *mut Header, user: *mut c_void) -> u32;

#[repr(C)]
struct ConfigureFrameGeneration {
    header: Header,
    swap_chain: *mut c_void,
    present_callback: *const c_void,
    present_callback_user: *mut c_void,
    frame_generation_callback: Option<FrameGenerationCallback>,
    frame_generation_callback_user: *mut c_void,
    frame_generation_enabled: bool,
    allow_async_workloads: bool,
    hudless_color: Resource,
    flags: u32,
    only_present_generated: bool,
    generation_rect: Rect,
    frame_id: u64,
}

#[repr(C)]
struct PrepareV2 {
    header: Header,
    frame_id: u64,
    flags: u32,
    command_list: *mut c_void,
    render_size: Dims,
    jitter_offset: Floats,
    motion_vector_scale: Floats,
    frame_time_delta: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov_angle_vertical: f32,
    view_space_to_meters_factor: f32,
    depth: Resource,
    motion_vectors: Resource,
    camera_position: [f32; 3],
    camera_up: [f32; 3],
    camera_right: [f32; 3],
    camera_forward: [f32; 3],
}

type Context = *mut c_void;
type Create = unsafe extern "C" fn(context: *mut Context, desc: *mut Header, memory: *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(context: *mut Context, memory: *const c_void) -> u32;
type Configure = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;
type Dispatch = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;

/// A loaded DLL, freed on drop.
struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

/// The loader's exports.
struct Ffx {
    _framegen: Library,
    _loader: Library,
    create: Create,
    destroy: Destroy,
    configure: Configure,
    dispatch: Dispatch,
}

static FFX: OnceLock<Ffx> = OnceLock::new();
/// Our swap chain is FidelityFX's frame interpolation swap chain.
static SWAP_CHAIN: AtomicBool = AtomicBool::new(false);
/// Frame generation ran on the last present.
static ON: AtomicBool = AtomicBool::new(false);
// Presents with frame generation on and off, this window and the one before
// (a window is the ten seconds between two log lines), and prepare or
// configure calls that failed.
static PRESENTS_ON: AtomicU64 = AtomicU64::new(0);
static PRESENTS_OFF: AtomicU64 = AtomicU64::new(0);
static PREV_ON: AtomicU64 = AtomicU64::new(0);
static PREV_OFF: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
/// Presents with frame generation on given the colour without the interface.
static HUDLESS_GIVEN: AtomicU64 = AtomicU64::new(0);
/// When the last log line was written (milliseconds since [`START`]).
static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<std::time::Instant> = OnceLock::new();

/// What is kept from present to present: the contexts (boxed, for their
/// addresses are handed out: the frame generation one to the swap chain's
/// callback), the sizes the frame generation context was made for, and the
/// frame ids.
struct Live {
    swap_chain_context: Box<Context>,
    /// The swap chain (not a reference of ours: the presenter holds it).
    swap_chain: *mut c_void,
    /// The context and what it was made for: display and largest render size,
    /// back buffer format, flags, and the format of the colour without the
    /// interface (unknown: none was given).
    framegen: Option<(Box<Context>, [u32; 2], [u32; 2], DXGI_FORMAT, u32, DXGI_FORMAT)>,
    frame_id: u64,
    /// The frame generation context could not be made for these sizes.
    refused: Option<([u32; 2], [u32; 2])>,
}

// SAFETY: FidelityFX contexts, used under the lock by one thread at a time.
unsafe impl Send for Live {}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

fn live() -> std::sync::MutexGuard<'static, Option<Live>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// `VICTORY_FSR_FRAMEGEN=1`.
pub fn asked() -> bool {
    std::env::var("VICTORY_FSR_FRAMEGEN").is_ok_and(|v| v.trim() == "1")
}

/// Whether our swap chain is FidelityFX's (so frames are noted and presents
/// tagged).
pub(crate) fn wanted() -> bool {
    SWAP_CHAIN.load(Acquire)
}

/// Loads AMD's DLLs from `dir` (signatures checked first); warns if it cannot.
pub fn load(dir: &Path) {
    match open_all(dir) {
        Ok(ffx) => {
            let _ = FFX.set(ffx);
            tracing::info!(folder = %dir.display(), "FSR 3 frame generation: AMD's FidelityFX DLLs loaded (signatures valid)");
        }
        Err(why) => {
            tracing::warn!(folder = %dir.display(), "FSR 3 frame generation: {why}; it stays off");
        }
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The Authenticode signature of `path` (AMD signs its DLLs), checked
/// without going online.
// shortcut: any trusted signer passes, not only AMD; the folder is the
// launcher's fixed one and its files' SHA-256 match the SDK v2.4.0 the
// reference tested. Check the signer's subject (WTHelperProvDataFromStateData,
// needs Win32_Security_Cryptography_{Catalog,Sip}) if the folder becomes a choice.
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 { Ok(()) } else { Err(format!("{} is not validly signed ({:#x})", path.display(), code as u32)) }
}

fn open_all(dir: &Path) -> Result<Ffx, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let open = |name: &str| -> Result<Library, String> {
        let path = dir.join(name);
        if !path.is_file() {
            return Err(format!("{} is missing", path.display()));
        }
        verify_signature(&path)?;
        let file = wide(&path);
        // Its own folder and System32 only, never the current folder.
        // SAFETY: a NUL-terminated full path.
        let module = unsafe {
            LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
        };
        if module.is_null() {
            return Err(format!("{name} did not load ({})", std::io::Error::last_os_error()));
        }
        Ok(Library(module))
    };
    // The effect first, by its full path: the loader then finds it in.
    let framegen = open(FRAMEGEN)?;
    let loader = open(LOADER)?;
    let module = loader.0;
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{LOADER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Ffx {
        create: get!(c"ffxCreateContext", Create),
        destroy: get!(c"ffxDestroyContext", Destroy),
        configure: get!(c"ffxConfigure", Configure),
        dispatch: get!(c"ffxDispatch", Dispatch),
        _loader: loader,
        _framegen: framegen,
    })
}

/// Our swap chain, made by FidelityFX for `hwnd` on `queue` (the frame
/// interpolation swap chain); `None` to make it as before (the DLLs were not
/// loaded, the line of submissions is off, or it failed: then logged).
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    let ffx = FFX.get()?;
    // Frames are matched to presents in the order the line submits them.
    if !crate::queue::line_on() {
        once!(warn, "FSR 3 frame generation: the line of submissions did not start (VICTORY_THIN=1 or VICTORY_ASYNC_SUBMIT=1); frame generation stays off");
        return None;
    }
    let mut made: *mut c_void = std::ptr::null_mut();
    let mut version = Version { header: Header::new(CREATE_SWAPCHAIN_VERSION_DX12), version: SWAPCHAIN_VERSION };
    let mut create = CreateSwapChainForHwnd {
        header: Header::new(CREATE_SWAPCHAIN_FOR_HWND_DX12),
        swap_chain: &mut made,
        hwnd,
        desc,
        fullscreen: std::ptr::null(),
        factory: factory.as_raw(),
        queue: queue.as_raw(),
    };
    create.header.next = (&raw mut version).cast();
    let mut context: Box<Context> = Box::new(std::ptr::null_mut());
    // SAFETY: filled descriptions that live through the call.
    let code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    if code != OK || made.is_null() {
        tracing::warn!(code, "FSR 3 frame generation: FidelityFX did not make the swap chain; made as before, frame generation off");
        if code == OK {
            // SAFETY: the context `create` made.
            unsafe { (ffx.destroy)(&mut *context, std::ptr::null()) };
        }
        return None;
    }
    // SAFETY: the swap chain FidelityFX made, with the reference it gave us.
    let swap_chain = unsafe { IDXGISwapChain4::from_raw(made) };
    let swap_chain = match swap_chain.cast::<IDXGISwapChain3>() {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(error = %e, "FSR 3 frame generation: the swap chain has no IDXGISwapChain3");
            drop(swap_chain);
            // SAFETY: the context `create` made; our reference to its swap chain is gone.
            unsafe { (ffx.destroy)(&mut *context, std::ptr::null()) };
            return None;
        }
    };
    *live() = Some(Live { swap_chain_context: context, swap_chain: swap_chain.as_raw(), framegen: None, frame_id: 0, refused: None });
    SWAP_CHAIN.store(true, Release);
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        "FSR 3 frame generation: our swap chain is FidelityFX's frame interpolation swap chain"
    );
    Some(swap_chain)
}

/// The swap chain's buffers are about to be made again (everything sent has
/// run): the frame generation context goes, and is made again for the new
/// size at the next present with a frame noted.
pub(crate) fn resizing() {
    let Some(ffx) = FFX.get() else { return };
    let mut live = live();
    if let Some(live) = live.as_mut()
        && retire(ffx, live)
    {
        tracing::info!("FSR 3 frame generation: its context goes with the swap chain's buffers");
    }
}

/// The frame generation context goes: the swap chain is told to stop calling
/// it and its presents in flight are waited for first. Whether there was one.
fn retire(ffx: &Ffx, live: &mut Live) -> bool {
    let Some((mut context, ..)) = live.framegen.take() else { return false };
    live.frame_id += 1;
    let mut off = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: live.swap_chain,
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: None,
        frame_generation_callback_user: std::ptr::null_mut(),
        frame_generation_enabled: false,
        allow_async_workloads: false,
        hudless_color: Resource::NONE,
        flags: 0,
        only_present_generated: false,
        generation_rect: Rect::default(),
        frame_id: live.frame_id,
    };
    let mut wait = Header::new(DISPATCH_WAIT_FOR_PRESENTS_DX12);
    // SAFETY: our contexts and filled descriptions; nothing of ours uses the
    // frame generation context after this.
    unsafe {
        (ffx.configure)(&mut *context, (&raw mut off).cast());
        (ffx.dispatch)(&mut *live.swap_chain_context, &raw mut wait);
        (ffx.destroy)(&mut *context, std::ptr::null());
    }
    live.refused = None;
    ON.store(false, Relaxed);
    true
}

unsafe extern "C" fn generate(params: *mut Header, user: *mut c_void) -> u32 {
    let Some(ffx) = FFX.get() else { return 1 };
    // SAFETY: `user` is the boxed frame generation context the configuration
    // named; `params` the swap chain's dispatch description.
    unsafe { (ffx.dispatch)(user.cast(), params) }
}

/// Which frame belongs to which present: the frames noted while recording
/// (by the host list's COM pointer), the latest one submitted, and the one the
/// last present took. No D3D here, so it can be tested.
struct Ledger<T> {
    last_id: u64,
    pending: BTreeMap<usize, (u64, T)>,
    submitted: Option<(u64, T)>,
    presented: u64,
}

impl<T: Clone> Ledger<T> {
    const fn new() -> Self {
        Ledger { last_id: 0, pending: BTreeMap::new(), submitted: None, presented: 0 }
    }

    /// A frame recorded on the list `key`; its id. Frames more than 16 ids
    /// old go (their lists were never submitted).
    // shortcut: "newest" goes by recording id, not by submission order (two lists
    // submitted the other way round make the older frame the older present's), and a
    // list recorded then dropped without being submitted leaves its entry for up to
    // 16 ids. Both are fixed at the HostList's reset (it would tell the ledger to
    // forget the key, and the submit path would stamp a submission order); do it if
    // frames are seen out of order or stale entries show up in the log.
    fn note(&mut self, key: usize, frame: T) -> u64 {
        self.last_id += 1;
        let id = self.last_id;
        self.pending.insert(key, (id, frame));
        self.pending.retain(|_, (n, _)| *n >= id.saturating_sub(16));
        id
    }

    /// The lists `keys` are submitted: their frames become the latest, if newer.
    fn submitted(&mut self, keys: impl IntoIterator<Item = usize>) {
        for key in keys {
            if let Some((id, frame)) = self.pending.remove(&key)
                && self.submitted.as_ref().is_none_or(|(latest, _)| *latest < id)
            {
                self.submitted = Some((id, frame));
            }
        }
    }

    /// The latest frame submitted since the last present that took one, if
    /// any (and from now on the last taken).
    fn fresh(&mut self) -> Option<T> {
        let (id, frame) = self.submitted.as_ref().filter(|(id, _)| *id > self.presented)?;
        self.presented = *id;
        Some(frame.clone())
    }
}

/// A frame noted: our copies of its depth and motion vectors (in
/// [`OWN_STATE`]) and its camera.
#[derive(Clone)]
struct Frame {
    depth: ID3D12Resource,
    motion: ID3D12Resource,
    camera: Camera,
}

static LEDGER: Mutex<Ledger<Frame>> = Mutex::new(Ledger::new());

fn ledger() -> std::sync::MutexGuard<'static, Ledger<Frame>> {
    LEDGER.lock().unwrap_or_else(|e| e.into_inner())
}

/// What makes a texture of ours fit its source: size, format, flags.
type Shape = (u64, u32, u16, u16, i32, i32);

fn shape(d: &D3D12_RESOURCE_DESC) -> Shape {
    (d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0)
}

/// Our copies of the depth (slot 0) and of the motion vectors (slot 1), one
/// per slot and shape, the oldest dropped past [`COPIES_MAX`] (the dropped one
/// lives on in the lists that name it, by [`crate::host::HostList::keep`]);
/// and the shapes the device refused, not tried again.
struct Copies {
    made: Vec<(usize, Shape, ID3D12Resource)>,
    refused: Vec<(usize, Shape)>,
}

const COPIES_MAX: usize = 4;

static COPIES: Mutex<Copies> = Mutex::new(Copies { made: Vec::new(), refused: Vec::new() });

/// Our texture for `slot`, like `src` and in [`OWN_STATE`].
fn own_copy(slot: usize, src: &ID3D12Resource) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let desc = unsafe { src.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count > 1 {
        once!(warn, "FSR 3 frame generation: depth or motion vectors that are not a plain 2D texture; no frame generation");
        return None;
    }
    let key = shape(&desc);
    let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, t)) = copies.made.iter().find(|(s, k, _)| *s == slot && *k == key) {
        return Some(t.clone());
    }
    if copies.refused.contains(&(slot, key)) {
        return None;
    }
    // Not shared with other queues and laid out by the driver, whatever the source was.
    let mut desc = desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Alignment = 0;
    desc.Flags &= !D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a live resource and an out parameter.
    unsafe { src.GetDevice(&mut device) }.ok()?;
    let device = device?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation from the source's own description.
    let created = unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATES(OWN_STATE as i32),
            None,
            &mut made,
        )
    };
    match (created, made) {
        (Ok(()), Some(t)) => {
            tracing::info!(slot, width = desc.Width, height = desc.Height, format = desc.Format.0, "FSR 3 frame generation: a copy of its own for the depth or motion vectors");
            if copies.made.len() >= COPIES_MAX {
                copies.made.remove(0);
            }
            copies.made.push((slot, key, t.clone()));
            Some(t)
        }
        (created, _) => {
            once!(warn, error = ?created.err(), slot, "FSR 3 frame generation: could not make a copy of its own");
            if copies.refused.len() >= 8 {
                copies.refused.remove(0);
            }
            copies.refused.push((slot, key));
            None
        }
    }
}

/// An upscaling of the title was recorded on `list` (open, on the title's
/// thread): `depth` and `motion` are its textures with the D3D12 state they
/// are in at this point of the list. Copies both into ours (in [`OWN_STATE`],
/// after the barriers `list` still holds) and notes the frame under `key`,
/// the list's COM pointer; [`submitted`] makes it current.
pub(crate) fn note(
    list: &crate::host::HostList,
    key: usize,
    depth: (&ID3D12Resource, u32),
    motion: (&ID3D12Resource, u32),
    camera: Camera,
) {
    if !wanted() {
        return;
    }
    if depth.0.as_raw() == motion.0.as_raw() {
        return;
    }
    let (Some(depth_copy), Some(motion_copy)) = (own_copy(0, depth.0), own_copy(1, motion.0)) else { return };
    let own = D3D12_RESOURCE_STATES(OWN_STATE as i32);
    let mut before = Vec::with_capacity(4);
    let mut after = Vec::with_capacity(4);
    for (src, state, copy) in [(depth.0, depth.1, &depth_copy), (motion.0, motion.1, &motion_copy)] {
        let state = D3D12_RESOURCE_STATES(state as i32);
        if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            before.push(crate::host::transition(src, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
            after.push(crate::host::transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
        }
        before.push(crate::host::transition(copy, own, D3D12_RESOURCE_STATE_COPY_DEST));
        after.push(crate::host::transition(copy, D3D12_RESOURCE_STATE_COPY_DEST, own));
    }
    // The deref flushes the barriers the list holds first: the copies come after them.
    let recording: &ID3D12GraphicsCommandList = &list.list;
    // SAFETY: an open list; the sources are in the states told and ours in
    // `OWN_STATE`, and everything named is kept until the list is reset.
    unsafe {
        recording.ResourceBarrier(&before);
        recording.CopyResource(&depth_copy, depth.0);
        recording.CopyResource(&motion_copy, motion.0);
        recording.ResourceBarrier(&after);
    }
    list.keep(&depth_copy);
    list.keep(&motion_copy);
    ledger().note(key, Frame { depth: depth_copy, motion: motion_copy, camera });
}

/// Host lists were submitted (in submission order, before the present that
/// follows them): their frames become the latest.
pub(crate) fn submitted(lists: &[crate::list::Detached]) {
    if !wanted() {
        return;
    }
    ledger().submitted(lists.iter().map(|d| d.host().list.raw()));
}

/// Whether the hudless colour of `format` can be declared as the back
/// buffer's `back`: the same format, or the typeless one of its family.
fn hudless_fits(format: DXGI_FORMAT, back: DXGI_FORMAT) -> bool {
    let typeless = match back {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_TYPELESS,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_TYPELESS,
        DXGI_FORMAT_R10G10B10A2_UNORM => DXGI_FORMAT_R10G10B10A2_TYPELESS,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_UNORM => DXGI_FORMAT_R16G16B16A16_TYPELESS,
        _ => DXGI_FORMAT_UNKNOWN,
    };
    format == back || (typeless != DXGI_FORMAT_UNKNOWN && format == typeless)
}

/// Whether a D3D12 state is one [`ffx_state`] turns into FidelityFX's and back
/// without losing anything (the colour without the interface is declared in it).
fn hudless_state_exact(state: u32) -> bool {
    const RT: u32 = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
    const UAV: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
    const NON_PIXEL: u32 = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32;
    const PIXEL: u32 = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32;
    const SRC: u32 = D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32;
    const DST: u32 = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
    matches!(state, 0 | RT | UAV | NON_PIXEL | PIXEL | SRC | DST) || state == NON_PIXEL | PIXEL
}

/// Into the list the present follows (the last before our Present, on the
/// same queue): with a new frame, the prepare dispatch from its depth and
/// motion vectors, and always the frame's configuration (frame generation on
/// or off), for the back buffer of `size` and `format`.
///
/// `hudless` is the colour without the interface (the texture presented, and
/// its D3D12 state) when it is told apart from what the interface is drawn
/// over; FidelityFX then does not move the interface with the scene. Without
/// it (no composing, so the texture presented is the one the interface was
/// drawn over) the texture presented carries the title's own interface, which
/// is interpolated with the scene; only our panel, drawn after, stays out of
/// it. Composing two planes gives no `hudless` in this version.
pub(crate) fn before_present(
    device: &ID3D12Device,
    swap_chain: &IDXGISwapChain3,
    list: &crate::host::HostList,
    size: [u32; 2],
    format: DXGI_FORMAT,
    hudless: Option<(&ID3D12Resource, u32)>,
) {
    if !wanted() {
        return;
    }
    let Some(ffx) = FFX.get() else { return };
    // Of the back buffer's size and a format it can be declared as (FidelityFX
    // compares the two pixel by pixel).
    let hudless = hudless.filter(|(t, state)| {
        if !hudless_state_exact(*state) {
            once!(warn, state = *state, "FSR 3 frame generation: the colour without the interface is in a state FidelityFX cannot be told exactly; the interface moves with the scene");
            return false;
        }
        // SAFETY: a live texture.
        let desc = unsafe { t.GetDesc() };
        let same = [desc.Width as u32, desc.Height] == size;
        let fits = hudless_fits(desc.Format, format);
        if !same || !fits {
            once!(warn, hudless = ?[desc.Width as u32, desc.Height], hudless_format = desc.Format.0, back_buffer = ?size, back_buffer_format = format.0, "FSR 3 frame generation: the colour without the interface is not the back buffer's size and format; the interface moves with the scene");
        }
        same && fits
    });
    let hudless_format = if hudless.is_some() { format } else { DXGI_FORMAT_UNKNOWN };
    let mut guard = live();
    let Some(live) = guard.as_mut() else { return };
    let fresh = ledger().fresh();
    // The context, made at the first frame (its sizes are the title's) and
    // again when they change.
    if let Some(frame) = &fresh {
        let camera = frame.camera;
        let render = camera.render;
        let made_for = live.framegen.as_ref().map(|(_, s, r, f, flags, h)| (*s, *r, *f, *flags, *h));
        let flags = create_flags(&camera, format);
        // (A frame without its colour keeps the context as it is.)
        // (The colour without the interface showing up for a context made without it
        // changes nothing while it is declared as the back buffer's format.)
        let stale = made_for.is_some_and(|(s, r, f, fl, h)| {
            s != size
                || r[0] < render[0]
                || r[1] < render[1]
                || f != format
                || fl != flags
                || (hudless_format != DXGI_FORMAT_UNKNOWN && hudless_format != format && h != hudless_format)
        });
        if stale {
            // (Everything sent so far is waited for: what was recorded with
            // the old context has run.)
            crate::host::settle_for_present();
            retire(ffx, live);
            tracing::info!(display = ?size, max_render = ?render, "FSR 3 frame generation: its context is made again for other sizes");
        }
        if live.framegen.is_none() && live.refused != Some((size, render)) {
            match create_context(ffx, device, size, render, format, flags, hudless_format) {
                Some(context) => {
                    tracing::info!(
                        display = ?size,
                        max_render = ?render,
                        format = format.0,
                        hudless_format = hudless_format.0,
                        flags = format_args!("{flags:#x}"),
                        "FSR 3 frame generation: its context was made"
                    );
                    live.framegen = Some((context, size, render, format, flags, hudless_format));
                    live.refused = None;
                }
                None => live.refused = Some((size, render)),
            }
        }
    }
    let Some((context, ..)) = live.framegen.as_mut() else {
        PRESENTS_OFF.fetch_add(1, Relaxed);
        log_window();
        return;
    };
    live.frame_id += 1;
    let frame_id = live.frame_id;
    let debug = debug_flags();
    // The list FidelityFX records into (the deref flushes the barriers the
    // list holds first).
    let recording: &ID3D12GraphicsCommandList = &list.list;
    let mut prepared = false;
    if let Some(frame) = &fresh {
        let camera = frame.camera;
        list.keep(&frame.depth);
        list.keep(&frame.motion);
        let mut prepare = PrepareV2 {
            header: Header::new(DISPATCH_PREPARE_V2),
            frame_id,
            flags: debug,
            command_list: recording.as_raw(),
            render_size: camera.render.into(),
            jitter_offset: Floats { x: camera.jitter[0], y: camera.jitter[1] },
            motion_vector_scale: Floats { x: camera.motion_scale[0], y: camera.motion_scale[1] },
            frame_time_delta: camera.frame_ms,
            reset: camera.reset,
            // As the title gives them to its upscaler (FidelityFX's terms).
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov_angle_vertical: camera.fov_y,
            view_space_to_meters_factor: 1.0,
            depth: Resource::texture(&frame.depth, OWN_STATE),
            motion_vectors: Resource::texture(&frame.motion, OWN_STATE),
            camera_position: [0.0; 3],
            camera_up: [0.0, 1.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            camera_forward: [0.0, 0.0, 1.0],
        };
        // SAFETY: our context and a filled description of live textures in
        // `OWN_STATE`, which the earlier lists left them in.
        let code = unsafe { (ffx.dispatch)(&mut **context, (&raw mut prepare).cast()) };
        if code == OK {
            prepared = true;
            once!(
                info,
                render = ?camera.render,
                back_buffer = ?size,
                back_buffer_format = format.0,
                hudless = hudless.is_some(),
                framegen_version = format_args!("{}.{}.{}", FRAMEGENERATION_VERSION >> 22, (FRAMEGENERATION_VERSION >> 12) & 0x3ff, FRAMEGENERATION_VERSION & 0xfff),
                swap_chain_version = format_args!("{}.{}.{}", SWAPCHAIN_VERSION >> 22, (SWAPCHAIN_VERSION >> 12) & 0x3ff, SWAPCHAIN_VERSION & 0xfff),
                near = camera.near,
                far = camera.far,
                fov = camera.fov_y,
                jitter = ?camera.jitter,
                mvec_scale = ?camera.motion_scale,
                frame_ms = camera.frame_ms,
                "FSR 3 frame generation: first frame prepared from depth and motion vectors"
            );
        } else {
            FAILED.fetch_add(1, Relaxed);
            once!(warn, code, "FSR 3 frame generation: the prepare dispatch failed");
        }
    }
    let on = prepared;
    let mut configure = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: swap_chain.as_raw(),
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: Some(generate),
        frame_generation_callback_user: (&raw mut **context).cast(),
        frame_generation_enabled: on,
        allow_async_workloads: false,
        hudless_color: match (&hudless, on) {
            (Some((texture, state)), true) => {
                let mut r = Resource::texture(texture, *state);
                // (Declared as the back buffer's format, which the typeless one is of.)
                r.description.format = surface_format(format);
                r
            }
            _ => Resource::NONE,
        },
        flags: debug,
        only_present_generated: false,
        generation_rect: Rect { left: 0, top: 0, width: size[0] as i32, height: size[1] as i32 },
        frame_id,
    };
    if on && let Some((texture, _)) = &hudless {
        list.keep(*texture);
    }
    // SAFETY: our context and a filled description.
    let code = unsafe { (ffx.configure)(&mut **context, (&raw mut configure).cast()) };
    if code != OK {
        FAILED.fetch_add(1, Relaxed);
        once!(warn, code, "FSR 3 frame generation: the configuration failed");
    }
    let on = on && code == OK;
    if ON.swap(on, Relaxed) != on {
        tracing::info!(on, frame_id, "FSR 3 frame generation switched");
    }
    if on {
        PRESENTS_ON.fetch_add(1, Relaxed);
        if hudless.is_some() {
            HUDLESS_GIVEN.fetch_add(1, Relaxed);
            once!(info, "FSR 3 frame generation: first frame with the colour without the interface");
        }
    } else {
        PRESENTS_OFF.fetch_add(1, Relaxed);
    }
    log_window();
}

/// Every ten seconds: a log line with the window's presents, and the window
/// moves on (the one before it still counts for [`shown_fps`]).
fn log_window() {
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST_LOG_MS.load(Relaxed);
    if now.saturating_sub(last) < 10_000 || LAST_LOG_MS.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let (on, off) = (PRESENTS_ON.swap(0, Relaxed), PRESENTS_OFF.swap(0, Relaxed));
    PREV_ON.store(on, Relaxed);
    PREV_OFF.store(off, Relaxed);
    tracing::info!(
        presents_on = on,
        presents_off = off,
        failed = FAILED.swap(0, Relaxed),
        hudless_given = HUDLESS_GIVEN.swap(0, Relaxed),
        "FSR 3 frame generation: the last ten seconds"
    );
}

/// Frames shown per second from the ones rendered: each present with frame
/// generation on shows one more. Over this window and the one before; `None`
/// without FidelityFX's swap chain.
pub(crate) fn shown_fps(real_fps: f64) -> Option<f64> {
    wanted().then(|| {
        shown(
            real_fps,
            PRESENTS_ON.load(Relaxed) + PREV_ON.load(Relaxed),
            PRESENTS_OFF.load(Relaxed) + PREV_OFF.load(Relaxed),
        )
    })
}

fn shown(real: f64, on: u64, off: u64) -> f64 {
    match on + off {
        0 => real,
        total => real * (1.0 + on as f64 / total as f64),
    }
}

fn create_context(
    ffx: &Ffx,
    device: &ID3D12Device,
    size: [u32; 2],
    render: [u32; 2],
    format: DXGI_FORMAT,
    flags: u32,
    hudless_format: DXGI_FORMAT,
) -> Option<Box<Context>> {
    let mut backend = CreateBackend { header: Header::new(CREATE_BACKEND_DX12), device: device.as_raw() };
    // The colour without the interface in a format of its own (else the back buffer's is assumed).
    let mut hudless = Version { header: Header::new(CREATE_FRAMEGENERATION_HUDLESS), version: surface_format(hudless_format) };
    if hudless_format != DXGI_FORMAT_UNKNOWN && hudless_format != format {
        hudless.header.next = (&raw mut backend).cast();
    }
    let first_after_version: *mut Header =
        if hudless_format != DXGI_FORMAT_UNKNOWN && hudless_format != format { (&raw mut hudless).cast() } else { (&raw mut backend).cast() };
    let mut version = Version { header: Header::new(CREATE_FRAMEGENERATION_VERSION), version: FRAMEGENERATION_VERSION };
    let mut create = CreateFrameGeneration {
        header: Header::new(CREATE_FRAMEGENERATION),
        flags,
        display_size: size.into(),
        max_render_size: render.into(),
        back_buffer_format: surface_format(format),
    };
    version.header.next = first_after_version;
    create.header.next = (&raw mut version).cast();
    let mut context: Box<Context> = Box::new(std::ptr::null_mut());
    // SAFETY: filled descriptions that live through the call.
    let code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    if code != OK || context.is_null() {
        tracing::warn!(code, display = ?size, max_render = ?render, format = format.0, "FSR 3 frame generation: its context was not made; presents stay plain");
        return None;
    }
    Some(context)
}

/// The frame generation context's flags from the title's upscaler's (the
/// same meanings, other bits) and our back buffer.
fn create_flags(camera: &Camera, format: DXGI_FORMAT) -> u32 {
    let mut flags = 0;
    if camera.flags & UP_DISPLAY_RESOLUTION_MOTION_VECTORS != 0 {
        flags |= FG_DISPLAY_RESOLUTION_MV;
    }
    if camera.flags & UP_MOTION_VECTORS_JITTER_CANCELLATION != 0 {
        flags |= FG_MV_JITTER_CANCELLATION;
    }
    if camera.flags & UP_DEPTH_INVERTED != 0 {
        flags |= FG_DEPTH_INVERTED;
    }
    if camera.flags & UP_DEPTH_INFINITE != 0 {
        flags |= FG_DEPTH_INFINITE;
    }
    // (The title's upscaler takes the scene before its tone mapping; what we
    // present is after it: high dynamic range only for a float back buffer.)
    if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        flags |= FG_HIGH_DYNAMIC_RANGE;
    }
    flags
}

/// `VICTORY_FSR_FRAMEGEN_DEBUG=1`: tear and pacing lines drawn.
fn debug_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        if std::env::var("VICTORY_FSR_FRAMEGEN_DEBUG").is_ok_and(|v| v.trim() == "1") {
            FG_DRAW_DEBUG_TEAR_LINES | FG_DRAW_DEBUG_PACING_LINES
        } else {
            0
        }
    })
}

/// A D3D12 state as FidelityFX names it.
fn ffx_state(state: u32) -> u32 {
    let s = D3D12_RESOURCE_STATES(state as i32);
    if s == D3D12_RESOURCE_STATE_COMMON {
        return STATE_COMMON;
    }
    let mut out = 0;
    if s.contains(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        out |= STATE_UNORDERED_ACCESS;
    }
    if s.contains(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
        out |= STATE_COMPUTE_READ;
    }
    if s.contains(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
        out |= STATE_PIXEL_READ;
    }
    if s.contains(D3D12_RESOURCE_STATE_COPY_SOURCE) {
        out |= STATE_COPY_SRC;
    }
    if s.contains(D3D12_RESOURCE_STATE_COPY_DEST) {
        out |= STATE_COPY_DEST;
    }
    if s.contains(D3D12_RESOURCE_STATE_RENDER_TARGET) {
        out |= STATE_RENDER_TARGET;
    }
    if s.contains(D3D12_RESOURCE_STATE_DEPTH_WRITE) || s.contains(D3D12_RESOURCE_STATE_DEPTH_READ) {
        out |= STATE_DEPTH_ATTACHMENT;
    }
    if out == 0 { STATE_COMMON } else { out }
}

/// `ffxApiGetSurfaceFormatDX12`.
fn surface_format(format: DXGI_FORMAT) -> u32 {
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => 1,
        DXGI_FORMAT_R32G32B32A32_UINT => 2,
        DXGI_FORMAT_R32G32B32A32_FLOAT => 3,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        DXGI_FORMAT_R32G32_FLOAT => 6,
        DXGI_FORMAT_R8_UINT | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT => 7,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => 8,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => 9,
        DXGI_FORMAT_R8G8B8A8_UNORM => 10,
        DXGI_FORMAT_R8G8B8A8_SNORM => 11,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => 13,
        DXGI_FORMAT_B8G8R8A8_UNORM => 14,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 15,
        DXGI_FORMAT_R11G11B10_FLOAT => 16,
        DXGI_FORMAT_R10G10B10A2_UNORM => 17,
        DXGI_FORMAT_R16G16_FLOAT => 18,
        DXGI_FORMAT_R16G16_UINT => 19,
        DXGI_FORMAT_R16_FLOAT => 21,
        DXGI_FORMAT_R16_UINT => 22,
        DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_D16_UNORM => 23,
        DXGI_FORMAT_R16_SNORM => 24,
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM => 25,
        DXGI_FORMAT_R8G8_UNORM => 26,
        DXGI_FORMAT_R8G8_UINT => 27,
        DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => 28,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 29,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => 30,
        DXGI_FORMAT_R32G32_TYPELESS => 31,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => 32,
        DXGI_FORMAT_R16G16_TYPELESS => 33,
        DXGI_FORMAT_R16_TYPELESS => 34,
        DXGI_FORMAT_R8_TYPELESS => 35,
        DXGI_FORMAT_R8G8_TYPELESS => 36,
        DXGI_FORMAT_R32_TYPELESS => 37,
        DXGI_FORMAT_R8_SNORM => 39,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_headers() {
        // x64 sizes of the C structures (FidelityFX SDK 2.x headers).
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(size_of::<ResourceDescription>(), 32);
        assert_eq!(size_of::<Resource>(), 48);
        assert_eq!(size_of::<CreateFrameGeneration>(), 40);
        assert_eq!(size_of::<CreateSwapChainForHwnd>(), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, hudless_color), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, generation_rect), 120);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, frame_id), 136);
        assert_eq!(size_of::<ConfigureFrameGeneration>(), 144);
        assert_eq!(std::mem::offset_of!(PrepareV2, command_list), 32);
        assert_eq!(std::mem::offset_of!(PrepareV2, frame_time_delta), 64);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_near), 72);
        assert_eq!(std::mem::offset_of!(PrepareV2, depth), 88);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_position), 184);
        assert_eq!(size_of::<PrepareV2>(), 232);
    }

    #[test]
    fn states_and_formats() {
        assert_eq!(ffx_state(0), STATE_COMMON);
        assert_eq!(ffx_state(0x8), STATE_UNORDERED_ACCESS);
        assert_eq!(ffx_state(0xC0), STATE_COMPUTE_READ | STATE_PIXEL_READ);
        assert_eq!(ffx_state(0x20), STATE_DEPTH_ATTACHMENT);
        assert_eq!(ffx_state(OWN_STATE), STATE_COMPUTE_READ);
        assert_eq!(surface_format(DXGI_FORMAT_R8G8B8A8_UNORM), 10);
        assert_eq!(surface_format(DXGI_FORMAT_R10G10B10A2_UNORM), 17);
        assert_eq!(surface_format(DXGI_FORMAT_R32_TYPELESS), 37);
    }

    #[test]
    fn hudless_states_that_round_trip() {
        for state in [0, 0x4, 0x8, 0x40, 0x80, 0xC0, 0x800, 0x400] {
            assert!(hudless_state_exact(state), "{state:#x}");
        }
        // Depth, present (COMMON is 0), mixed or several-bit states are not told.
        for state in [0x10, 0x20, 0x4 | 0x80, 0x800 | 0x80, 0x1 << 24] {
            assert!(!hudless_state_exact(state), "{state:#x}");
        }
    }

    #[test]
    fn context_flags_follow_the_titles_upscaler() {
        let mut camera = Camera::default();
        assert_eq!(create_flags(&camera, DXGI_FORMAT_R8G8B8A8_UNORM), 0);
        camera.flags = UP_DEPTH_INVERTED | UP_DISPLAY_RESOLUTION_MOTION_VECTORS;
        assert_eq!(create_flags(&camera, DXGI_FORMAT_R8G8B8A8_UNORM), FG_DEPTH_INVERTED | FG_DISPLAY_RESOLUTION_MV);
        camera.flags = UP_MOTION_VECTORS_JITTER_CANCELLATION | UP_DEPTH_INFINITE;
        assert_eq!(create_flags(&camera, DXGI_FORMAT_R16G16B16A16_FLOAT), FG_MV_JITTER_CANCELLATION | FG_DEPTH_INFINITE | FG_HIGH_DYNAMIC_RANGE);
    }

    #[test]
    fn frames_reach_the_present_once_in_order() {
        let mut l = Ledger::<&str>::new();
        assert_eq!(l.fresh(), None);
        // Two lists recorded, only the second submitted: its frame is the one.
        assert_eq!(l.note(0xA, "a"), 1);
        assert_eq!(l.note(0xB, "b"), 2);
        l.submitted([0xB]);
        assert_eq!(l.fresh(), Some("b"));
        // Taken once.
        assert_eq!(l.fresh(), None);
        // The older list submitted late: not newer, so it does not come back.
        l.submitted([0xA]);
        assert_eq!(l.fresh(), None);
        // A list reused for the next frame (same key, new id).
        l.note(0xB, "c");
        assert_eq!(l.fresh(), None);
        l.submitted([0xB]);
        assert_eq!(l.fresh(), Some("c"));
        // Unknown lists change nothing; of several submitted the newest wins.
        l.submitted([0xFF]);
        l.note(0x1, "d");
        l.note(0x2, "e");
        l.submitted([0x2, 0x1]);
        assert_eq!(l.fresh(), Some("e"));
    }

    #[test]
    fn frames_never_submitted_are_pruned() {
        let mut l = Ledger::<u32>::new();
        l.note(1, 1);
        for key in 100..120 {
            l.note(key, 0);
        }
        // Its id (1) is more than 16 behind the latest (21).
        l.submitted([1]);
        assert_eq!(l.fresh(), None);
        assert!(l.pending.len() <= 17);
    }

    #[test]
    fn shown_frames_follow_the_presents_with_generation_on() {
        assert_eq!(shown(30.0, 0, 0), 30.0);
        assert_eq!(shown(30.0, 100, 0), 60.0);
        assert_eq!(shown(30.0, 0, 100), 30.0);
        assert_eq!(shown(30.0, 50, 50), 45.0);
    }

    #[test]
    fn hudless_is_the_back_buffers_format_or_its_typeless_one() {
        let back = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(hudless_fits(back, back));
        assert!(hudless_fits(DXGI_FORMAT_R8G8B8A8_TYPELESS, back));
        assert!(hudless_fits(DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
        assert!(!hudless_fits(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, back));
        assert!(!hudless_fits(DXGI_FORMAT_B8G8R8A8_TYPELESS, back));
        assert!(!hudless_fits(DXGI_FORMAT_R16G16B16A16_FLOAT, back));
        assert!(hudless_fits(DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_FORMAT_R16G16B16A16_FLOAT));
        // No typeless family known for the back buffer: only the same format.
        assert!(!hudless_fits(DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT));
    }
}
