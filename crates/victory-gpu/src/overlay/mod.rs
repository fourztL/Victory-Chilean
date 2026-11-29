//! The performance panel drawn over the presented image: frames a second,
//! frame times, the card's and the processor's load, memory.
//! `VICTORY_OVERLAY=0` turns it off altogether (nothing made, no thread, the
//! present as it was); `tl`, `tr`, `bl` or `br` pick the corner (default
//! `tl`).
//!
//! The present publishes its frame figures (`publish`) every 250 ms. A
//! thread (`victory-overlay`) takes the newest, adds what it measures itself
//! (CPU, memory, the window's size), lays the panel out and rasterises it
//! into an image on the processor when anything shown changed (with the
//! frame-time graph, about every time). The present
//! copies the newest image into an upload buffer of the list's own and
//! draws it with one pass of a pixel shader that reads the buffer as a root
//! view: no heap of descriptors, no texture.
//!
//! Two layers share that pass: layer 0 is the panel and layer 1 the F1
//! settings menu (`menu`), each with its own image, upload buffers and place;
//! the thread reads the keys every 10 ms and builds the panel every 500 ms.

mod menu;
mod panel;
mod sample;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
use windows::core::s;

use crate::host::compile;

pub(crate) use sample::Stats;

/// The size of the last presented frame, `(width << 32) | height`.
static TARGET: AtomicU64 = AtomicU64::new(0);
/// The presenter's window, as the handle's bits; 0: none.
static WINDOW: AtomicUsize = AtomicUsize::new(0);
/// The newest frame figures the present published and the panel has not
/// taken.
static LATEST: Mutex<Option<Stats>> = Mutex::new(None);
/// The layers: 0 the panel, 1 the menu.
const LAYERS: usize = 2;
/// Counts the images published, by layer.
static GENERATIONS: [AtomicU64; LAYERS] = [AtomicU64::new(0), AtomicU64::new(0)];
/// The newest image, by layer.
static IMAGES: [Mutex<Option<Arc<panel::Image>>>; LAYERS] = [Mutex::new(None), Mutex::new(None)];
/// Whether the panel is drawn (`VICTORY_OVERLAY_SHOW=0` and the menu turn it off).
static SHOWN: AtomicBool = AtomicBool::new(true);
/// The panel's basic detail (`VICTORY_OVERLAY_DETAIL=basic`; the menu changes it).
static BASIC: AtomicBool = AtomicBool::new(false);
/// The panel's corner, as `Corner::code` (the menu changes it).
static CORNER: AtomicU8 = AtomicU8::new(0);

/// Publishes `image` as the newest of `layer`.
fn publish_image(layer: usize, image: Arc<panel::Image>) {
    *IMAGES[layer].lock().unwrap_or_else(|e| e.into_inner()) = Some(image);
    GENERATIONS[layer].fetch_add(1, Ordering::Release);
}

/// Whether the panel is on (`VICTORY_OVERLAY` is anything but `0`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OVERLAY").is_none_or(|v| v.to_string_lossy().trim() != "0"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Corner {
    fn code(self) -> u8 {
        self as u8
    }

    /// The corner of `code`; any other is the top left.
    fn from_code(code: u8) -> Corner {
        match code {
            1 => Corner::TopRight,
            2 => Corner::BottomLeft,
            3 => Corner::BottomRight,
            _ => Corner::TopLeft,
        }
    }

    /// The name `VICTORY_OVERLAY` takes.
    fn name(self) -> &'static str {
        match self {
            Corner::TopLeft => "tl",
            Corner::TopRight => "tr",
            Corner::BottomLeft => "bl",
            Corner::BottomRight => "br",
        }
    }
}

fn parse_corner(text: Option<&str>) -> Corner {
    match text.map(|t| t.trim().to_ascii_lowercase()).as_deref() {
        Some("tr") => Corner::TopRight,
        Some("bl") => Corner::BottomLeft,
        Some("br") => Corner::BottomRight,
        _ => Corner::TopLeft,
    }
}

/// The corner `VICTORY_OVERLAY` names: a value other than `tl`, `tr`, `bl`
/// and `br` (`1`, say) is the top left.
fn corner() -> Corner {
    parse_corner(std::env::var("VICTORY_OVERLAY").ok().as_deref())
}

/// Where the top left of a panel of `size` goes in a target of `target`,
/// `margin` from the corner's edges; `None` if it does not fit.
fn place(corner: Corner, target: (u32, u32), size: (u32, u32), margin: u32) -> Option<(u32, u32)> {
    let (tw, th) = (u64::from(target.0), u64::from(target.1));
    let (w, h, m) = (u64::from(size.0), u64::from(size.1), u64::from(margin));
    if w == 0 || h == 0 || w > tw || h > th {
        return None;
    }
    let right = tw.saturating_sub(w + m);
    let bottom = th.saturating_sub(h + m);
    let (x, y) = match corner {
        Corner::TopLeft => (m, m),
        Corner::TopRight => (right, m),
        Corner::BottomLeft => (m, bottom),
        Corner::BottomRight => (right, bottom),
    };
    // Kept inside the target when the margin does not leave room.
    let (x, y) = (x.min(tw - w), y.min(th - h));
    Some((x as u32, y as u32))
}

/// Where the top left of something of `size` goes to be in the middle of
/// `target`; `None` if it is empty or does not fit.
fn center(target: (u32, u32), size: (u32, u32)) -> Option<(u32, u32)> {
    if size.0 == 0 || size.1 == 0 || size.0 > target.0 || size.1 > target.1 {
        return None;
    }
    Some(((target.0 - size.0) / 2, (target.1 - size.1) / 2))
}

/// Hands the panel the present's figures. Never waits: if the panel's
/// thread holds the slot, this reading is skipped. A reading the panel
/// never took is replaced, its `dropped` added to the new one's.
pub(crate) fn publish(mut stats: Stats) {
    let mut slot = match LATEST.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return,
    };
    if let Some(old) = slot.take() {
        stats.dropped = stats.dropped.saturating_add(old.dropped);
    }
    *slot = Some(stats);
}

/// The newest figures, taken (the next call gives `None` until a new
/// `publish`).
fn take_latest() -> Option<Stats> {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// The window's client area, `None` if there is no window, the call fails
/// or the area is empty.
fn window_size() -> Option<(u32, u32)> {
    let bits = WINDOW.load(Ordering::Relaxed);
    if bits == 0 {
        return None;
    }
    let mut rect = RECT::default();
    // SAFETY: a window handle of the presenter and a rectangle of ours. A
    // handle that has died only makes the call fail.
    unsafe { GetClientRect(HWND(bits as *mut _), &mut rect).ok()? };
    // shortcut: área cliente tal como la ve el proceso; si no cuadra con escala ≠ 100%, pasar a coordenadas físicas
    let (w, h) = (rect.right.checked_sub(rect.left)?, rect.bottom.checked_sub(rect.top)?);
    (w > 0 && h > 0).then_some((w as u32, h as u32))
}

/// Starts the sampling thread, once.
fn start_sampler() {
    static START: Once = Once::new();
    START.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("victory-overlay".into())
            .spawn(run);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the performance panel");
        }
    });
}

/// How often the panel's figures are taken; the keys are read every lap.
const PANEL_EVERY: Duration = Duration::from_millis(500);

/// The overlay's thread: laps of 10 ms read the menu's keys (and publish the
/// menu's image when it changed); every 500 ms the panel takes the present's
/// figures, adds its own, lays out and, if the text changed, rasterises and
/// publishes.
fn run() {
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: the pseudo handle of this thread.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    // However this thread ends, the title gets its keyboard back.
    let _unblock = menu::Unblock;
    // GDI objects are used on the thread that made them.
    let Some(mut text) = panel::GdiText::new() else {
        tracing::warn!("no text for the performance panel: it is not shown");
        return;
    };
    let mut sampler = sample::Sampler::new();
    let mut last: Option<panel::Lines> = None;
    let mut kept: Option<Stats> = None;
    let mut detail = BASIC.load(Ordering::Relaxed);
    let mut menu = menu::Menu::new();
    let mut turn = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(10));
        let height = (TARGET.load(Ordering::Relaxed) & 0xffff_ffff) as u32;
        let published = match menu.tick(height) {
            Some(view) => {
                publish_image(1, Arc::new(panel::compose_menu(&view, &mut text)));
                true
            }
            None => false,
        };
        menu.settle(published);
        // A change of detail does not wait for the next turn.
        let changed = std::mem::replace(&mut detail, BASIC.load(Ordering::Relaxed)) != detail;
        if changed || turn.elapsed() >= PANEL_EVERY {
            turn = Instant::now();
            panel_turn(&mut sampler, &mut text, &mut last, &mut kept);
        }
    }
}

/// One turn of the panel (layer 0): the present's newest figures, laid out
/// and, if the text changed, rasterised and published. Hidden: the figures
/// are taken (so they do not pile up) and nothing else is done.
fn panel_turn(
    sampler: &mut sample::Sampler,
    text: &mut panel::GdiText,
    last: &mut Option<panel::Lines>,
    kept: &mut Option<Stats>,
) {
    let basic = BASIC.load(Ordering::Relaxed);
    let mut latest = take_latest();
    if !SHOWN.load(Ordering::Relaxed) {
        // Shown again, it is laid out anew.
        *last = None;
        return;
    }
    // Nothing new but the detail changed: the last figures are laid out again.
    if latest.is_none() && last.as_ref().is_some_and(|l| l.basic != basic) {
        latest = kept.clone();
    }
    let Some(mut stats) = latest else {
        // Nothing published since the last turn: nothing new to show.
        return;
    };
    let target = TARGET.load(Ordering::Relaxed);
    let height = (target & 0xffff_ffff) as u32;
    stats.size = ((target >> 32) as u32, height);
    stats.window = window_size();
    sampler.fill(&mut stats);
    if height == 0 {
        // Nothing presented yet: no size to lay out for.
        return;
    }
    *kept = Some(stats.clone());
    let mut lines = panel::lines(&stats, height);
    if basic {
        lines = lines.into_basic();
    }
    if last.as_ref() == Some(&lines) {
        return;
    }
    publish_image(0, Arc::new(panel::compose(&lines, text)));
    *last = Some(lines);
}

/// The panel's shader: a triangle over the target, and a pixel shader that
/// reads the image (RGBA8, premultiplied, one `uint` a pixel) from a root
/// view and writes only inside the panel's rectangle. A root view does not
/// check bounds, so the index is clamped to `count`.
const PANEL_SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants = 6, b0, visibility = SHADER_VISIBILITY_PIXEL), SRV(t0, visibility = SHADER_VISIBILITY_PIXEL)"
cbuffer Panel : register(b0) { uint left; uint top; uint width; uint height; uint count; uint linear_out; };
StructuredBuffer<uint> image : register(t0);
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
[RootSignature(RS)]
float4 panel(float4 p : SV_Position) : SV_Target {
    uint2 at = uint2(p.xy) - uint2(left, top);
    if (at.x >= width || at.y >= height) discard;
    uint c = image[min(at.y * width + at.x, count - 1)];
    float4 v = float4(c & 0xff, (c >> 8) & 0xff, (c >> 16) & 0xff, c >> 24) / 255.0;
    if (linear_out != 0 && v.a > 0.0) { v.rgb = pow(v.rgb / v.a, 2.2) * v.a; }
    return v;
}
"#;

/// The panel's pass: its shaders and root signature, a pipeline for each
/// swap chain format, and for each present list ("slot") the upload buffer
/// that holds the image that list draws.
pub(crate) struct Panel {
    root: ID3D12RootSignature,
    vs: Vec<u8>,
    ps: Vec<u8>,
    /// Pipelines by format (`None`: the host refused, not tried again).
    pipelines: Vec<(i32, Option<ID3D12PipelineState>)>,
    /// By layer, then by slot.
    slots: [Vec<Option<Slot>>; LAYERS],
    /// By layer, for each slot, the last generation tried to copy in (it
    /// worked or not): a failed one is not tried again until a new image
    /// comes.
    tried: [Vec<u64>; LAYERS],
}

// SAFETY: D3D12 objects are free-threaded; the mapped pointers of the
// slots are used only through `&mut Panel`, under the presenter's lock.
unsafe impl Send for Panel {}

/// The image a present list draws: its own upload buffer, always readable,
/// written only when that list is about to be recorded again (its last
/// flight finished).
struct Slot {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// What the buffer holds, in `u32`s.
    capacity: u32,
    /// The `u32`s of the image written in it.
    written: u32,
    /// The generation of the image in it.
    generation: u64,
    width: u32,
    height: u32,
}

/// What a layer draws: the buffer's address, the shader's constants and the
/// scissor.
struct Part {
    address: u64,
    constants: [u32; 6],
    scissor: RECT,
}

/// What a present draws: the parts of the layers (the panel, the menu) and
/// the pipeline they share.
pub(crate) struct PanelDraw {
    parts: [Option<Part>; LAYERS],
    pipeline: ID3D12PipelineState,
}

/// The pipeline that draws the panel into targets of `format`.
fn make_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
    format: DXGI_FORMAT,
) -> windows::core::Result<ID3D12PipelineState> {
    let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    };
    // Premultiplied "over"; the target's alpha is left alone.
    let target = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: 0x7,
    };
    let mut formats = [DXGI_FORMAT(0); 8];
    formats[0] = format;
    // SAFETY: the description points at live data and never releases its
    // pointer to the root signature.
    unsafe {
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            VS: code(vs),
            PS: code(ps),
            BlendState: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            // No depth, no stencil.
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC::default(),
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        device.CreateGraphicsPipelineState(&desc)
    }
}

impl Panel {
    /// The panel for a swap chain of `format`; `None` with the panel off
    /// (nothing is made, no thread starts) or if its shaders or pipeline
    /// cannot be made (said once). `hwnd` is the presenter's window, whose
    /// client size the panel shows.
    pub(crate) fn new(device: &ID3D12Device, format: DXGI_FORMAT, hwnd: HWND) -> Option<Panel> {
        if !enabled() {
            return None;
        }
        WINDOW.store(hwnd.0 as usize, Ordering::Relaxed);
        // Before the thread starts: the menu reads them as the start's values.
        CORNER.store(corner().code(), Ordering::Relaxed);
        SHOWN.store(
            std::env::var_os("VICTORY_OVERLAY_SHOW").is_none_or(|v| v.to_string_lossy().trim() != "0"),
            Ordering::Relaxed,
        );
        BASIC.store(
            std::env::var("VICTORY_OVERLAY_DETAIL").is_ok_and(|v| v.trim().eq_ignore_ascii_case("basic")),
            Ordering::Relaxed,
        );
        let made = (|| -> windows::core::Result<Panel> {
            let vs = compile(PANEL_SHADER, s!("corner"), s!("vs_5_1"))?;
            let ps = compile(PANEL_SHADER, s!("panel"), s!("ps_5_1"))?;
            // SAFETY: the root signature is inside the pixel shader.
            let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &ps[..])? };
            let pipeline = make_pipeline(device, &root, &vs, &ps, format)?;
            Ok(Panel {
                root,
                vs,
                ps,
                pipelines: vec![(format.0, Some(pipeline))],
                slots: [Vec::new(), Vec::new()],
                tried: [Vec::new(), Vec::new()],
            })
        })();
        match made {
            Ok(panel) => {
                start_sampler();
                Some(panel)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no performance panel");
                None
            }
        }
    }

    /// Readies what the present list `slot` draws
    /// into a target of `width` by `height` in `format`: for each layer that
    /// is on (the panel unless hidden, the menu while open) the newest image
    /// in the list's own buffer (only if the list is about to be recorded
    /// again: the caller's rule) and where it goes. `None`: draw nothing.
    pub(crate) fn prepare(
        &mut self,
        host: &crate::host::Host,
        slot: usize,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Option<PanelDraw> {
        TARGET.store((u64::from(width) << 32) | u64::from(height), Ordering::Relaxed);
        let menu_open = menu::open();
        // The menu's layer waits for the image of this opening.
        let on = [SHOWN.load(Ordering::Relaxed), menu_open && menu::ready()];
        // While open, `MENU_SEEN` says whether this frame really draws it.
        let seen = |drawn: bool| {
            if menu_open {
                menu::MENU_SEEN.store(drawn, Ordering::Relaxed);
            }
        };
        let mut parts: [Option<Part>; LAYERS] = [None, None];
        for (layer, (part, on)) in parts.iter_mut().zip(on).enumerate() {
            if on {
                *part = self.part(host, layer, slot, (width, height));
            }
        }
        if parts.iter().all(Option::is_none) {
            seen(false);
            return None;
        }
        let Some(pipeline) = self.pipeline(host, format) else {
            seen(false);
            return None;
        };
        // The menu goes into this frame or not: the title's keyboard follows.
        seen(parts[1].is_some());
        let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
        for part in parts.iter_mut().flatten() {
            part.constants[5] = linear;
        }
        Some(PanelDraw { parts, pipeline })
    }

    /// The part of `layer` for the list `slot` in a target of `target`:
    /// refreshes the list's buffer with the layer's newest image and places
    /// it. `None`: nothing to draw of this layer.
    fn part(&mut self, host: &crate::host::Host, layer: usize, slot: usize, target: (u32, u32)) -> Option<Part> {
        let (width, height) = target;
        if self.slots[layer].len() <= slot {
            self.slots[layer].resize_with(slot + 1, || None);
        }
        if self.tried[layer].len() <= slot {
            self.tried[layer].resize(slot + 1, 0);
        }
        let generation = GENERATIONS[layer].load(Ordering::Acquire);
        let stale = self.slots[layer][slot].as_ref().is_none_or(|s| s.generation != generation);
        if stale && generation != 0 && self.tried[layer][slot] != generation {
            // Never waits for the sampling thread: if it is publishing, the
            // list keeps what it had until the next frame.
            let image = match IMAGES[layer].try_lock() {
                Ok(guard) => guard.clone(),
                Err(TryLockError::Poisoned(p)) => p.into_inner().clone(),
                Err(TryLockError::WouldBlock) => None,
            };
            if let Some(image) = image {
                // Tried once per generation, whatever comes of it.
                self.tried[layer][slot] = generation;
                self.store(host, layer, slot, generation, &image);
            }
        }
        let s = self.slots[layer][slot].as_ref()?;
        let (w, h) = (s.width, s.height);
        let count = u64::from(w) * u64::from(h);
        // What the shader may read is what was written, whatever the sizes
        // say; an image that does not fit the target is not drawn.
        if count == 0 || count > u64::from(s.written) || count > u64::from(s.capacity) {
            return None;
        }
        // SAFETY: a live buffer.
        let address = unsafe { s.buffer.GetGPUVirtualAddress() };
        let (x, y) = if layer == 0 {
            let margin = (16.0 * f64::from(panel::scale_for(height))).round().max(0.0) as u32;
            place(Corner::from_code(CORNER.load(Ordering::Relaxed)), (width, height), (w, h), margin)?
        } else {
            center((width, height), (w, h))?
        };
        let (right, bottom) = ((x + w).min(width), (y + h).min(height));
        Some(Part {
            address,
            // The last word, the output's linearity, is set by `prepare`.
            constants: [x, y, w, h, count as u32, 0],
            scissor: RECT {
                left: x as i32,
                top: y as i32,
                right: right as i32,
                bottom: bottom as i32,
            },
        })
    }

    /// Writes `image` into the buffer of `slot` of `layer`, a bigger one if
    /// it does not hold it. A failure leaves the slot as it was.
    fn store(&mut self, host: &crate::host::Host, layer: usize, slot: usize, generation: u64, image: &panel::Image) {
        let pixels = image.pixels.len();
        let fits = u64::from(image.width) * u64::from(image.height) <= pixels as u64;
        if pixels == 0 || !fits || pixels > u32::MAX as usize / 4 {
            return;
        }
        let roomy = self.slots[layer][slot].as_ref().is_some_and(|s| s.capacity as usize >= pixels);
        if !roomy {
            let Some((buffer, data)) = host.upload_buffer(pixels as u64 * 4) else {
                static SAID: Once = Once::new();
                SAID.call_once(|| {
                    tracing::warn!("no buffer for the performance panel's image: the last one stays");
                });
                return;
            };
            // The old buffer's last flight is over (the list is about to be
            // recorded again), so it can go.
            self.slots[layer][slot] = Some(Slot {
                buffer,
                data,
                capacity: pixels as u32,
                written: 0,
                generation: 0,
                width: 0,
                height: 0,
            });
        }
        let Some(s) = self.slots[layer][slot].as_mut() else {
            return;
        };
        // SAFETY: the buffer holds at least `pixels` u32s and is mapped for
        // good; the list that reads it is not in flight; a source in a Vec.
        unsafe {
            std::ptr::copy_nonoverlapping(image.pixels.as_ptr(), s.data.cast::<u32>(), pixels);
        }
        s.written = pixels as u32;
        s.generation = generation;
        s.width = image.width;
        s.height = image.height;
    }

    /// The pipeline for `format`, made when first needed.
    fn pipeline(&mut self, host: &crate::host::Host, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        if let Some((_, p)) = self.pipelines.iter().find(|(f, _)| *f == format.0) {
            return p.clone();
        }
        let made = make_pipeline(&host.device, &self.root, &self.vs, &self.ps, format);
        let pipeline = match made {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::warn!(error = %e, format = format.0, "no pipeline for the performance panel in this format");
                None
            }
        };
        self.pipelines.push((format.0, pipeline.clone()));
        pipeline
    }

    /// Records the draws of the parts (panel, menu) into `list`, over `back`,
    /// which is in the render target state. Sets the root signature,
    /// pipeline, target, viewport, scissor and topology and puts none of them
    /// back: nothing is recorded after it but the barrier to present.
    pub(crate) fn record(
        &self,
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        draw: &PanelDraw,
    ) {
        let rtv = host.rtv(Some(back), None);
        // SAFETY: a live back buffer.
        let desc = unsafe { back.GetDesc() };
        // SAFETY: an open list; live objects (the draw's pipeline and the
        // root signature live through the call); the constants are six
        // words; each address is of a live buffer that holds its image.
        unsafe {
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&draw.pipeline);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: desc.Width as f32,
                Height: desc.Height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            // One draw a part, the panel's first so the menu goes over it.
            for part in draw.parts.iter().flatten() {
                list.SetGraphicsRoot32BitConstants(0, 6, part.constants.as_ptr().cast(), 0);
                list.SetGraphicsRootShaderResourceView(1, part.address);
                list.RSSetScissorRects(&[part.scissor]);
                list.DrawInstanced(3, 1, 0, 0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_compiles() {
        let vs = compile(PANEL_SHADER, s!("corner"), s!("vs_5_1"));
        assert!(vs.is_ok_and(|b| !b.is_empty()));
        let ps = compile(PANEL_SHADER, s!("panel"), s!("ps_5_1"));
        assert!(ps.is_ok_and(|b| !b.is_empty()));
    }

    #[test]
    fn publish_sums_dropped_until_taken() {
        let stats = |dropped| Stats { dropped, ..Default::default() };
        publish(stats(2));
        publish(stats(3));
        assert_eq!(take_latest().map(|s| s.dropped), Some(5));
        assert_eq!(take_latest(), None);
    }

    #[test]
    fn corners_by_name() {
        assert_eq!(parse_corner(None), Corner::TopLeft);
        assert_eq!(parse_corner(Some("1")), Corner::TopLeft);
        assert_eq!(parse_corner(Some("tl")), Corner::TopLeft);
        assert_eq!(parse_corner(Some("TR")), Corner::TopRight);
        assert_eq!(parse_corner(Some("bl")), Corner::BottomLeft);
        assert_eq!(parse_corner(Some(" br ")), Corner::BottomRight);
    }

    #[test]
    fn center_places_in_the_middle_or_not_at_all() {
        assert_eq!(center((1920, 1080), (360, 400)), Some((780, 340)));
        assert_eq!(center((360, 400), (360, 400)), Some((0, 0)));
        assert_eq!(center((1921, 1081), (360, 400)), Some((780, 340)));
        assert_eq!(center((1920, 1080), (0, 400)), None);
        assert_eq!(center((1920, 1080), (360, 0)), None);
        assert_eq!(center((300, 1080), (360, 400)), None);
        assert_eq!(center((1920, 300), (360, 400)), None);
    }

    #[test]
    fn corner_codes_round_trip() {
        for corner in [Corner::TopLeft, Corner::TopRight, Corner::BottomLeft, Corner::BottomRight] {
            assert_eq!(Corner::from_code(corner.code()), corner);
            assert_eq!(parse_corner(Some(corner.name())), corner);
        }
        assert_eq!(Corner::from_code(200), Corner::TopLeft);
    }

    #[test]
    fn placement() {
        let t = (1920, 1080);
        let s = (212, 159);
        assert_eq!(place(Corner::TopLeft, t, s, 16), Some((16, 16)));
        assert_eq!(place(Corner::TopRight, t, s, 16), Some((1920 - 212 - 16, 16)));
        assert_eq!(place(Corner::BottomLeft, t, s, 16), Some((16, 1080 - 159 - 16)));
        assert_eq!(place(Corner::BottomRight, t, s, 16), Some((1920 - 212 - 16, 1080 - 159 - 16)));
        // Too big for the target: not drawn.
        assert_eq!(place(Corner::TopLeft, (200, 1080), s, 16), None);
        assert_eq!(place(Corner::TopLeft, (1920, 100), s, 16), None);
        assert_eq!(place(Corner::TopLeft, t, (0, 10), 16), None);
        // No room for the margin: kept inside.
        assert_eq!(place(Corner::BottomRight, (220, 170), s, 16), Some((0, 0)));
    }
}
