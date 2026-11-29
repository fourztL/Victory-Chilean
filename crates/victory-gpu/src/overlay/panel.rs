//! The performance panel's content: what each line says, which colour it
//! takes, and the CPU rasteriser that turns it into one RGBA8 image.
//!
//! Everything here is plain data until [`GdiText`], which asks GDI for the
//! glyph coverage. [`compose`] works against the [`TextSource`] trait so the
//! layout can be tested with a fake font. The image is premultiplied RGBA8 with
//! R in the low byte of each `u32`, ready to be copied to an upload buffer.

use std::collections::HashMap;

use windows::Win32::Foundation::{COLORREF, SIZE};
use windows::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CLIP_DEFAULT_PRECIS,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, FF_DONTCARE, GdiFlush, GetTextExtentPoint32W,
    GetTextMetricsW, HDC, HBITMAP, HFONT, HGDIOBJ, OUT_DEFAULT_PRECIS, SelectObject, SetBkMode,
    SetTextColor, TEXTMETRICW, TRANSPARENT, TextOutW,
};
use windows::core::w;

use super::sample::Stats;
use crate::console::Console;

const GIB: f64 = 1_073_741_824.0;

/// The title's frame cap, shown as the unit of the FPS number.
// shortcut: tope del juego fijo; si se cambia con VICTORY_FRAME_INTERVAL_MS/VICTORY_TITLE_FPS, leerlo de ahí
const FPS_CAP: u32 = 30;

// ---------------------------------------------------------------------------
// Levels
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    Normal,
    Amber,
    Red,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Metric {
    Fps,
    Gpu,
    Cpu,
    Ram,
    Vram,
}

/// One row of the threshold table. `lower_is_worse` flips the comparison (FPS:
/// below `amber` is amber, below `red` is red); otherwise `>=` is used.
struct Threshold {
    metric: Metric,
    lower_is_worse: bool,
    amber: f64,
    red: f64,
}

/// The only place the colour thresholds live. Fps and Gpu/Cpu are in their own
/// units (frames per second, percent); Ram and Vram are fractions 0..1.
const THRESHOLDS: [Threshold; 5] = [
    Threshold { metric: Metric::Fps, lower_is_worse: true, amber: 29.0, red: 20.0 },
    Threshold { metric: Metric::Gpu, lower_is_worse: false, amber: 90.0, red: 98.0 },
    Threshold { metric: Metric::Cpu, lower_is_worse: false, amber: 75.0, red: 90.0 },
    Threshold { metric: Metric::Ram, lower_is_worse: false, amber: 0.80, red: 0.90 },
    Threshold { metric: Metric::Vram, lower_is_worse: false, amber: 0.85, red: 0.95 },
];

/// The level of `value` for `metric` (Fps: frames per second; Gpu and Cpu:
/// percent; Ram and Vram: used fraction 0..1).
pub(crate) fn level(metric: Metric, value: f64) -> Level {
    let Some(t) = THRESHOLDS.iter().find(|t| t.metric == metric) else {
        return Level::Normal;
    };
    if t.lower_is_worse {
        if value < t.red {
            Level::Red
        } else if value < t.amber {
            Level::Amber
        } else {
            Level::Normal
        }
    } else if value >= t.red {
        Level::Red
    } else if value >= t.amber {
        Level::Amber
    } else {
        Level::Normal
    }
}

// ---------------------------------------------------------------------------
// Text of the panel
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Row {
    pub label: &'static str,
    pub value: String,
    pub fill_permille: u16,
    pub level: Level,
}

/// The status strip at the top: console and ray tracing state, and the output.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Strip {
    /// "SERIES X" or "SERIES S".
    pub console: &'static str,
    /// "RT OFF", "RT ON" or "RT PEDIDO" (asked for, not running yet).
    pub rt: &'static str,
    pub rt_color: Rgb,
    /// The presented size, "3840×2160", or "--".
    pub out: String,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Lines {
    pub strip: Strip,
    pub fps: String,
    pub ms: String,
    pub fps_level: Level,
    /// "1% low 50 fps · max 20.0 ms"; empty when there is no history.
    pub lows: String,
    pub lows_level: Level,
    /// Worst frame time per graph column, in tenths of a millisecond.
    pub graph: Vec<u16>,
    /// The rows with a bar: GPU, SUBMIT, CPU, RAM, VRAM.
    pub rows: [Row; 5],
    /// The rows without a bar: RES, DRAWS, COMMIT.
    pub notes: [Row; 3],
    /// The scale times four (the scale moves in steps of 0.25).
    pub scale_q: u32,
    /// The basic detail: no 1% low, graph, SUBMIT or notes (see [`Lines::into_basic`]).
    pub basic: bool,
}

impl Lines {
    /// The same lines in the basic detail: GPU and CPU keep only the percent,
    /// and what is not drawn is emptied so it never forces a new image.
    pub(crate) fn into_basic(mut self) -> Lines {
        self.basic = true;
        self.lows.clear();
        self.graph.clear();
        for i in [0, 2] {
            let total = self.rows[i].value.split(" \u{b7} ").next().unwrap_or_default().to_owned();
            self.rows[i].value = total;
        }
        self
    }
}

/// `clamp(height / 1080, 0.75, 3.0)` rounded to steps of 0.25.
pub(crate) fn scale_for(height: u32) -> f32 {
    let raw = (height as f32 / 1080.0).clamp(0.75, 3.0);
    (raw * 4.0).round() / 4.0
}

const MISSING: &str = "--";

/// A usable number: finite and not negative.
fn usable(v: Option<f64>) -> Option<f64> {
    v.filter(|v| v.is_finite() && *v >= 0.0)
}

fn permille(fraction: f64) -> u16 {
    (fraction.clamp(0.0, 1.0) * 1000.0).round() as u16
}

fn missing_row(label: &'static str) -> Row {
    Row { label, value: MISSING.to_owned(), fill_permille: 0, level: Level::Normal }
}

/// A part of the frame (GPU or submit time) as a share of the frame time:
/// "55% · 2.3 ms". Both must be usable and the frame time above zero.
fn share_row(label: &'static str, part_ms: Option<f64>, frame_ms: Option<f64>) -> Row {
    match (usable(part_ms), usable(frame_ms)) {
        (Some(part), Some(frame)) if frame > 0.0 => {
            let pct = part / frame * 100.0;
            Row {
                label,
                value: format!("{pct:.0}% · {part:.1} ms"),
                fill_permille: permille(pct / 100.0),
                level: level(Metric::Gpu, pct),
            }
        }
        _ => missing_row(label),
    }
}

/// Total CPU with the busiest core: "34% · core 97%", or "34%" without cores.
/// The bar is the total; the level is the worse of the two.
fn cpu_row(total: Option<f64>, core: Option<f64>) -> Row {
    let Some(total) = usable(total) else {
        return missing_row("CPU");
    };
    let core = usable(core);
    let value = match core {
        Some(c) => format!("{total:.0}% · core {c:.0}%"),
        None => format!("{total:.0}%"),
    };
    let worst = level(Metric::Cpu, total).max(core.map_or(Level::Normal, |c| level(Metric::Cpu, c)));
    Row { label: "CPU", value, fill_permille: permille(total / 100.0), level: worst }
}

/// `(1% low in fps, worst frame in ms)` from the frame times, with the 1% low
/// taken as the HUD does: sort, index `len * 99 / 100`, `1000 / value`.
fn lows(history: &[f32]) -> Option<(f64, f64)> {
    let mut v: Vec<f32> = history.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f32::total_cmp);
    let p99 = f64::from(v[v.len() * 99 / 100]);
    Some((1000.0 / p99, f64::from(v[v.len() - 1])))
}

/// "1920×1080", or "1920×1080 → 2560×1440" when the window differs.
fn res_text(size: (u32, u32), window: Option<(u32, u32)>) -> String {
    let mut s = format!("{}\u{d7}{}", size.0, size.1);
    if let Some(win) = window.filter(|w| *w != size) {
        s.push_str(&format!(" \u{2192} {}\u{d7}{}", win.0, win.1));
    }
    s
}

/// The worst frame time of each of `width` columns, in tenths of a
/// millisecond. With fewer samples than columns they stretch; with more, each
/// column takes the maximum of its samples.
fn columns(history: &[f32], width: usize) -> Vec<u16> {
    let len = history.len();
    if len == 0 {
        return Vec::new();
    }
    (0..width)
        .map(|x| {
            let lo = x * len / width;
            let hi = ((x + 1) * len / width).max(lo + 1).min(len);
            let worst = history[lo..hi].iter().copied().fold(0.0_f32, f32::max);
            // A saturating cast: NaN and negatives become 0.
            (worst * 10.0).round() as u16
        })
        .collect()
}

/// Used/total pair as a row; `total_floor` truncates the total (31.9 -> "31")
/// for RAM, the budget keeps one decimal for VRAM.
fn memory_row(
    label: &'static str,
    metric: Metric,
    used: Option<u64>,
    total: Option<u64>,
    total_floor: bool,
) -> Row {
    let (Some(used), Some(total)) = (used, total) else {
        return missing_row(label);
    };
    if total == 0 {
        return missing_row(label);
    }
    let used_gib = used as f64 / GIB;
    let total_gib = total as f64 / GIB;
    let fraction = used as f64 / total as f64;
    let value = if total_floor {
        format!("{used_gib:.1} / {:.0} GB", total_gib.floor())
    } else {
        format!("{used_gib:.1} / {total_gib:.1} GB")
    };
    Row { label, value, fill_permille: permille(fraction), level: level(metric, fraction) }
}

/// Turn the sampled numbers into the text and levels the panel shows.
pub(crate) fn lines(stats: &Stats, height: u32) -> Lines {
    let fps = usable(stats.fps);
    let scale = scale_for(height);
    let low = lows(&stats.history_ms);
    let draws = match stats.draws {
        Some(d) => Row {
            label: "DRAWS",
            value: format!("{d} · drop {}", stats.dropped),
            fill_permille: 0,
            level: if stats.dropped > 0 { Level::Amber } else { Level::Normal },
        },
        None => missing_row("DRAWS"),
    };
    let res = if stats.size.0 == 0 || stats.size.1 == 0 {
        missing_row("RES")
    } else {
        Row {
            label: "RES",
            value: res_text(stats.size, stats.window),
            fill_permille: 0,
            level: Level::Normal,
        }
    };
    let commit = match stats.commit {
        Some(c) => Row {
            label: "COMMIT",
            value: format!("{:.1} GB", c as f64 / GIB),
            fill_permille: 0,
            level: Level::Normal,
        },
        None => missing_row("COMMIT"),
    };
    let (rt, rt_color) = match stats.rays {
        None => ("RT OFF", MUTED),
        Some(true) => ("RT ON", GREEN),
        Some(false) => ("RT PEDIDO", AMBER),
    };
    let strip = Strip {
        console: match stats.console {
            Console::SeriesX => "SERIES X",
            Console::SeriesS => "SERIES S",
        },
        rt,
        rt_color,
        out: if let Some(v) = stats.shown_fps {
            // Frame generation on: the strip says so; the size stays in RES.
            format!("FG x2 \u{b7} {v:.0} fps")
        } else if stats.size.0 == 0 || stats.size.1 == 0 {
            MISSING.to_owned()
        } else {
            format!("{}\u{d7}{}", stats.size.0, stats.size.1)
        },
    };
    Lines {
        strip,
        fps: fps.map_or_else(|| MISSING.to_owned(), |v| format!("{v:.0}")),
        ms: usable(stats.ms).map_or_else(|| MISSING.to_owned(), |v| format!("{v:.1}")),
        // The level follows the number the panel shows (rounded).
        fps_level: fps.map_or(Level::Normal, |v| level(Metric::Fps, v.round())),
        lows: low.map_or_else(String::new, |(l, m)| format!("1% low {l:.0} fps · max {m:.1} ms")),
        lows_level: low.map_or(Level::Normal, |(l, _)| level(Metric::Fps, l.round())),
        graph: columns(&stats.history_ms, (GRAPH_W as f32 * scale).round() as usize),
        rows: [
            share_row("GPU", stats.gpu_ms, stats.ms),
            share_row("SUBMIT", stats.submit_ms, stats.ms),
            cpu_row(stats.cpu_pct, stats.core_pct),
            memory_row("RAM", Metric::Ram, stats.ram_used, stats.ram_total, true),
            memory_row("VRAM", Metric::Vram, stats.vram_used, stats.vram_budget, false),
        ],
        notes: [res, draws, commit],
        scale_q: (scale * 4.0).round() as u32,
        basic: false,
    }
}

// ---------------------------------------------------------------------------
// Text source
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Weight {
    Semibold,
    Bold,
}

impl Weight {
    fn gdi(self) -> i32 {
        match self {
            Weight::Semibold => 600,
            Weight::Bold => 700,
        }
    }
}

/// Where glyph coverage comes from. The real one is [`GdiText`]; the tests use
/// a fake. All text is drawn with the origin at the top left of its cell and
/// the baseline `ascent` rows below it.
pub(crate) trait TextSource {
    /// `(ascent, cell height)` in pixels.
    fn metrics(&mut self, weight: Weight, px: u32) -> (u32, u32);
    /// `(width, height)` of `text` in pixels.
    fn measure(&mut self, weight: Weight, px: u32, text: &str) -> (u32, u32);
    /// `(width, height, coverage 0..255 row by row)`.
    fn render(&mut self, weight: Weight, px: u32, text: &str) -> (u32, u32, Vec<u8>);
}

// ---------------------------------------------------------------------------
// Composition
// ---------------------------------------------------------------------------

/// RGBA8, premultiplied, R in the low byte.
pub(crate) struct Image {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
}

pub(crate) type Rgb = [u8; 3];

// Logical sizes at 1080p; everything is multiplied by the scale and rounded.
const PANEL_W: u32 = 224;
const PANEL_H: u32 = 320;
const PAD: u32 = 12;
const RADIUS: u32 = 8;
/// The status strip above the header (two lines and a rule).
const STRIP_H: u32 = 32;
/// Where everything under the strip starts.
const TOP: u32 = PAD + STRIP_H;
const HEADER_H: u32 = 34;
/// Baseline of the 1% low line.
const LOWS_BASE: u32 = TOP + HEADER_H + 14;
const GRAPH_Y: u32 = TOP + HEADER_H + 20;
const GRAPH_H: u32 = 30;
/// One graph column per image pixel between the paddings.
const GRAPH_W: u32 = PANEL_W - 2 * PAD;
/// shortcut: fixed 66.7 ms ceiling (in tenths of a ms); below 15 fps the graph
/// saturates, move to stepped ceilings then.
const GRAPH_CEIL: f32 = 667.0;
/// The one guide, at the 30 fps frame time.
const TARGET_GUIDE_MS: f32 = 33.3;
const ROW_FIRST: u32 = GRAPH_Y + GRAPH_H + 10;
const ROW_STEP: u32 = 24;
const ROWS: u32 = 5;
const NOTE_FIRST: u32 = ROW_FIRST + ROWS * ROW_STEP;
const NOTE_STEP: u32 = 18;
/// The basic detail: the rows start right under the header, four of them
/// (SUBMIT is left out), and the panel ends just under the last bar.
const BASIC_ROW_FIRST: u32 = TOP + HEADER_H + 8;
const BASIC_ROWS: u32 = ROWS - 1;
const BASIC_H: u32 = BASIC_ROW_FIRST + BASIC_ROWS * ROW_STEP + 4;

const BACKGROUND: (Rgb, u8) = ([14, 16, 21], 178);
const GRAPH_BG: (Rgb, u8) = ([255, 255, 255], 14);
const TARGET_GUIDE: (Rgb, u8) = (GREEN, 150);
const BORDER: (Rgb, u8) = ([255, 255, 255], 18);
const SEPARATOR: (Rgb, u8) = ([255, 255, 255], 22);
const TRACK: (Rgb, u8) = ([255, 255, 255], 28);
const MUTED: Rgb = [150, 158, 172];
const VALUE: Rgb = [236, 240, 245];
const GREEN: Rgb = [72, 199, 142];
const AMBER: Rgb = [255, 179, 64];
const RED: Rgb = [255, 84, 84];
const ACCENT: Rgb = [226, 75, 74];
const ACCENT_RULE: (Rgb, u8) = (ACCENT, 200);
const MENU_BG: (Rgb, u8) = ([14, 16, 21], 230);
const HIGHLIGHT: (Rgb, u8) = ([255, 255, 255], 20);

fn text_color(level: Level) -> Rgb {
    match level {
        Level::Normal => VALUE,
        Level::Amber => AMBER,
        Level::Red => RED,
    }
}

fn bar_color(level: Level) -> Rgb {
    match level {
        Level::Normal => GREEN,
        Level::Amber => AMBER,
        Level::Red => RED,
    }
}

/// Premultiplied float canvas; converted to bytes once at the end.
struct Canvas {
    w: i32,
    h: i32,
    px: Vec<[f32; 4]>,
}

impl Canvas {
    fn new(w: i32, h: i32) -> Self {
        Canvas { w, h, px: vec![[0.0; 4]; (w.max(0) * h.max(0)) as usize] }
    }

    /// Source-over of a straight-alpha colour with alpha `a` (0..1).
    fn over(&mut self, x: i32, y: i32, rgb: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.0 {
            return;
        }
        let a = a.min(1.0);
        let d = &mut self.px[(y * self.w + x) as usize];
        let keep = 1.0 - a;
        for c in 0..3 {
            d[c] = f32::from(rgb[c]) / 255.0 * a + d[c] * keep;
        }
        d[3] = a + d[3] * keep;
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: (Rgb, u8)) {
        let a = f32::from(color.1) / 255.0;
        for y in y0..y1 {
            for x in x0..x1 {
                self.over(x, y, color.0, a);
            }
        }
    }

    fn into_image(self) -> Image {
        let pixels = self
            .px
            .iter()
            .map(|p| {
                let a = (p[3].clamp(0.0, 1.0) * 255.0).round() as u32;
                // A colour channel can never exceed alpha (float noise aside).
                let c = |v: f32| ((v.clamp(0.0, 1.0) * 255.0).round() as u32).min(a);
                c(p[0]) | (c(p[1]) << 8) | (c(p[2]) << 16) | (a << 24)
            })
            .collect();
        Image { width: self.w as u32, height: self.h as u32, pixels }
    }
}

/// Coverage (0..1) of a rounded rectangle of size `w`x`h` with corner radius
/// `r` at the point `(px, py)` given relative to its top left corner.
fn rounded_coverage(px: f32, py: f32, w: f32, h: f32, r: f32) -> f32 {
    let qx = (px - w / 2.0).abs() - (w / 2.0 - r);
    let qy = (py - h / 2.0).abs() - (h / 2.0 - r);
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let d = outside + qx.max(qy).min(0.0) - r;
    (0.5 - d).clamp(0.0, 1.0)
}

/// Draws one text and returns nothing; `x` is the left edge of the cell and
/// `baseline` the row of the baseline, both in image pixels.
#[allow(clippy::too_many_arguments)]
fn draw_text(
    canvas: &mut Canvas,
    text: &mut dyn TextSource,
    weight: Weight,
    px: u32,
    s: &str,
    x: i32,
    baseline: i32,
    color: Rgb,
) {
    if s.is_empty() {
        return;
    }
    let (ascent, _) = text.metrics(weight, px);
    let (w, h, cover) = text.render(weight, px, s);
    if w == 0 || h == 0 || cover.len() < (w * h) as usize {
        return;
    }
    let top = baseline - ascent as i32;
    for row in 0..h as i32 {
        for col in 0..w as i32 {
            let c = cover[(row as u32 * w + col as u32) as usize];
            if c != 0 {
                canvas.over(x + col, top + row, color, f32::from(c) / 255.0);
            }
        }
    }
}

/// The whole canvas as a rounded box: `background` and a one-pixel inner
/// border, antialiased through the corner coverage.
fn rounded_box(canvas: &mut Canvas, radius: f32, border: f32, background: (Rgb, u8)) {
    let (w, h) = (canvas.w, canvas.h);
    for y in 0..h {
        for x in 0..w {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let outer = rounded_coverage(cx, cy, w as f32, h as f32, radius);
            if outer <= 0.0 {
                continue;
            }
            canvas.over(x, y, background.0, f32::from(background.1) / 255.0 * outer);
            let inner = rounded_coverage(
                cx - border,
                cy - border,
                w as f32 - 2.0 * border,
                h as f32 - 2.0 * border,
                (radius - border).max(0.0),
            );
            canvas.over(x, y, BORDER.0, f32::from(BORDER.1) / 255.0 * outer * (1.0 - inner));
        }
    }
}

/// Rasterise the whole panel at the scale in `lines.scale_q`.
pub(crate) fn compose(lines: &Lines, text: &mut dyn TextSource) -> Image {
    let s = lines.scale_q.max(3) as f32 / 4.0;
    let m = |v: u32| ((v as f32) * s).round() as i32;
    let one = m(1).max(1);
    let basic = lines.basic;
    let (w, h) = (m(PANEL_W), m(if basic { BASIC_H } else { PANEL_H }));
    let mut canvas = Canvas::new(w, h);
    rounded_box(&mut canvas, m(RADIUS) as f32, one as f32, BACKGROUND);

    let left = m(PAD);
    let right = w - m(PAD);

    // Status strip: name and console, then ray tracing and the output, and a
    // rule under both.
    let strip_px = m(11).max(1) as u32;
    let strip = &lines.strip;
    let (line1, line2) = (m(PAD + 10), m(PAD + 24));
    draw_text(&mut canvas, text, Weight::Bold, strip_px, "VICTORY CHILEAN", left, line1, ACCENT);
    let console_w = text.measure(Weight::Semibold, strip_px, strip.console).0 as i32;
    draw_text(&mut canvas, text, Weight::Semibold, strip_px, strip.console, right - console_w, line1, MUTED);
    draw_text(&mut canvas, text, Weight::Semibold, strip_px, strip.rt, left, line2, strip.rt_color);
    let out_w = text.measure(Weight::Semibold, strip_px, &strip.out).0 as i32;
    draw_text(&mut canvas, text, Weight::Semibold, strip_px, &strip.out, right - out_w, line2, MUTED);
    let rule_y = m(PAD + 29);
    canvas.fill_rect(left, rule_y, right, rule_y + one, ACCENT_RULE);

    // Header: big FPS number and its unit on the left, ms on the right.
    let base = m(TOP + 26);
    let fps_color = text_color(lines.fps_level);
    let fps_px = m(28).max(1) as u32;
    let fps_w = text.measure(Weight::Bold, fps_px, &lines.fps).0 as i32;
    draw_text(&mut canvas, text, Weight::Bold, fps_px, &lines.fps, left, base, fps_color);
    let unit_px = m(11).max(1) as u32;
    draw_text(
        &mut canvas,
        text,
        Weight::Semibold,
        unit_px,
        &format!("/ {FPS_CAP} fps"),
        left + fps_w + m(5),
        base,
        MUTED,
    );
    let ms_px = m(15).max(1) as u32;
    let unit_w = text.measure(Weight::Semibold, unit_px, "ms").0 as i32;
    let ms_w = text.measure(Weight::Semibold, ms_px, &lines.ms).0 as i32;
    let unit_x = right - unit_w;
    draw_text(&mut canvas, text, Weight::Semibold, unit_px, "ms", unit_x, base, MUTED);
    draw_text(
        &mut canvas,
        text,
        Weight::Semibold,
        ms_px,
        &lines.ms,
        unit_x - m(3) - ms_w,
        base,
        fps_color,
    );

    // Separator under the header.
    let sep_y = m(TOP + HEADER_H);
    canvas.fill_rect(left, sep_y, right, sep_y + one, SEPARATOR);

    let label_px = m(11).max(1) as u32;
    let value_px = m(13).max(1) as u32;

    // 1% low line: muted, or in the level colour when it is not normal.
    let lows_color = match lines.lows_level {
        Level::Normal => MUTED,
        l => text_color(l),
    };
    if !basic {
        draw_text(
            &mut canvas,
            text,
            Weight::Semibold,
            label_px,
            &lines.lows,
            left,
            m(LOWS_BASE),
            lows_color,
        );

        // Frame-time graph: opaque columns from the bottom up, then the guides.
        let (gy0, gh) = (m(GRAPH_Y), m(GRAPH_H));
        let gy1 = gy0 + gh;
        canvas.fill_rect(left, gy0, right, gy1, GRAPH_BG);
        for (i, &v) in lines.graph.iter().enumerate() {
            let x = left + i as i32;
            if x >= right || v == 0 {
                continue;
            }
            let height = ((f32::from(v) / GRAPH_CEIL * gh as f32).round() as i32).clamp(1, gh);
            let color = bar_color(level(Metric::Fps, (10_000.0 / f64::from(v)).round()));
            for y in gy1 - height..gy1 {
                canvas.over(x, y, color, 1.0);
            }
        }
        let guide_y = gy1 - (TARGET_GUIDE_MS * 10.0 / GRAPH_CEIL * gh as f32).round() as i32;
        canvas.fill_rect(left, guide_y, right, guide_y + one, TARGET_GUIDE);
    }

    // The rows with a bar: label, value and a thin bar (basic: no SUBMIT, row 1).
    let bar_h = m(3).max(1);
    let track_w = (right - left) as f32;
    let first = if basic { BASIC_ROW_FIRST } else { ROW_FIRST };
    for (n, (_, row)) in lines.rows.iter().enumerate().filter(|(i, _)| !basic || *i != 1).enumerate() {
        let top = first + n as u32 * ROW_STEP;
        let baseline = m(top + 12);
        draw_text(&mut canvas, text, Weight::Semibold, label_px, row.label, left, baseline, MUTED);
        let value_w = text.measure(Weight::Semibold, value_px, &row.value).0 as i32;
        draw_text(
            &mut canvas,
            text,
            Weight::Semibold,
            value_px,
            &row.value,
            right - value_w,
            baseline,
            text_color(row.level),
        );

        let (y0, y1) = (m(top + 16), m(top + 16) + bar_h);
        canvas.fill_rect(left, y0, right, y1, TRACK);
        // The tip of the fill carries fractional coverage.
        let fill_end = left as f32 + track_w * f32::from(row.fill_permille.min(1000)) / 1000.0;
        let color = bar_color(row.level);
        for x in left..right {
            let cover = (fill_end - x as f32).clamp(0.0, 1.0);
            if cover <= 0.0 {
                break;
            }
            for y in y0..y1 {
                canvas.over(x, y, color, cover);
            }
        }
    }

    // The notes: label on the left, value on the right, no bar.
    for (i, note) in lines.notes.iter().enumerate().filter(|_| !basic) {
        let baseline = m(NOTE_FIRST + i as u32 * NOTE_STEP + 12);
        draw_text(&mut canvas, text, Weight::Semibold, label_px, note.label, left, baseline, MUTED);
        let value_w = text.measure(Weight::Semibold, value_px, &note.value).0 as i32;
        draw_text(
            &mut canvas,
            text,
            Weight::Semibold,
            value_px,
            &note.value,
            right - value_w,
            baseline,
            text_color(note.level),
        );
    }

    canvas.into_image()
}

// ---------------------------------------------------------------------------
// Settings menu
// ---------------------------------------------------------------------------

/// One line of the settings menu.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MenuRow {
    pub label: &'static str,
    /// Empty for an action.
    pub value: String,
    pub picked: bool,
    /// The value takes effect after a restart.
    pub pending: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MenuView {
    pub rows: Vec<MenuRow>,
    /// One line under the keys; may be empty.
    pub note: String,
    /// The scale times four, as in [`Lines::scale_q`].
    pub scale_q: u32,
}

pub(crate) const MENU_W: u32 = 360;
pub(crate) const MENU_PAD: u32 = 16;
const MENU_RADIUS: u32 = 10;
/// Baselines and steps, in logical pixels from the top of the box.
const MENU_NAME_BASE: u32 = MENU_PAD + 11;
const MENU_TITLE_BASE: u32 = MENU_NAME_BASE + 24;
const MENU_RULE_Y: u32 = MENU_TITLE_BASE + 8;
const MENU_ROWS_Y: u32 = MENU_RULE_Y + 10;
const MENU_ROW_STEP: u32 = 30;
const MENU_HINT_GAP: u32 = 19;
const MENU_NOTE_GAP: u32 = 18;
/// Width of the bar on the picked row.
const MENU_BAR_W: u32 = 3;
const MENU_HINT: &str = "\u{2191}\u{2193} elegir   \u{2190}\u{2192} cambiar   Enter cambiar   Esc cerrar";

/// Logical height of a menu with `rows` rows.
const fn menu_h(rows: u32) -> u32 {
    MENU_ROWS_Y + rows * MENU_ROW_STEP + MENU_HINT_GAP + MENU_NOTE_GAP + MENU_PAD
}

/// Rasterise the settings menu at the scale in `view.scale_q`.
pub(crate) fn compose_menu(view: &MenuView, text: &mut dyn TextSource) -> Image {
    let s = view.scale_q.max(3) as f32 / 4.0;
    let m = |v: u32| ((v as f32) * s).round() as i32;
    let one = m(1).max(1);
    let (w, h) = (m(MENU_W), m(menu_h(view.rows.len() as u32)));
    let mut canvas = Canvas::new(w, h);
    rounded_box(&mut canvas, m(MENU_RADIUS) as f32, one as f32, MENU_BG);

    let (left, right) = (m(MENU_PAD), w - m(MENU_PAD));
    let small = m(11).max(1) as u32;
    let big = m(20).max(1) as u32;
    let line = m(13).max(1) as u32;

    // Header: the name, the title and a rule.
    draw_text(&mut canvas, text, Weight::Bold, small, "VICTORY CHILEAN", left, m(MENU_NAME_BASE), ACCENT);
    draw_text(&mut canvas, text, Weight::Bold, big, "AJUSTES", left, m(MENU_TITLE_BASE), VALUE);
    let rule_y = m(MENU_RULE_Y);
    canvas.fill_rect(left, rule_y, right, rule_y + one, (ACCENT, 255));

    // Rows: the picked one has a highlight and a bar; its value shows arrows.
    let edge = m(MENU_PAD / 2);
    for (i, row) in view.rows.iter().enumerate() {
        let top = m(MENU_ROWS_Y + i as u32 * MENU_ROW_STEP);
        let baseline = top + m(19);
        if row.picked {
            canvas.fill_rect(edge, top, w - edge, top + m(MENU_ROW_STEP), HIGHLIGHT);
            canvas.fill_rect(edge, top, edge + m(MENU_BAR_W).max(1), top + m(MENU_ROW_STEP), (ACCENT, 255));
        }
        let label_color = if row.picked { VALUE } else { MUTED };
        draw_text(&mut canvas, text, Weight::Semibold, line, row.label, left, baseline, label_color);
        if row.value.is_empty() {
            continue;
        }
        let shown = if row.picked { format!("\u{2039} {} \u{203a}", row.value) } else { row.value.clone() };
        let value_w = text.measure(Weight::Semibold, line, &shown).0 as i32;
        let color = if row.pending { AMBER } else { VALUE };
        draw_text(&mut canvas, text, Weight::Semibold, line, &shown, right - value_w, baseline, color);
    }

    // Footer: the keys, then the note.
    let rows_end = MENU_ROWS_Y + view.rows.len() as u32 * MENU_ROW_STEP;
    let hint_base = rows_end + MENU_HINT_GAP;
    draw_text(&mut canvas, text, Weight::Semibold, small, MENU_HINT, left, m(hint_base), MUTED);
    draw_text(&mut canvas, text, Weight::Semibold, small, &view.note, left, m(hint_base + MENU_NOTE_GAP), AMBER);

    canvas.into_image()
}

// ---------------------------------------------------------------------------
// GDI text
// ---------------------------------------------------------------------------

/// Fonts kept per text source. A panel uses four (weight, size) pairs per
/// scale, so this holds a few scales before the cache is emptied.
const MAX_FONTS: usize = 16;
const START_DIB: (u32, u32) = (256, 64);

/// Glyph coverage from GDI: Segoe UI, grayscale antialiasing, white on black,
/// coverage = max(R, G, B). Every GDI object is created and used on the thread
/// that owns this value; it is not `Send`.
pub(crate) struct GdiText {
    dc: HDC,
    bitmap: HBITMAP,
    /// What the DC held before our DIB / our first font, to put back on drop.
    old_bitmap: HGDIOBJ,
    old_font: Option<HGDIOBJ>,
    bits: *mut u32,
    cap_w: u32,
    cap_h: u32,
    fonts: HashMap<(Weight, u32), HFONT>,
}

/// A 32 bpp top-down DIB section and its pixel pointer, zero-filled by GDI.
///
/// # Safety
/// `dc` must be a valid device context.
unsafe fn make_dib(dc: HDC, w: u32, h: u32) -> Option<(HBITMAP, *mut u32)> {
    let info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w as i32,
            biHeight: -(h as i32),
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
    // SAFETY: `info` and `bits` outlive the call; no file mapping is used.
    let bitmap = unsafe { CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0) }.ok()?;
    if bits.is_null() {
        // SAFETY: the bitmap was just created and is not selected anywhere.
        let _ = unsafe { DeleteObject(bitmap.into()) };
        return None;
    }
    Some((bitmap, bits.cast()))
}

impl GdiText {
    pub(crate) fn new() -> Option<Self> {
        // SAFETY: plain GDI calls; every object created here is released on the
        // failure paths or by `Drop`.
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return None;
            }
            let Some((bitmap, bits)) = make_dib(dc, START_DIB.0, START_DIB.1) else {
                let _ = DeleteDC(dc);
                return None;
            };
            let old_bitmap = SelectObject(dc, bitmap.into());
            let _ = SetBkMode(dc, TRANSPARENT);
            let _ = SetTextColor(dc, COLORREF(0x00FF_FFFF));
            Some(GdiText {
                dc,
                bitmap,
                old_bitmap,
                old_font: None,
                bits,
                cap_w: START_DIB.0,
                cap_h: START_DIB.1,
                fonts: HashMap::new(),
            })
        }
    }

    /// Put the original font back and delete every cached one.
    fn drop_fonts(&mut self) {
        // SAFETY: the DC is ours; a font is deselected before it is deleted.
        unsafe {
            if let Some(old) = self.old_font {
                let _ = SelectObject(self.dc, old);
            }
            for (_, font) in self.fonts.drain() {
                let _ = DeleteObject(font.into());
            }
        }
    }

    /// Select the font for `(weight, px)`, creating it when needed.
    fn select(&mut self, weight: Weight, px: u32) -> bool {
        let key = (weight, px);
        let font = match self.fonts.get(&key) {
            Some(font) => *font,
            None => {
                if self.fonts.len() >= MAX_FONTS {
                    self.drop_fonts();
                }
                // SAFETY: plain GDI call; the face name is a static wide string.
                let font = unsafe {
                    CreateFontW(
                        -(px as i32),
                        0,
                        0,
                        0,
                        weight.gdi(),
                        0,
                        0,
                        0,
                        DEFAULT_CHARSET,
                        OUT_DEFAULT_PRECIS,
                        CLIP_DEFAULT_PRECIS,
                        ANTIALIASED_QUALITY,
                        u32::from(DEFAULT_PITCH.0) | u32::from(FF_DONTCARE.0),
                        w!("Segoe UI"),
                    )
                };
                if font.is_invalid() {
                    return false;
                }
                self.fonts.insert(key, font);
                font
            }
        };
        // SAFETY: the DC and the font are valid.
        let previous = unsafe { SelectObject(self.dc, font.into()) };
        if self.old_font.is_none() {
            self.old_font = Some(previous);
        }
        true
    }

    /// Make the DIB at least `w`x`h`; the pixels of a new one start at zero.
    fn ensure_capacity(&mut self, w: u32, h: u32) -> bool {
        if w <= self.cap_w && h <= self.cap_h {
            return true;
        }
        let (nw, nh) = (w.max(self.cap_w), h.max(self.cap_h));
        // SAFETY: the DC is valid; the new DIB is selected before the old one
        // is deleted, so the deleted bitmap is never selected.
        unsafe {
            let Some((bitmap, bits)) = make_dib(self.dc, nw, nh) else {
                return false;
            };
            let _ = SelectObject(self.dc, bitmap.into());
            let _ = DeleteObject(self.bitmap.into());
            self.bitmap = bitmap;
            self.bits = bits;
        }
        self.cap_w = nw;
        self.cap_h = nh;
        true
    }

    fn extent(&mut self, weight: Weight, px: u32, text: &str) -> Option<(u32, u32)> {
        if text.is_empty() || !self.select(weight, px) {
            return None;
        }
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut size = SIZE::default();
        // SAFETY: the DC is valid and `size` outlives the call.
        let ok = unsafe { GetTextExtentPoint32W(self.dc, &wide, &mut size) };
        if !ok.as_bool() {
            return None;
        }
        Some((size.cx.max(0) as u32, size.cy.max(0) as u32))
    }
}

impl TextSource for GdiText {
    fn metrics(&mut self, weight: Weight, px: u32) -> (u32, u32) {
        if !self.select(weight, px) {
            return (0, 0);
        }
        let mut tm = TEXTMETRICW::default();
        // SAFETY: the DC is valid and `tm` outlives the call.
        let ok = unsafe { GetTextMetricsW(self.dc, &mut tm) };
        if !ok.as_bool() {
            return (0, 0);
        }
        (tm.tmAscent.max(0) as u32, tm.tmHeight.max(0) as u32)
    }

    fn measure(&mut self, weight: Weight, px: u32, text: &str) -> (u32, u32) {
        self.extent(weight, px, text).unwrap_or((0, 0))
    }

    fn render(&mut self, weight: Weight, px: u32, text: &str) -> (u32, u32, Vec<u8>) {
        let Some((advance, h)) = self.extent(weight, px, text) else {
            return (0, 0, Vec::new());
        };
        if advance == 0 || h == 0 {
            return (0, 0, Vec::new());
        }
        // A margin on the right: the last glyph's edge can reach past the
        // advance width. `measure` stays the advance, for the layout.
        let w = advance + px / 4 + 2;
        if !self.ensure_capacity(w, h) {
            return (0, 0, Vec::new());
        }
        let wide: Vec<u16> = text.encode_utf16().collect();
        let stride = self.cap_w as usize;
        // SAFETY: `bits` points to `cap_w * cap_h` u32 pixels owned by the DIB,
        // and `w <= cap_w`, `h <= cap_h`. The region is zeroed before drawing
        // and read only after `GdiFlush` has finished GDI's batched writes.
        unsafe {
            for y in 0..h as usize {
                std::ptr::write_bytes(self.bits.add(y * stride), 0, w as usize);
            }
            let _ = TextOutW(self.dc, 0, 0, &wide);
            let _ = GdiFlush();
            let mut cover = Vec::with_capacity((w * h) as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let p = self.bits.add(y * stride + x).read();
                    let (r, g, b) = ((p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff);
                    cover.push(r.max(g).max(b) as u8);
                }
            }
            (w, h, cover)
        }
    }
}

impl Drop for GdiText {
    fn drop(&mut self) {
        self.drop_fonts();
        // SAFETY: the original bitmap goes back before our DIB and the DC are
        // deleted, so nothing deleted is still selected.
        unsafe {
            let _ = SelectObject(self.dc, self.old_bitmap);
            let _ = DeleteObject(self.bitmap.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const GIB_U: u64 = 1 << 30;

    fn gib(v: f64) -> u64 {
        (v * GIB) as u64
    }

    #[test]
    fn level_fps_edges() {
        assert_eq!(level(Metric::Fps, FPS_CAP as f64), Level::Normal);
        assert_eq!(level(Metric::Fps, 29.0), Level::Normal);
        assert_eq!(level(Metric::Fps, 28.99), Level::Amber);
        assert_eq!(level(Metric::Fps, 20.0), Level::Amber);
        assert_eq!(level(Metric::Fps, 19.99), Level::Red);
    }

    #[test]
    fn fps_level_uses_the_shown_number() {
        let at = |fps: f64| {
            let mut stats = full_stats();
            stats.fps = Some(fps);
            lines(&stats, 1080)
        };
        // 28.6 shows as "29": normal; 28.4 shows as "28": amber.
        assert_eq!((at(28.6).fps.as_str(), at(28.6).fps_level), ("29", Level::Normal));
        assert_eq!((at(28.4).fps.as_str(), at(28.4).fps_level), ("28", Level::Amber));
        assert_eq!((at(19.6).fps.as_str(), at(19.6).fps_level), ("20", Level::Amber));
        assert_eq!((at(19.4).fps.as_str(), at(19.4).fps_level), ("19", Level::Red));
        // The 1% low goes by the same rule: 1000 / 35 = 28.6 shows "29".
        let mut stats = full_stats();
        stats.history_ms = vec![35.0; 10];
        let l = lines(&stats, 1080);
        assert_eq!(l.lows, "1% low 29 fps · max 35.0 ms");
        assert_eq!(l.lows_level, Level::Normal);
    }

    #[test]
    fn strip_texts() {
        let mut stats = full_stats();
        let strip = |stats: &Stats| lines(stats, 1080).strip;
        let s = strip(&stats);
        assert_eq!((s.console, s.rt, s.rt_color), ("SERIES X", "RT OFF", MUTED));
        assert_eq!(s.out, "1920\u{d7}1080");
        stats.rays = Some(true);
        stats.console = Console::SeriesS;
        let s = strip(&stats);
        assert_eq!((s.console, s.rt, s.rt_color), ("SERIES S", "RT ON", GREEN));
        stats.rays = Some(false);
        assert_eq!((strip(&stats).rt, strip(&stats).rt_color), ("RT PEDIDO", AMBER));
        stats.size = (0, 0);
        assert_eq!(strip(&stats).out, "--");
        // Frame generation on: the strip shows the fps on screen.
        stats.shown_fps = Some(60.0);
        assert_eq!(strip(&stats).out, "FG x2 \u{b7} 60 fps");
    }

    #[test]
    fn level_percent_edges() {
        assert_eq!(level(Metric::Gpu, 89.99), Level::Normal);
        assert_eq!(level(Metric::Gpu, 90.0), Level::Amber);
        assert_eq!(level(Metric::Gpu, 97.99), Level::Amber);
        assert_eq!(level(Metric::Gpu, 98.0), Level::Red);
        assert_eq!(level(Metric::Cpu, 74.99), Level::Normal);
        assert_eq!(level(Metric::Cpu, 75.0), Level::Amber);
        assert_eq!(level(Metric::Cpu, 89.99), Level::Amber);
        assert_eq!(level(Metric::Cpu, 90.0), Level::Red);
    }

    #[test]
    fn level_fraction_edges() {
        assert_eq!(level(Metric::Ram, 0.79), Level::Normal);
        assert_eq!(level(Metric::Ram, 0.80), Level::Amber);
        assert_eq!(level(Metric::Ram, 0.89), Level::Amber);
        assert_eq!(level(Metric::Ram, 0.90), Level::Red);
        assert_eq!(level(Metric::Vram, 0.84), Level::Normal);
        assert_eq!(level(Metric::Vram, 0.85), Level::Amber);
        assert_eq!(level(Metric::Vram, 0.94), Level::Amber);
        assert_eq!(level(Metric::Vram, 0.95), Level::Red);
    }

    #[test]
    fn scale_steps() {
        assert_eq!(scale_for(1080), 1.0);
        assert_eq!(scale_for(2160), 2.0);
        assert_eq!(scale_for(720), 0.75);
        assert_eq!(scale_for(1440), 1.25);
        assert_eq!(scale_for(100), 0.75);
        assert_eq!(scale_for(20_000), 3.0);
    }

    fn full_stats() -> Stats {
        // 99 frames of 4 ms and one of 20 ms: 1% low 50 fps, max 20.0 ms.
        let mut history_ms = vec![4.0; 99];
        history_ms.push(20.0);
        Stats {
            fps: Some(239.6),
            ms: Some(4.17),
            history_ms,
            gpu_ms: Some(2.31),
            submit_ms: Some(1.0),
            draws: Some(2140),
            dropped: 0,
            cpu_pct: Some(12.0),
            core_pct: Some(40.0),
            size: (1920, 1080),
            window: None,
            ram_used: Some(gib(18.2)),
            ram_total: Some(gib(31.9)),
            commit: Some(gib(9.3)),
            vram_used: Some(gib(9.4)),
            vram_budget: Some(gib(15.4)),
            ..Default::default()
        }
    }

    #[test]
    fn lines_formats() {
        let l = lines(&full_stats(), 1080);
        assert_eq!(l.fps, "240");
        assert_eq!(l.ms, "4.2");
        assert_eq!(l.fps_level, Level::Normal);
        assert_eq!(l.lows, "1% low 50 fps · max 20.0 ms");
        // 50 fps is above the amber threshold now.
        assert_eq!(l.lows_level, Level::Normal);
        assert_eq!(l.rows[0].label, "GPU");
        assert_eq!(l.rows[0].value, "55% · 2.3 ms");
        assert_eq!(l.rows[1].label, "SUBMIT");
        assert_eq!(l.rows[1].value, "24% · 1.0 ms");
        assert_eq!(l.rows[2].value, "12% · core 40%");
        assert_eq!(l.rows[3].value, "18.2 / 31 GB");
        assert_eq!(l.rows[4].value, "9.4 / 15.4 GB");
        assert_eq!(l.notes[0].value, "1920\u{d7}1080");
        assert_eq!(l.notes[1].value, "2140 · drop 0");
        assert_eq!(l.notes[1].level, Level::Normal);
        assert_eq!(l.notes[2].value, "9.3 GB");
        assert_eq!(l.graph.len(), 200);
        assert_eq!(l.scale_q, 4);
        for row in &l.rows {
            assert!(row.fill_permille <= 1000);
        }
    }

    #[test]
    fn lines_missing_data() {
        let l = lines(&Stats::default(), 1080);
        assert_eq!(l.fps, "--");
        assert_eq!(l.ms, "--");
        assert_eq!(l.fps_level, Level::Normal);
        assert_eq!(l.lows, "");
        assert_eq!(l.lows_level, Level::Normal);
        assert!(l.graph.is_empty());
        for row in l.rows.iter().chain(&l.notes) {
            assert_eq!(row.value, "--");
            assert_eq!(row.fill_permille, 0);
            assert_eq!(row.level, Level::Normal);
        }
    }

    #[test]
    fn lines_overflow() {
        let mut stats = full_stats();
        stats.gpu_ms = Some(25.0);
        stats.ms = Some(10.0);
        stats.vram_used = Some(gib(20.0));
        let l = lines(&stats, 2160);
        assert_eq!(l.rows[0].value, "250% · 25.0 ms");
        assert_eq!(l.rows[0].fill_permille, 1000);
        assert_eq!(l.rows[0].level, Level::Red);
        assert_eq!(l.rows[4].fill_permille, 1000);
        assert_eq!(l.rows[4].level, Level::Red);
        assert_eq!(l.scale_q, 8);
        assert_eq!(l.graph.len(), 400);
    }

    #[test]
    fn lines_levels_follow_thresholds() {
        let mut stats = full_stats();
        stats.fps = Some(25.0);
        stats.cpu_pct = Some(80.0);
        stats.ram_total = Some(10 * GIB_U);
        stats.ram_used = Some(9 * GIB_U);
        stats.gpu_ms = Some(4.1);
        stats.submit_ms = Some(2.0);
        let l = lines(&stats, 1080);
        assert_eq!(l.fps_level, Level::Amber);
        assert_eq!(l.rows[0].level, Level::Red);
        assert_eq!(l.rows[1].level, Level::Normal);
        assert_eq!(l.rows[2].level, Level::Amber);
        assert_eq!(l.rows[3].level, Level::Red);
    }

    #[test]
    fn dropped_turns_draws_amber() {
        let mut stats = full_stats();
        stats.dropped = 3;
        let l = lines(&stats, 1080);
        assert_eq!(l.notes[1].value, "2140 · drop 3");
        assert_eq!(l.notes[1].level, Level::Amber);
    }

    #[test]
    fn level_orders_by_severity() {
        assert!(Level::Normal < Level::Amber && Level::Amber < Level::Red);
    }

    #[test]
    fn share_row_formats_and_guards() {
        let r = share_row("GPU", Some(14.9), Some(17.2));
        assert_eq!(r.value, "87% · 14.9 ms");
        assert_eq!(r.level, Level::Normal);
        assert_eq!(share_row("GPU", Some(1.0), Some(0.0)).value, "--");
        assert_eq!(share_row("GPU", None, Some(10.0)).value, "--");
        assert_eq!(share_row("GPU", Some(f64::NAN), Some(10.0)).value, "--");
        assert_eq!(share_row("GPU", Some(5.0), Some(10.0)).fill_permille, 500);
    }

    #[test]
    fn cpu_row_formats_and_takes_the_worse_level() {
        assert_eq!(cpu_row(Some(34.0), Some(97.0)).value, "34% · core 97%");
        assert_eq!(cpu_row(Some(34.0), Some(97.0)).level, Level::Red);
        assert_eq!(cpu_row(Some(34.0), Some(97.0)).fill_permille, 340);
        assert_eq!(cpu_row(Some(34.0), None).value, "34%");
        assert_eq!(cpu_row(Some(80.0), Some(10.0)).level, Level::Amber);
        assert_eq!(cpu_row(None, Some(50.0)).value, "--");
    }

    #[test]
    fn lows_follow_the_hud() {
        assert_eq!(lows(&[]), None);
        assert_eq!(lows(&[0.0, f32::NAN, -1.0]), None);
        assert_eq!(lows(&[8.0]), Some((125.0, 8.0)));
        let mut h = vec![4.0_f32; 99];
        h.push(20.0);
        assert_eq!(lows(&h), Some((50.0, 20.0)));
    }

    #[test]
    fn res_text_shows_the_window_only_when_it_differs() {
        assert_eq!(res_text((1920, 1080), None), "1920\u{d7}1080");
        assert_eq!(res_text((1920, 1080), Some((1920, 1080))), "1920\u{d7}1080");
        assert_eq!(
            res_text((1920, 1080), Some((2560, 1440))),
            "1920\u{d7}1080 \u{2192} 2560\u{d7}1440"
        );
    }

    #[test]
    fn columns_stretch_and_take_the_max() {
        assert!(columns(&[], 10).is_empty());
        assert!(columns(&[4.0], 0).is_empty());
        // Fewer samples than columns: each sample is stretched.
        assert_eq!(columns(&[1.0, 2.0], 4), vec![10, 10, 20, 20]);
        // More samples than columns: the maximum of each group.
        assert_eq!(columns(&[1.0, 5.0, 2.0, 3.0], 2), vec![50, 30]);
        // Saturating cast: NaN, negatives and huge values stay in range.
        assert_eq!(columns(&[f32::NAN, -3.0, 1e9], 3), vec![0, 0, u16::MAX]);
    }

    /// Solid boxes: every glyph is 0.6 px wide per em and as tall as its size.
    struct Fake;

    impl TextSource for Fake {
        fn metrics(&mut self, _: Weight, px: u32) -> (u32, u32) {
            ((px * 4).div_ceil(5), px)
        }
        fn measure(&mut self, _: Weight, px: u32, text: &str) -> (u32, u32) {
            (text.chars().count() as u32 * px * 6 / 10, px)
        }
        fn render(&mut self, weight: Weight, px: u32, text: &str) -> (u32, u32, Vec<u8>) {
            let (advance, h) = self.measure(weight, px, text);
            if advance == 0 {
                return (0, 0, Vec::new());
            }
            // Wider than the advance, like the real one: the margin is empty.
            let w = advance + px / 4 + 2;
            let mut cover = vec![0; (w * h) as usize];
            for row in 0..h as usize {
                cover[row * w as usize..row * w as usize + advance as usize].fill(255);
            }
            (w, h, cover)
        }
    }

    fn alpha(p: u32) -> u32 {
        p >> 24
    }

    fn channels(p: u32) -> [u32; 4] {
        [p & 0xff, (p >> 8) & 0xff, (p >> 16) & 0xff, p >> 24]
    }

    #[test]
    fn compose_sizes() {
        let l1 = lines(&full_stats(), 1080);
        let i1 = compose(&l1, &mut Fake);
        assert_eq!((i1.width, i1.height), (PANEL_W, PANEL_H));
        assert_eq!((PANEL_W, PANEL_H), (224, 320));
        assert_eq!(i1.pixels.len(), (PANEL_W * PANEL_H) as usize);
        let l2 = lines(&full_stats(), 2160);
        let i2 = compose(&l2, &mut Fake);
        assert_eq!((i2.width, i2.height), (2 * PANEL_W, 2 * PANEL_H));
    }

    #[test]
    fn basic_detail_is_shorter_and_has_no_graph() {
        let full = lines(&full_stats(), 1080);
        assert!(!full.basic);
        let basic = full.clone().into_basic();
        assert!(basic.basic && basic.lows.is_empty() && basic.graph.is_empty());
        assert_eq!(basic.rows[0].value, "55%");
        assert_eq!(basic.rows[2].value, "12%");
        assert_eq!(basic.rows[3].value, full.rows[3].value);
        let img = compose(&basic, &mut Fake);
        assert_eq!((img.width, img.height), (PANEL_W, BASIC_H));
        const { assert!(BASIC_H < PANEL_H) };
        // Where the graph is in the full panel there is only the bare background.
        let w = img.width as usize;
        let (y, bare) = ((GRAPH_Y + 2) as usize * w + w / 2, (TOP + HEADER_H + 3) as usize * w + w / 2);
        assert_eq!(img.pixels[y], img.pixels[bare]);
        let full_img = compose(&full, &mut Fake);
        assert_ne!(full_img.pixels[y], full_img.pixels[bare]);
        // The scale applies to the lower height too.
        let big = compose(&lines(&full_stats(), 2160).into_basic(), &mut Fake);
        assert_eq!((big.width, big.height), (2 * PANEL_W, 2 * BASIC_H));
    }

    #[test]
    fn compose_draws_the_strip_rule() {
        let img = compose(&lines(&full_stats(), 1080), &mut Fake);
        let w = img.width as usize;
        let at = |x: u32, y: u32| channels(img.pixels[y as usize * w + x as usize]);
        // The rule is the accent colour over the background; below it, bare background.
        let rule = at(PAD + 3, PAD + 29);
        assert!(rule[0] > 100 && rule[0] > rule[1] + 50, "{rule:?}");
        assert!(at(PAD + 3, TOP - 1)[0] < 60, "{:?}", at(PAD + 3, TOP - 1));
        // The rule spans the paddings, not the whole width.
        assert_eq!(alpha(img.pixels[(PAD as usize + 29) * w + 2]), 178);
        // The strip stays inside the space above the header.
        const { assert!(PAD + 29 < TOP) };
    }

    #[test]
    fn compose_target_guide_at_33ms() {
        // No history: the graph holds only its background and the guide.
        let img = compose(&lines(&Stats::default(), 1080), &mut Fake);
        let w = img.width as usize;
        let (gy1, gh) = ((GRAPH_Y + GRAPH_H) as f32, GRAPH_H as f32);
        let row = |ms: f32| (gy1 - (ms * 10.0 / GRAPH_CEIL * gh).round()) as usize;
        let px = |y: usize| img.pixels[y * w + PAD as usize + 5];
        let guide = row(TARGET_GUIDE_MS);
        assert_ne!(px(guide), px(guide - 3));
        assert!(channels(px(guide))[1] > channels(px(guide - 3))[1] + 30);
        // The old 16.7 ms guide is gone: that row looks like the bare graph.
        assert_eq!(px(row(16.7)), px(row(16.7) + 2));
        // 33.3 ms is half of the 66.7 ms ceiling.
        assert_eq!(guide, (gy1 - (gh / 2.0).round()) as usize);
    }

    #[test]
    fn compose_menu_sizes_and_highlight() {
        let row = |label, picked, pending| MenuRow { label, value: "Apagado".into(), picked, pending };
        let view = |scale_q| MenuView {
            rows: vec![row("Uno", false, false), row("Dos", true, true), row("Tres", false, false)],
            note: "nota".into(),
            scale_q,
        };
        for (scale_q, s) in [(4_u32, 1_u32), (8, 2)] {
            let img = compose_menu(&view(scale_q), &mut Fake);
            assert_eq!((img.width, img.height), (MENU_W * s, menu_h(3) * s));
            assert_eq!(alpha(img.pixels[0]), 0);
            let w = img.width as usize;
            let at = |x: u32, y: u32| channels(img.pixels[(y * s) as usize * w + (x * s) as usize]);
            // Row 1 is picked: bar in the accent colour, highlight lighter than row 0.
            let (picked_top, plain_top) = (MENU_ROWS_Y + MENU_ROW_STEP, MENU_ROWS_Y);
            let bar_x = MENU_PAD / 2 + 1;
            assert_eq!(at(bar_x, picked_top + 2), [u32::from(ACCENT[0]), u32::from(ACCENT[1]), u32::from(ACCENT[2]), 255]);
            let (lit, bare) = (at(MENU_PAD / 2 + MENU_BAR_W + 1, picked_top + 2), at(MENU_PAD / 2 + MENU_BAR_W + 1, plain_top + 2));
            assert!(lit[1] > bare[1], "{lit:?} vs {bare:?}");
            // The menu background is more opaque than the panel's.
            assert!(alpha(img.pixels[(h_mid(&img)) * w + w / 2]) >= u32::from(MENU_BG.1) - 2);
        }
    }

    /// A row in the empty lower middle of the image (the note line is short).
    fn h_mid(img: &Image) -> usize {
        img.height as usize - img.height as usize / 40 - 2
    }

    #[test]
    fn compose_menu_without_rows_still_draws() {
        let view = MenuView { rows: Vec::new(), note: String::new(), scale_q: 4 };
        let img = compose_menu(&view, &mut Fake);
        assert_eq!((img.width, img.height), (MENU_W, menu_h(0)));
    }

    #[test]
    fn compose_background_and_corner() {
        for height in [1080, 2160] {
            let l = lines(&full_stats(), height);
            let img = compose(&l, &mut Fake);
            let (w, h) = (img.width as usize, img.height as usize);
            // The very corner is outside the rounded shape.
            assert_eq!(alpha(img.pixels[0]), 0);
            assert_eq!(alpha(img.pixels[w - 1]), 0);
            // Free background near the bottom, away from text and bars.
            let p = img.pixels[(h - h / 40 - 2) * w + w / 2];
            let a = alpha(p);
            assert!((172..=184).contains(&a), "background alpha {a}");
        }
    }

    #[test]
    fn compose_bar_takes_the_level_colour() {
        let mut stats = full_stats();
        stats.gpu_ms = Some(9.9);
        stats.ms = Some(10.0);
        let l = lines(&stats, 1080);
        assert_eq!(l.rows[0].level, Level::Red);
        let img = compose(&l, &mut Fake);
        // Row 0 bar: three rows from ROW_FIRST + 16, filled from x = PAD.
        let w = img.width as usize;
        let y = (ROW_FIRST + 16 + 2) as usize;
        let p = img.pixels[y * w + PAD as usize + 2];
        assert_eq!(channels(p), [255, 84, 84, 255]);
        // The track on the empty side is not the fill colour.
        let t = img.pixels[(y - 1) * w + (w - PAD as usize - 1)];
        assert_ne!(channels(t)[..3], [255, 84, 84]);
    }

    #[test]
    fn compose_graph_columns_take_the_level_colour() {
        let mut stats = full_stats();
        stats.history_ms = vec![60.0; 10];
        let l = lines(&stats, 1080);
        let img = compose(&l, &mut Fake);
        // 60 ms is 17 fps: red, as tall as the ceiling allows.
        let w = img.width as usize;
        let gy1 = (GRAPH_Y + GRAPH_H) as usize;
        let tall = (600.0 / GRAPH_CEIL * GRAPH_H as f32).round() as usize;
        let x = PAD as usize + 5;
        assert_eq!(channels(img.pixels[(gy1 - 1) * w + x]), [255, 84, 84, 255]);
        assert_eq!(channels(img.pixels[(gy1 - tall) * w + x]), [255, 84, 84, 255]);
        // Above the column it is only the faint graph background.
        assert!(alpha(img.pixels[(gy1 - tall - 1) * w + x]) < 255);
    }

    #[test]
    fn compose_graph_amber_between_20_and_29_fps() {
        let mut stats = full_stats();
        stats.history_ms = vec![40.0; 10];
        let img = compose(&lines(&stats, 1080), &mut Fake);
        let gy1 = (GRAPH_Y + GRAPH_H) as usize;
        assert_eq!(channels(img.pixels[(gy1 - 1) * img.width as usize + PAD as usize + 5]), [255, 179, 64, 255]);
    }

    #[test]
    fn compose_graph_green_for_fast_frames() {
        let mut stats = full_stats();
        stats.history_ms = vec![8.0; 10];
        let img = compose(&lines(&stats, 1080), &mut Fake);
        let y = (GRAPH_Y + GRAPH_H) as usize - 1;
        assert_eq!(channels(img.pixels[y * img.width as usize + PAD as usize + 5]), [72, 199, 142, 255]);
    }

    #[test]
    fn compose_is_premultiplied() {
        let l = lines(&full_stats(), 1440);
        let img = compose(&l, &mut Fake);
        for p in &img.pixels {
            let [r, g, b, a] = channels(*p);
            assert!(r <= a && g <= a && b <= a, "{r} {g} {b} {a}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn gdi_digits_have_coverage_and_fixed_width() {
        let Some(mut gdi) = GdiText::new() else {
            panic!("GDI is not available");
        };
        let (w, h, cover) = gdi.render(Weight::Semibold, 13, "0123456789");
        assert!(w > 0 && h > 0);
        assert_eq!(cover.len(), (w * h) as usize);
        assert!(cover.iter().any(|c| *c > 0));
        let narrow = gdi.measure(Weight::Bold, 28, "1111111");
        let wide = gdi.measure(Weight::Bold, 28, "0000000");
        assert_eq!(narrow.0, wide.0);
        let (ascent, cell) = gdi.metrics(Weight::Bold, 28);
        assert!(ascent > 0 && cell >= ascent);
        // The raster has a margin on the right; the measure is the advance.
        let (rw, _, _) = gdi.render(Weight::Bold, 28, "0000000");
        assert!(rw > wide.0);
    }

    #[cfg(windows)]
    #[test]
    fn gdi_grows_the_dib_and_bounds_the_font_cache() {
        let mut gdi = GdiText::new().expect("GDI");
        let long = "0123456789 0123456789 0123456789 0123456789 0123456789";
        let (w, h, cover) = gdi.render(Weight::Bold, 40, long);
        assert!(w > START_DIB.0);
        assert_eq!(cover.len(), (w * h) as usize);
        assert!(cover.iter().any(|c| *c > 0));
        for px in 8..8 + 3 * MAX_FONTS as u32 {
            let _ = gdi.measure(Weight::Semibold, px, "abc");
            assert!(gdi.fonts.len() <= MAX_FONTS);
        }
        // Still works after the cache was emptied.
        let (_, _, again) = gdi.render(Weight::Semibold, 13, "42");
        assert!(again.iter().any(|c| *c > 0));
    }

    #[cfg(windows)]
    #[test]
    fn compose_with_gdi_text() {
        let mut gdi = GdiText::new().expect("GDI");
        let l = lines(&full_stats(), 1080);
        let img = compose(&l, &mut gdi);
        assert_eq!((img.width, img.height), (PANEL_W, PANEL_H));
        assert_eq!(alpha(img.pixels[0]), 0);
        let menu = MenuView {
            rows: vec![MenuRow { label: "Consola", value: "Series X".into(), picked: true, pending: true }],
            note: "Enter otra vez".into(),
            scale_q: 4,
        };
        let img = compose_menu(&menu, &mut gdi);
        assert_eq!((img.width, img.height), (MENU_W, menu_h(1)));
    }

    /// The widest realistic text of every row and note, measured with the real
    /// font at 1x: label, a gap and value must fit between the paddings.
    #[cfg(windows)]
    #[test]
    fn worst_case_rows_fit_with_gdi() {
        let mut gdi = GdiText::new().expect("GDI");
        let stats = Stats {
            fps: Some(999.0),
            ms: Some(999.9),
            history_ms: vec![999.9; 4],
            gpu_ms: Some(999.9),
            submit_ms: Some(999.9),
            draws: Some(99_999),
            dropped: 9_999,
            cpu_pct: Some(100.0),
            core_pct: Some(100.0),
            size: (3840, 2160),
            window: Some((7680, 4320)),
            ram_used: Some(gib(127.9)),
            ram_total: Some(gib(128.0)),
            commit: Some(gib(127.9)),
            vram_used: Some(gib(99.9)),
            vram_budget: Some(gib(99.9)),
            rays: Some(false),
            console: Console::SeriesS,
            shown_fps: Some(999.0),
        };
        let l = lines(&stats, 1080);
        let avail = GRAPH_W;
        // The strip: name and console on one line, ray tracing and output on the other.
        let name = gdi.measure(Weight::Bold, 11, "VICTORY CHILEAN").0;
        let console = gdi.measure(Weight::Semibold, 11, l.strip.console).0;
        assert!(name + 8 + console <= avail, "strip line 1: {name} + {console} > {avail}");
        let rt = gdi.measure(Weight::Semibold, 11, l.strip.rt).0;
        let out = gdi.measure(Weight::Semibold, 11, &l.strip.out).0;
        assert!(rt + 8 + out <= avail, "strip line 2: {rt} + {out} > {avail}");
        // The header: the number, its unit, and the frame time.
        let number = gdi.measure(Weight::Bold, 28, &l.fps).0;
        let unit = gdi.measure(Weight::Semibold, 11, &format!("/ {FPS_CAP} fps")).0;
        let ms = gdi.measure(Weight::Semibold, 15, &l.ms).0 + gdi.measure(Weight::Semibold, 11, "ms").0;
        assert!(number + 5 + unit + 8 + ms <= avail, "header: {number} {unit} {ms} > {avail}");
        for row in l.rows.iter().chain(&l.notes) {
            let label = gdi.measure(Weight::Semibold, 11, row.label).0;
            let value = gdi.measure(Weight::Semibold, 13, &row.value).0;
            assert!(label > 0 && value > 0, "{} measured empty", row.label);
            assert!(label + 8 + value <= avail, "{}: {label} + {value} > {avail}", row.label);
        }
        let lows = gdi.measure(Weight::Semibold, 11, "1% low 100 fps · max 999.9 ms").0;
        assert!(lows <= avail, "lows line: {lows} > {avail}");
    }

    /// Both non-ASCII symbols go through UTF-16 and draw something.
    #[cfg(windows)]
    #[test]
    fn gdi_draws_the_resolution_symbols() {
        let mut gdi = GdiText::new().expect("GDI");
        for s in ["\u{d7}", "\u{2192}", "\u{b7}"] {
            assert!(gdi.measure(Weight::Semibold, 13, s).0 > 0, "{s} has no width");
            let (_, _, cover) = gdi.render(Weight::Semibold, 13, s);
            assert!(cover.iter().any(|c| *c > 0), "{s} drew nothing");
        }
    }

    /// The menu's arrows, guillemets and accents go through UTF-16 and draw
    /// something, and its key line fits the box.
    #[cfg(windows)]
    #[test]
    fn gdi_draws_menu_symbols() {
        let mut gdi = GdiText::new().expect("GDI");
        for s in ["\u{2191}", "\u{2193}", "\u{2190}", "\u{2192}", "\u{2039}", "\u{203a}", "\u{e1}", "\u{e9}", "\u{f3}", "\u{f1}"] {
            assert!(gdi.measure(Weight::Semibold, 13, s).0 > 0, "{s} has no width");
            let (_, _, cover) = gdi.render(Weight::Semibold, 13, s);
            assert!(cover.iter().any(|c| *c > 0), "{s} drew nothing");
        }
        let hint = gdi.measure(Weight::Semibold, 11, MENU_HINT).0;
        assert!(hint <= MENU_W - 2 * MENU_PAD, "key line: {hint} > {}", MENU_W - 2 * MENU_PAD);
    }
}
