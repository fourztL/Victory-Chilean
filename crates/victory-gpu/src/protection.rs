//! Diagnostics: which kind of memory the copies between the title and the
//! card touch, by the protection the title asked for when it made the memory.
//! Nothing here changes what the copies do; it only counts. `VICTORY_SYNC_BY_PROTECTION=1`
//! turns it on (off otherwise: nothing is noted and nothing is counted), and
//! the counts are in diagnostics builds only. The numbers are logged with the
//! frame-rate line.
//!
//! The registry of what the title asked for is a lock of its own, a leaf:
//! while it is held nothing is called, nothing is written to the log and no
//! other lock is taken.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

// The protection constants are the public values of winnt.h: the host's
// (PAGE_NOACCESS 0x1, PAGE_READWRITE 0x4, PAGE_NOCACHE 0x200,
// PAGE_WRITECOMBINE 0x400) and the graphics ones (PAGE_GRAPHICS_NOACCESS
// 0x800, PAGE_GRAPHICS_READONLY 0x1000, PAGE_GRAPHICS_READWRITE 0x2000,
// PAGE_GRAPHICS_COHERENT 0x20000, PAGE_GRAPHICS_NOCACHE 0x40000).
/// The bits of the protection that say how the CPU reaches the memory.
const CPU_BITS: u32 = 0xff;
/// PAGE_GRAPHICS_NOACCESS up to PAGE_GRAPHICS_NOCACHE: the graphics bits.
const GRAPHICS_BITS: u32 = 0x7_F800;
/// PAGE_WRITECOMBINE.
const WRITE_COMBINE: u32 = 0x400;
/// PAGE_GRAPHICS_COHERENT.
const GRAPHICS_COHERENT: u32 = 0x2_0000;
/// The XMem flag of memory below 4 GiB (32-bit addresses).
const BITS_32: u64 = 4;

/// The most reservations and commits kept, and the most mapped ranges.
const RANGES_MOST: usize = 1 << 16;
const MAPPED_MOST: usize = 1 << 20;

/// What kind of memory a protection makes, in the order the kinds win.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Memory below 4 GiB.
    Bits32,
    /// No graphics bits: the CPU's alone.
    CpuOnly,
    /// Graphics bits and no access for the CPU, as reserved (0x801 is no
    /// access for either). The title fills it with physical pages later, and
    /// what those pages allow is not told (`XMemMapPhysicalPages` takes no
    /// protection), so this does not say the CPU never reads them.
    GpuNoCpu,
    WriteCombined,
    Coherent,
    /// The rest with graphics bits (cached, not coherent).
    Cached,
    /// An address nothing was noted for.
    Unknown,
}

pub(crate) const CLASSES: [Class; 7] = [
    Class::Bits32,
    Class::CpuOnly,
    Class::GpuNoCpu,
    Class::WriteCombined,
    Class::Coherent,
    Class::Cached,
    Class::Unknown,
];

impl Class {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Class::Bits32 => "32-bit",
            Class::CpuOnly => "cpu-only",
            Class::GpuNoCpu => "gpu-noaccess",
            Class::WriteCombined => "write-combined",
            Class::Coherent => "coherent",
            Class::Cached => "cached",
            Class::Unknown => "unknown",
        }
    }
}

/// The class of memory the title asked for with `protect` (the console's
/// protection) and the XMem `flags`.
pub(crate) fn class_of(protect: u32, flags: u64) -> Class {
    if flags & BITS_32 != 0 {
        return Class::Bits32;
    }
    if protect & GRAPHICS_BITS == 0 {
        return Class::CpuOnly;
    }
    let cpu = protect & CPU_BITS;
    if cpu == 0 || cpu == 1 {
        Class::GpuNoCpu
    } else if protect & WRITE_COMBINE != 0 {
        Class::WriteCombined
    } else if protect & GRAPHICS_COHERENT != 0 {
        Class::Coherent
    } else {
        Class::Cached
    }
}

#[derive(Clone, Copy)]
struct Entry {
    /// What the title asked for (kept for reading the registry in a debugger).
    #[allow(dead_code)]
    protect: u32,
    flags: u64,
    class: Class,
}

/// A stretch of addresses from `from` on that is of one class and mapped or
/// not, as far as `to`, as the registry said at `generation`.
#[derive(Clone, Copy)]
struct Span {
    generation: u64,
    from: usize,
    to: usize,
    class: Class,
    mapped: bool,
}

impl Span {
    /// Whether this answer still holds for `at` while the registry is at
    /// `generation`.
    fn holds(&self, generation: u64, at: usize) -> bool {
        self.generation == generation && self.from <= at && at < self.to
    }
}

/// Takes `[from, to)` out of the ranges of `map` (start to (end, value)),
/// cutting the ranges that reach beyond it. A piece left over that does not
/// fit under `cap` is lost; returns how many are.
fn carve<V: Copy>(map: &mut BTreeMap<usize, (usize, V)>, from: usize, to: usize, cap: usize) -> u64 {
    let mut lost = 0;
    if from >= to {
        return 0;
    }
    loop {
        // The last range that starts before `to` is the first to reach into
        // `[from, to)`, if any does.
        let found = map
            .range(..to)
            .next_back()
            .filter(|r| (r.1).0 > from)
            .map(|(start, range)| (*start, range.0, range.1));
        let Some((start, end, value)) = found else {
            return lost;
        };
        map.remove(&start);
        if start < from {
            if map.len() < cap {
                map.insert(start, (from, value));
            } else {
                lost += 1;
            }
        }
        if end > to {
            if map.len() < cap {
                map.insert(to, (end, value));
            } else {
                lost += 1;
            }
        }
    }
}

/// The range of `map` that holds `at`: its end and value.
fn holding<V: Copy>(map: &BTreeMap<usize, (usize, V)>, at: usize) -> Option<(usize, V)> {
    map.range(..=at).next_back().filter(|r| (r.1).0 > at).map(|(_, range)| *range)
}

/// Where the first range of `map` after `at` starts.
fn next_start<V>(map: &BTreeMap<usize, (usize, V)>, at: usize) -> usize {
    map.range((Excluded(at), Unbounded)).next().map_or(usize::MAX, |(start, _)| *start)
}

/// What the title asked for, by address: the reservations, the commits
/// (which rule over the reservation they lie in) and the ranges shown by
/// physical pages.
pub(crate) struct Registry {
    reserves: BTreeMap<usize, (usize, Entry)>,
    commits: BTreeMap<usize, (usize, Entry)>,
    mapped: BTreeMap<usize, (usize, ())>,
    /// Ranges that did not fit and were left out.
    dropped: u64,
    /// The most reservations, commits and mapped ranges.
    caps: [usize; 3],
    /// Goes up with every change.
    generation: u64,
}

impl Registry {
    pub(crate) const fn new() -> Self {
        Self::with_caps(RANGES_MOST, RANGES_MOST, MAPPED_MOST)
    }

    pub(crate) const fn with_caps(reserves: usize, commits: usize, mapped: usize) -> Self {
        Registry {
            reserves: BTreeMap::new(),
            commits: BTreeMap::new(),
            mapped: BTreeMap::new(),
            dropped: 0,
            caps: [reserves, commits, mapped],
            generation: 0,
        }
    }

    /// The reservation that holds `at`.
    fn reservation(&self, at: usize) -> Option<Entry> {
        holding(&self.reserves, at).map(|r| r.1)
    }

    /// Whether a reservation starts at `at`.
    fn starts(&self, at: usize) -> bool {
        self.reserves.contains_key(&at)
    }

    /// The title asked for `[at, at + len)` with `protect` and `flags`: a
    /// reservation, or a commit inside one. The latest asking rules where
    /// they overlap. A commit has the 32-bit flag of its reservation.
    pub(crate) fn ask(&mut self, at: usize, len: usize, protect: u32, flags: u64, reserve: bool) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        let mut flags = flags;
        if !reserve && let Some(held) = self.reservation(at) {
            flags |= held.flags & BITS_32;
        }
        let entry = Entry { protect, flags, class: class_of(protect, flags) };
        if reserve {
            // A new reservation takes what was committed there before.
            self.dropped += carve(&mut self.commits, at, end, self.caps[1]);
            self.dropped += carve(&mut self.reserves, at, end, self.caps[0]);
            if self.reserves.len() < self.caps[0] {
                self.reserves.insert(at, (end, entry));
            } else {
                self.dropped += 1;
            }
        } else {
            self.dropped += carve(&mut self.commits, at, end, self.caps[1]);
            if self.commits.len() < self.caps[1] {
                self.commits.insert(at, (end, entry));
            } else {
                self.dropped += 1;
            }
        }
        self.generation += 1;
    }

    /// `[at, at + len)` was released: the reservation, what was committed
    /// and what was mapped there. With `len` 0, the reservation that starts
    /// at `at`, all of it (if none does, nothing).
    pub(crate) fn release(&mut self, at: usize, len: usize) {
        let end = if len == 0 {
            match self.reserves.get(&at) {
                Some(range) => range.0,
                None => return,
            }
        } else {
            at.saturating_add(len)
        };
        self.dropped += carve(&mut self.reserves, at, end, self.caps[0]);
        self.dropped += carve(&mut self.commits, at, end, self.caps[1]);
        self.dropped += carve(&mut self.mapped, at, end, self.caps[2]);
        self.generation += 1;
    }

    /// `[at, at + len)` was decommitted: what the reservation says is left.
    /// With `len` 0, all of the reservation that starts at `at`.
    pub(crate) fn decommit(&mut self, at: usize, len: usize) {
        let end = if len == 0 {
            match self.reserves.get(&at) {
                Some(range) => range.0,
                None => return,
            }
        } else {
            at.saturating_add(len)
        };
        self.dropped += carve(&mut self.commits, at, end, self.caps[1]);
        self.generation += 1;
    }

    /// `[at, at + len)` is shown by physical pages now. Ranges that touch are
    /// joined.
    pub(crate) fn map(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let (mut from, mut to) = (at, at.saturating_add(len));
        let before = self
            .mapped
            .range(..=from)
            .next_back()
            .filter(|r| (r.1).0 >= from)
            .map(|(start, range)| (*start, range.0));
        if let Some((start, end)) = before {
            self.mapped.remove(&start);
            (from, to) = (start, to.max(end));
        }
        loop {
            let next = self.mapped.range(from..=to).next().map(|(start, range)| (*start, range.0));
            let Some((start, end)) = next else {
                break;
            };
            self.mapped.remove(&start);
            to = to.max(end);
        }
        if self.mapped.len() < self.caps[2] {
            self.mapped.insert(from, (to, ()));
        } else {
            self.dropped += 1;
        }
        self.generation += 1;
    }

    /// `[at, at + len)` is not shown by physical pages any more.
    pub(crate) fn unmap(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        self.dropped += carve(&mut self.mapped, at, at.saturating_add(len), self.caps[2]);
        self.generation += 1;
    }

    /// The class of `at`, and whether it is shown by physical pages, as far
    /// as one answer goes.
    fn span_at(&self, at: usize) -> Span {
        let commit = holding(&self.commits, at);
        let reserve = holding(&self.reserves, at);
        let mapped = holding(&self.mapped, at);
        let class = match (commit, reserve) {
            (Some((_, entry)), _) | (None, Some((_, entry))) => entry.class,
            (None, None) => Class::Unknown,
        };
        let to = [
            commit.map_or(usize::MAX, |r| r.0),
            next_start(&self.commits, at),
            reserve.map_or(usize::MAX, |r| r.0),
            next_start(&self.reserves, at),
            mapped.map_or(usize::MAX, |r| r.0),
            next_start(&self.mapped, at),
        ]
        .into_iter()
        .min()
        .unwrap_or(usize::MAX);
        Span { generation: self.generation, from: at, to, class, mapped: mapped.is_some() }
    }

    /// The class of the byte at `at` and whether physical pages show it.
    #[cfg(test)]
    pub(crate) fn class_at(&self, at: usize) -> (Class, bool) {
        let span = self.span_at(at);
        (span.class, span.mapped)
    }

    /// Calls `f(class, mapped, from, to)` for the stretches of `[at, at +
    /// len)` where the class and the mapping stay the same.
    pub(crate) fn segments(&self, at: usize, len: usize, mut f: impl FnMut(Class, bool, usize, usize)) {
        let end = at.saturating_add(len);
        let mut at = at;
        let mut open: Option<(Class, bool, usize, usize)> = None;
        while at < end {
            let span = self.span_at(at);
            let to = span.to.min(end);
            let same = open.is_some_and(|o| o.0 == span.class && o.1 == span.mapped);
            if same {
                if let Some(o) = open.as_mut() {
                    o.3 = to;
                }
            } else {
                if let Some(o) = open.take() {
                    f(o.0, o.1, o.2, o.3);
                }
                open = Some((span.class, span.mapped, at, to));
            }
            at = to;
        }
        if let Some(o) = open {
            f(o.0, o.1, o.2, o.3);
        }
    }
}

static REGISTRY: RwLock<Registry> = RwLock::new(Registry::new());

/// [`Registry::generation`] as of the last change, for the threads' caches.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Whether the counting is on (`VICTORY_SYNC_BY_PROTECTION=1`; diagnostics
/// builds only). Off: nothing is noted and nothing is counted.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_BY_PROTECTION").is_some_and(|v| v == "1"))
}

/// Changes the registry with `f` under its lock and tells the threads'
/// caches.
fn change(f: impl FnOnce(&mut Registry)) {
    let mut registry = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    f(&mut registry);
    GENERATION.store(registry.generation, Ordering::Release);
}

/// The title asked for `[at, at + len)` with the console's `protect` and the
/// XMem `flags`: a reservation if `reserve`, else a commit.
pub fn title_protection_asked(at: usize, len: usize, protect: u32, flags: u64, reserve: bool) {
    if !on() {
        return;
    }
    change(|r| r.ask(at, len, protect, flags, reserve));
}

/// The title released `[at, at + len)`; `len` 0 is a whole reservation.
pub fn title_protection_released(at: usize, len: usize) {
    if !on() {
        return;
    }
    let mut len = len;
    // Where no reservation of ours starts, the system says how far the
    // memory goes (asked before the lock is taken).
    if len == 0 && !REGISTRY.read().unwrap_or_else(|e| e.into_inner()).starts(at) {
        len = region_size(at);
    }
    change(|r| r.release(at, len));
}

/// The title decommitted `[at, at + len)`; `len` 0 is the whole of a
/// reservation.
pub fn title_protection_decommitted(at: usize, len: usize) {
    if !on() {
        return;
    }
    change(|r| r.decommit(at, len));
}

/// `[at, at + len)` is shown by physical pages now.
pub fn title_pages_mapped(at: usize, len: usize) {
    if !on() {
        return;
    }
    change(|r| r.map(at, len));
}

/// `[at, at + len)` is not shown by physical pages any more.
pub fn title_pages_unmapped(at: usize, len: usize) {
    if !on() {
        return;
    }
    change(|r| r.unmap(at, len));
}

/// The bytes of `[at, at + len)` by the class the title asked for, in the
/// order of [`CLASSES`] (for the in-place census); `None` while the counting
/// is off.
#[cfg(feature = "diagnostics")]
pub(crate) fn bytes_by_class(at: usize, len: usize) -> Option<[u64; 7]> {
    if !on() {
        return None;
    }
    let mut bytes = [0u64; 7];
    let registry = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    // (Only the array is added to while the lock is held.)
    registry.segments(at, len, |class, _, from, to| bytes[class as usize] += (to - from) as u64);
    Some(bytes)
}

/// Without the diagnostics feature nothing is noted: nothing to say.
#[cfg(not(feature = "diagnostics"))]
pub(crate) fn bytes_by_class(_at: usize, _len: usize) -> Option<[u64; 7]> {
    None
}

/// The bytes from `at` that the system says are alike (0 if it does not know).
fn region_size(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 { 0 } else { m.RegionSize }
}

/// What the counts are of.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// What shaders wrote, put back into title memory.
    Back,
    /// Copies compared with their snapshot.
    Compared,
    /// Copies refreshed from title memory.
    Refreshed,
    /// Watched ranges looked at.
    Checked,
    /// Ranges copied whole.
    Whole,
    /// The title's own copies between its buffers (by destination).
    Copied,
    /// Texture memory read.
    Textures,
}

#[cfg(feature = "diagnostics")]
const KINDS: usize = 7;
/// Slots of a kind: each class, not mapped and mapped by physical pages.
#[cfg(feature = "diagnostics")]
const SLOTS: usize = CLASSES.len() * 2;

/// By kind and slot: bytes and pieces since the last [`take`].
#[cfg(feature = "diagnostics")]
static COUNTS: [[[AtomicU64; 2]; SLOTS]; KINDS] =
    [const { [const { [const { AtomicU64::new(0) }; 2] }; SLOTS] }; KINDS];

#[cfg(feature = "diagnostics")]
thread_local! {
    /// The last answer this thread got from the registry.
    static LAST: std::cell::Cell<Span> = const {
        std::cell::Cell::new(Span { generation: u64::MAX, from: 0, to: 0, class: Class::Unknown, mapped: false })
    };
}

/// The class of `at`, whether physical pages show it, and where that stops
/// being so. Asked of the registry only when this thread's last answer does
/// not hold.
#[cfg(feature = "diagnostics")]
fn lookup(at: usize) -> (Class, bool, usize) {
    let generation = GENERATION.load(Ordering::Acquire);
    if let Ok(Some(hit)) = LAST.try_with(|last| {
        let span = last.get();
        span.holds(generation, at).then_some((span.class, span.mapped, span.to))
    }) {
        return hit;
    }
    let span = REGISTRY.read().unwrap_or_else(|e| e.into_inner()).span_at(at);
    let _ = LAST.try_with(|last| last.set(span));
    (span.class, span.mapped, span.to)
}

#[cfg(feature = "diagnostics")]
fn add(kind: Kind, class: Class, mapped: bool, bytes: usize, pieces: u64) {
    let slot = &COUNTS[kind as usize][class as usize * 2 + usize::from(mapped)];
    slot[0].fetch_add(bytes as u64, Ordering::Relaxed);
    slot[1].fetch_add(pieces, Ordering::Relaxed);
}

/// `len` bytes at `at` were synced: shared out over the classes they lie in,
/// one piece for each class touched.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_range(kind: Kind, at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (class, mapped, to) = lookup(at);
    if to >= at.saturating_add(len) {
        add(kind, class, mapped, len, 1);
        return;
    }
    let registry = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    // (Only counters are added to while the lock is held.)
    registry.segments(at, len, |class, mapped, from, to| add(kind, class, mapped, to - from, 1));
}

/// `bytes` bytes, a piece that starts at `at`, were synced: all counted in
/// the class of `at`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_at(kind: Kind, at: usize, bytes: usize) {
    if bytes == 0 {
        return;
    }
    let (class, mapped, _) = lookup(at);
    add(kind, class, mapped, bytes, 1);
}

/// The counts of a stretch of frames.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Taken {
    counts: [[[u64; 2]; SLOTS]; KINDS],
}

/// The counts since the last call, which start again from 0.
#[cfg(feature = "diagnostics")]
pub(crate) fn take() -> Taken {
    let mut taken = Taken::default();
    if !on() {
        return taken;
    }
    for (kind, slots) in COUNTS.iter().enumerate() {
        for (slot, counter) in slots.iter().enumerate() {
            for i in 0..2 {
                taken.counts[kind][slot][i] = counter[i].swap(0, Ordering::Relaxed);
            }
        }
    }
    taken
}

/// One kind's counts as text: per class, MB and pieces a frame (and the MB
/// of them shown by physical pages, in brackets), then the total.
#[cfg(feature = "diagnostics")]
fn kind_text(counts: &[[u64; 2]; SLOTS], frames: f64) -> String {
    let mb = |bytes: u64| bytes as f64 / 1e6 / frames;
    let mut parts: Vec<String> = Vec::new();
    let mut total = 0;
    for class in CLASSES {
        let [plain_bytes, plain_pieces] = counts[class as usize * 2];
        let [mapped_bytes, mapped_pieces] = counts[class as usize * 2 + 1];
        let (bytes, pieces) = (plain_bytes + mapped_bytes, plain_pieces + mapped_pieces);
        if bytes == 0 && pieces == 0 {
            continue;
        }
        total += bytes;
        let mut text = format!("{} {:.1}/{:.0}", class.label(), mb(bytes), pieces as f64 / frames);
        if mapped_bytes > 0 {
            text.push_str(&format!(" [{:.1}]", mb(mapped_bytes)));
        }
        parts.push(text);
    }
    if parts.is_empty() {
        return "none".into();
    }
    format!("{}, total {:.1}", parts.join(", "), mb(total))
}

/// How many ranges `map` holds and their bytes.
#[cfg(feature = "diagnostics")]
fn sum<V>(map: &BTreeMap<usize, (usize, V)>) -> (usize, u64) {
    (map.len(), map.iter().map(|(start, range)| (range.0 - *start) as u64).sum())
}

/// Logs `taken` over `frames` frames, and what the registry holds.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(taken: &Taken, frames: f64) {
    if !on() {
        return;
    }
    let text = |kind: Kind| kind_text(&taken.counts[kind as usize], frames);
    // The registry's sums, then the lock is let go before anything is said.
    // (The mapped ranges, which may be many, are only counted: summing them
    // would hold off the title's mapping calls.)
    let (ranges, dropped) = {
        let registry = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
        (
            [sum(&registry.reserves), sum(&registry.commits), (registry.mapped.len(), 0)],
            registry.dropped,
        )
    };
    tracing::info!(
        "sync by protection per frame (MB/pieces; mapped by physical pages in brackets): back {}; compared {}; \
         refreshed {}; checked {}; whole {}; title copies (by destination) {}; textures read {}; registry: \
         {} reservations {:.1} MB, {} commits {:.1} MB, {} mapped ranges, {} dropped; gpu-noaccess means as \
         reserved: what pages mapped there later allow is not told",
        text(Kind::Back),
        text(Kind::Compared),
        text(Kind::Refreshed),
        text(Kind::Checked),
        text(Kind::Whole),
        text(Kind::Copied),
        text(Kind::Textures),
        ranges[0].0,
        ranges[0].1 as f64 / 1e6,
        ranges[1].0,
        ranges[1].1 as f64 / 1e6,
        ranges[2].0,
        dropped
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: usize = 1 << 10;

    #[test]
    fn a_protection_makes_its_class() {
        assert_eq!(class_of(0x4, 0x21), Class::CpuOnly);
        assert_eq!(class_of(0x801, 0x3), Class::GpuNoCpu);
        assert_eq!(class_of(0x2001, 0x3), Class::GpuNoCpu);
        assert_eq!(class_of(0x2004, 0x3), Class::Cached);
        assert_eq!(class_of(0x2404, 0x3), Class::WriteCombined);
        assert_eq!(class_of(0x42404, 0x3), Class::WriteCombined);
        assert_eq!(class_of(0x22004, 0x3), Class::Coherent);
        assert_eq!(class_of(0x1, 0x7), Class::Bits32);
        assert_eq!(class_of(0x4, 0x181), Class::CpuOnly);
        // Write-combined and coherent: write-combined.
        assert_eq!(class_of(0x2404 | 0x20000, 0x3), Class::WriteCombined);
    }

    /// Two reservations with a gap between them.
    fn two() -> Registry {
        let mut r = Registry::new();
        r.ask(0x10000, 0x10000, 0x4, 0x21, true);
        r.ask(0x30000, 0x10000, 0x2004, 0x3, true);
        r
    }

    #[test]
    fn an_address_is_found_in_its_reservation() {
        let r = two();
        assert_eq!(r.class_at(0x10000), (Class::CpuOnly, false));
        assert_eq!(r.class_at(0x1ffff), (Class::CpuOnly, false));
        // The end is not in it.
        assert_eq!(r.class_at(0x20000), (Class::Unknown, false));
        assert_eq!(r.class_at(0xffff), (Class::Unknown, false));
        assert_eq!(r.class_at(0x25000), (Class::Unknown, false));
        assert_eq!(r.class_at(0x30000), (Class::Cached, false));
        assert_eq!(r.class_at(0x3ffff), (Class::Cached, false));
        assert_eq!(r.class_at(0x40000), (Class::Unknown, false));
        let mut seen = Vec::new();
        r.segments(0x18000, 0x20000, |class, mapped, from, to| seen.push((class, mapped, from, to)));
        assert_eq!(
            seen,
            vec![
                (Class::CpuOnly, false, 0x18000, 0x20000),
                (Class::Unknown, false, 0x20000, 0x30000),
                (Class::Cached, false, 0x30000, 0x38000),
            ]
        );
        // A range of nothing, and one inside one stretch.
        let mut none = 0;
        r.segments(0x20000, 0, |_, _, _, _| none += 1);
        assert_eq!(none, 0);
        let mut one = Vec::new();
        r.segments(0x11000, 0x1000, |class, _, from, to| one.push((class, from, to)));
        assert_eq!(one, vec![(Class::CpuOnly, 0x11000, 0x12000)]);
    }

    #[test]
    fn pages_mapped_in_a_reservation_are_told() {
        let (base, page) = (0x100_0000, 64 * KIB);
        let mut r = Registry::new();
        r.ask(base, 1 << 20, 0x801, 0x3, true);
        r.map(base + page, page);
        assert_eq!(r.class_at(base + page), (Class::GpuNoCpu, true));
        assert_eq!(r.class_at(base + 2 * page - 1), (Class::GpuNoCpu, true));
        assert_eq!(r.class_at(base), (Class::GpuNoCpu, false));
        assert_eq!(r.class_at(base + 2 * page), (Class::GpuNoCpu, false));
        // A stretch over mapped and not mapped is cut in three.
        let mut seen = Vec::new();
        r.segments(base, 3 * page, |_, mapped, from, to| seen.push((mapped, to - from)));
        assert_eq!(seen, vec![(false, page), (true, page), (false, page)]);
        // Pages that touch are one range.
        r.map(base + 2 * page, page);
        assert_eq!(r.mapped.len(), 1);
        assert_eq!(r.class_at(base + 2 * page + 5), (Class::GpuNoCpu, true));
        r.unmap(base + page, 2 * page);
        assert_eq!(r.class_at(base + page), (Class::GpuNoCpu, false));
        assert_eq!(r.class_at(base + 2 * page), (Class::GpuNoCpu, false));
        assert!(r.mapped.is_empty());
    }

    #[test]
    fn a_commit_rules_over_its_reservation() {
        let mut r = Registry::new();
        r.ask(0x100_0000, 1 << 20, 0x1, 0x7, true);
        assert_eq!(r.class_at(0x100_0000), (Class::Bits32, false));
        // The commit's own flags lack the 32-bit bit; it has its reservation's.
        r.ask(0x100_0000, 64 * KIB, 0x4, 0x3, false);
        assert_eq!(r.class_at(0x100_0000), (Class::Bits32, false));
        r.decommit(0x100_0000, 64 * KIB);
        assert_eq!(r.class_at(0x100_0000), (Class::Bits32, false));
        assert!(r.commits.is_empty());

        // A commit of another kind than its reservation's is told, and the
        // reservation's comes back when it is decommitted.
        let mut r = Registry::new();
        r.ask(0x200_0000, 1 << 20, 0x2004, 0x3, true);
        r.ask(0x200_0000 + 64 * KIB, 64 * KIB, 0x2404, 0x3, false);
        assert_eq!(r.class_at(0x200_0000 + 64 * KIB), (Class::WriteCombined, false));
        assert_eq!(r.class_at(0x200_0000), (Class::Cached, false));
        r.decommit(0x200_0000 + 64 * KIB, 64 * KIB);
        assert_eq!(r.class_at(0x200_0000 + 64 * KIB), (Class::Cached, false));
    }

    #[test]
    fn a_range_asked_again_is_the_latest() {
        let mut r = Registry::new();
        r.ask(0x10000, 0x10000, 0x2004, 0x3, true);
        r.ask(0x10000, 0x10000, 0x22004, 0x3, true);
        assert_eq!(r.class_at(0x18000), (Class::Coherent, false));
        assert_eq!(r.reserves.len(), 1);
        // Overlapping in part: the old one is cut.
        let mut r = Registry::new();
        r.ask(0x10000, 0x20000, 0x2004, 0x3, true);
        r.ask(0x20000, 0x20000, 0x22004, 0x3, true);
        assert_eq!(r.reserves.len(), 2);
        assert_eq!(r.reserves.get(&0x10000).map(|e| e.0), Some(0x20000));
        assert_eq!(r.class_at(0x1ffff), (Class::Cached, false));
        assert_eq!(r.class_at(0x20000), (Class::Coherent, false));
        assert_eq!(r.class_at(0x3ffff), (Class::Coherent, false));
        assert_eq!(r.class_at(0x40000), (Class::Unknown, false));
        // In the middle of one: it is cut in two.
        r.ask(0x14000, 0x4000, 0x4, 0x21, true);
        assert_eq!(r.class_at(0x13fff), (Class::Cached, false));
        assert_eq!(r.class_at(0x14000), (Class::CpuOnly, false));
        assert_eq!(r.class_at(0x18000), (Class::Cached, false));
    }

    #[test]
    fn a_release_takes_what_is_inside() {
        let (base, page) = (0x100_0000, 64 * KIB);
        let mut r = Registry::new();
        r.ask(base, 1 << 20, 0x801, 0x3, true);
        r.ask(base, page, 0x4, 0x3, false);
        r.map(base + 2 * page, page);
        r.release(base, 0);
        assert_eq!(r.class_at(base), (Class::Unknown, false));
        assert_eq!(r.class_at(base + 2 * page), (Class::Unknown, false));
        assert!(r.reserves.is_empty() && r.commits.is_empty() && r.mapped.is_empty());
        // Nothing starts there: nothing is released.
        r.ask(base, 1 << 20, 0x801, 0x3, true);
        r.release(base + page, 0);
        assert_eq!(r.class_at(base + page), (Class::GpuNoCpu, false));
        // A part of it: the reservation is cut.
        r.release(base + page, page);
        assert_eq!(r.class_at(base), (Class::GpuNoCpu, false));
        assert_eq!(r.class_at(base + page), (Class::Unknown, false));
        assert_eq!(r.class_at(base + 2 * page), (Class::GpuNoCpu, false));
        assert_eq!(r.reserves.len(), 2);
    }

    #[test]
    fn what_does_not_fit_is_left_out_and_counted() {
        let mut r = Registry::with_caps(1, 1, 1);
        r.ask(0x10000, 0x10000, 0x2004, 0x3, true);
        // Does not fit.
        r.ask(0x30000, 0x10000, 0x4, 0x21, true);
        assert_eq!(r.dropped, 1);
        assert_eq!(r.class_at(0x30000), (Class::Unknown, false));
        // Over the middle of the one that is kept: of its two pieces and the
        // new range only one fits, and the overlapped range is unknown.
        r.ask(0x14000, 0x4000, 0x4, 0x21, true);
        assert_eq!(r.dropped, 3);
        assert_eq!(r.class_at(0x15000), (Class::Unknown, false));
        assert_eq!(r.class_at(0x11000), (Class::Cached, false));
        assert_eq!(r.class_at(0x19000), (Class::Unknown, false));
        r.map(0x10000, 0x1000);
        r.map(0x30000, 0x1000);
        assert_eq!(r.dropped, 4);
    }

    #[test]
    fn the_generation_goes_up_with_a_change_and_ends_an_old_answer() {
        let mut r = Registry::new();
        r.ask(0x10000, 0x10000, 0x2004, 0x3, true);
        let was = r.generation;
        let span = r.span_at(0x12000);
        assert_eq!((span.class, span.from, span.to), (Class::Cached, 0x12000, 0x20000));
        assert!(span.holds(r.generation, 0x12000));
        assert!(span.holds(r.generation, 0x1ffff));
        assert!(!span.holds(r.generation, 0x20000));
        assert!(!span.holds(r.generation, 0x11fff));
        let changes: [fn(&mut Registry); 4] = [
            |r| r.map(0x10000, 0x1000),
            |r| r.unmap(0x10000, 0x1000),
            |r| r.decommit(0x10000, 0x1000),
            |r| r.ask(0x40000, 0x1000, 0x4, 0x3, false),
        ];
        for change in changes {
            let before = r.generation;
            change(&mut r);
            assert!(r.generation > before);
        }
        assert!(r.generation > was);
        r.release(0x10000, 0);
        assert!(!span.holds(r.generation, 0x12000));
        assert_eq!(r.class_at(0x12000), (Class::Unknown, false));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_kind_is_told_by_class_and_mapping() {
        let mut counts = [[0u64; 2]; SLOTS];
        counts[Class::GpuNoCpu as usize * 2] = [1_000_000, 2];
        counts[Class::GpuNoCpu as usize * 2 + 1] = [3_000_000, 4];
        counts[Class::CpuOnly as usize * 2] = [2_000_000, 6];
        assert_eq!(kind_text(&counts, 2.0), "cpu-only 1.0/3, gpu-noaccess 2.0/3 [1.5], total 3.0");
        assert_eq!(kind_text(&[[0; 2]; SLOTS], 1.0), "none");
    }
}
