//! Textures picked by index that the title writes with the processor after
//! their upload ("live" textures), brought up to date at every submission
//! (`VICTORY_LIVE_TEXTURES=1`; off).
//!
//! The pass over textures picked by index uploads each once, with no write
//! watch and no guard ([`super::once`]), and the slots that show it are
//! checked at frames 4, 12, 40, 120 and 400 only (`fingerprint`). A texture
//! that is zeros when loaded (the occlusion buffers a software rasterizer
//! writes) passes all five and is left alone; the title's stores to it, plain
//! writes with no mapping and no kernel call, are seen by nobody.
//!
//! A live texture is named by the first list of every submission
//! ([`enlist`]) as a texture a draw samples through a table: its staging
//! buffer is watched or guarded again, detiled when the title wrote it, and
//! uploaded by the list's prelude, before the commands of that submission.
//! They come from a scanner on a thread of its own ([`pass`]) that compares
//! what the title memory of the textures seen is now with what they held when
//! uploaded, from [`FORCE`], or from a test switch.
//!
//! The scanner asks the journal of written pages of `watch.rs` (never the
//! kernel directly) which pages of the textures seen were written since it
//! last looked, and compares only those textures. A texture whose memory the
//! journal cannot answer for (view memory, or not write-watched) is left
//! alone until it is seen again.
//!
//! Locks: `LIVE`, `SEEN` and each record are leaves. Nothing is called with
//! them held that takes `textures()`, a host copy's `made` or `STAGING`, or
//! that asks `watch`.
//!
//! shortcut: arrays, 3D textures, levels on demand and what the host wrote
//! are not looked at (except 3D and arrays with `VICTORY_LIVE_TEXTURES_FORCE`).
//! shortcut: a texture in memory the journal cannot answer for is not looked
//! at, counted as unwatched; guard it if a run shows live ones there.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};

use super::{PICKING, Staging};
use crate::object::This;

/// Passes (one every 500 ms) a live texture may go unchanged before it goes
/// back to being an ordinary one: 60 s.
const QUIET_PASSES: u32 = 120;

/// Bytes between two textures that one asking to the journal still covers.
const WATCH_GAP: usize = 1 << 20;

/// Most bytes one asking covers.
const RUN_MOST: usize = 16 << 20;

/// Milliseconds between the scanner's passes.
const PERIOD_MS: u64 = 500;

/// Whether the live textures are on (`VICTORY_LIVE_TEXTURES=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_LIVE_TEXTURES"))
}

/// Most live textures at a time (`VICTORY_LIVE_TEXTURES_MAX`; 64).
fn cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| number("VICTORY_LIVE_TEXTURES_MAX", 64) as usize)
}

/// Megabytes of title memory the scanner reads a pass
/// (`VICTORY_LIVE_SCAN_MB`; 8; 0: no scanner).
fn scan_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| number("VICTORY_LIVE_SCAN_MB", 8))
}

/// Kilobytes of memory the largest texture the scanner looks at has
/// (`VICTORY_LIVE_SCAN_MAX_KB`; 256).
fn scan_max() -> u64 {
    static KB: OnceLock<u64> = OnceLock::new();
    *KB.get_or_init(|| number("VICTORY_LIVE_SCAN_MAX_KB", 256))
}

/// Test only: a live texture's staging buffer is hashed whole at every check
/// (`VICTORY_LIVE_TEXTURES_HASH=1`), as a texture in view memory was before
/// the guard, whatever the write watch and the guard say.
pub(crate) fn hashing() -> bool {
    static HASH: OnceLock<bool> = OnceLock::new();
    *HASH.get_or_init(|| flag("VICTORY_LIVE_TEXTURES_HASH"))
}

/// Test only: which textures are made live at their first upload by index
/// (`VICTORY_LIVE_TEXTURES_FORCE`, see [`parse_force`]).
fn force() -> Option<Force> {
    static FORCE: OnceLock<Option<Force>> = OnceLock::new();
    *FORCE.get_or_init(|| {
        let value = std::env::var("VICTORY_LIVE_TEXTURES_FORCE").ok()?;
        let force = parse_force(&value);
        if force.is_none() {
            tracing::warn!(%value, "VICTORY_LIVE_TEXTURES_FORCE not understood: r32f-128x72, a number of KiB, or zeros");
        }
        force
    })
}

fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Which textures `VICTORY_LIVE_TEXTURES_FORCE` makes live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Force {
    /// 128x72 R32_FLOAT (DXGI format 41).
    R32f128x72,
    /// The ones that read that many KiB of title memory.
    Kib(u64),
    /// The ones that were all zeros when last detiled.
    Zeros,
}

/// `r32f-128x72`, `<KiB>` or `zeros`.
fn parse_force(value: &str) -> Option<Force> {
    let value = value.trim().to_ascii_lowercase();
    match value.as_str() {
        "r32f-128x72" => Some(Force::R32f128x72),
        "zeros" => Some(Force::Zeros),
        _ => value.parse::<u64>().ok().filter(|&kib| kib > 0).map(Force::Kib),
    }
}

/// A texture that stays live while the title writes it.
#[derive(Clone, Copy, Debug)]
struct Live {
    /// Which host copy it was made live for.
    serial: u64,
    /// The first level it reads and uploads.
    first: u32,
    /// Its title memory: address and bytes.
    memory: usize,
    len: usize,
    /// Passes the memory has held the same bytes.
    quiet: u32,
    /// The digest of the memory at the last pass.
    last: u128,
}

/// A texture picked by index that was uploaded once, and what it held then.
#[derive(Clone)]
struct Seen {
    serial: u64,
    memory: usize,
    first: u32,
    read: usize,
    /// The host copy's record of what each detiling read (`crate::texaudit`).
    record: Arc<Mutex<Option<crate::texaudit::Record>>>,
    /// Whether all its levels were zeros.
    zero: bool,
    /// The number of the journal's asking at the last look (0: never).
    since: u64,
    /// Whether the journal could not answer for its memory (view memory, or
    /// not write-watched): not asked again while the host copy stays the
    /// same (a new serial or memory asks again).
    unwatched: bool,
}

/// By the address of the title texture.
static LIVE: LazyLock<Mutex<HashMap<usize, Live>>> = LazyLock::new(Mutex::default);
static SEEN: LazyLock<Mutex<HashMap<usize, Seen>>> = LazyLock::new(Mutex::default);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Counters, since the start.
static STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
const SCANNED: usize = 0;
const FORCED: usize = 1;
const REFUSED: usize = 2;
const DEMOTED: usize = 3;
const ENLISTED: usize = 4;
const ENLISTED_KB: usize = 5;
const SUBMISSIONS: usize = 6;
const SCAN_BYTES: usize = 7;
const SCAN_CHANGES: usize = 8;
const SCAN_US: usize = 9;
const ASKS: usize = 10;
const SCAN_PASSES: usize = 11;
const ASK_US: usize = 12;
/// Textures with a page written since their last look.
const TRIGGERED: usize = 13;

/// Why a texture was made live.
#[derive(Clone, Copy)]
enum Why {
    Scan,
    Forced,
}

/// Called when a texture picked by index is uploaded: with
/// `VICTORY_LIVE_TEXTURES_FORCE`, one that matches is made live.
pub(super) fn offer(resource: usize, first: u32, copy: &crate::resource::HostTexture, staging: &Staging) {
    let Some(force) = force() else {
        return;
    };
    if staging.on_demand {
        return;
    }
    // The title's texture (its format, not the host copy's): width, height,
    // DXGI format and levels.
    let [width, height, format, _] = staging.shape;
    let hit = match force {
        // R32_FLOAT, or R32_TYPELESS (39).
        Force::R32f128x72 => width == 128 && height == 72 && (format == 41 || format == 39),
        Force::Kib(kib) => staging.read as u64 == kib << 10,
        Force::Zeros => lock(&SEEN).get(&resource).is_some_and(|s| s.zero && s.serial == copy.serial),
    };
    if hit {
        promote(
            resource,
            first,
            copy.serial,
            staging.memory as usize,
            staging.read,
            Why::Forced,
            Some((u64::from(width), height, format)),
        );
    }
}

/// As [`offer`], at the detiling of a staging buffer made for one upload (its
/// `once`): every way a texture picked by index is uploaded passes there,
/// the uploads ahead (`crate::texture::ahead`) too, which never go through
/// `upload_from`. `tiled` is the title memory detiled.
pub(super) fn offer_detiled(staging: &Staging, tiled: &[u8]) {
    let Some(force) = force() else {
        return;
    };
    if staging.on_demand {
        return;
    }
    let [width, height, format, _] = staging.shape;
    let hit = match force {
        Force::R32f128x72 => width == 128 && height == 72 && (format == 41 || format == 39),
        Force::Kib(kib) => staging.read as u64 == kib << 10,
        Force::Zeros => tiled.iter().all(|&b| b == 0),
    };
    if hit {
        promote(
            staging.resource,
            staging.first,
            staging.serial,
            staging.memory as usize,
            staging.read,
            Why::Forced,
            Some((u64::from(width), height, format)),
        );
    }
}

/// A texture picked by index was detiled for its one upload: the scanner
/// looks at its memory from now on.
pub(super) fn note(
    resource: usize,
    serial: u64,
    memory: usize,
    first: u32,
    read: usize,
    audit: &Arc<Mutex<Option<crate::texaudit::Record>>>,
    zero: bool,
) {
    let mut seen = lock(&SEEN);
    // The same host copy over the same memory keeps what was learned of it.
    let (since, unwatched) = seen
        .get(&resource)
        .filter(|old| old.serial == serial && old.memory == memory)
        .map_or((0, false), |old| (old.since, old.unwatched));
    seen.insert(
        resource,
        Seen {
            serial,
            memory,
            first,
            read,
            record: audit.clone(),
            zero,
            since,
            unwatched,
        },
    );
}

/// Whether a texture with `read` bytes of title memory is looked at by the
/// scanner: its detiling keeps a record of what it read.
pub(super) fn recording(read: usize) -> bool {
    on() && scan_mb() > 0 && (read as u64) <= scan_max() << 10
}

/// Whether the texture is live.
pub(super) fn contains(resource: usize) -> bool {
    lock(&LIVE).contains_key(&resource)
}

/// The title released a resource.
pub(super) fn forget(resource: usize) {
    if !on() {
        return;
    }
    lock(&LIVE).remove(&resource);
    lock(&SEEN).remove(&resource);
}

/// Makes `entry` live unless `cap` textures already are. Idempotent: a texture
/// that is live for the same host copy stays as it is (and counts as
/// admitted); one made for another host copy is replaced.
fn admit(map: &mut HashMap<usize, Live>, key: usize, entry: Live, cap: usize) -> bool {
    match map.get(&key) {
        Some(old) if old.serial == entry.serial => true,
        Some(_) => {
            map.insert(key, entry);
            true
        }
        None if map.len() >= cap => false,
        None => {
            map.insert(key, entry);
            true
        }
    }
}

/// Makes a texture live. Whether it is.
fn promote(resource: usize, first: u32, serial: u64, memory: usize, len: usize, why: Why, shape: Option<(u64, u32, u32)>) -> bool {
    let entry = Live {
        serial,
        first,
        memory,
        len,
        quiet: 0,
        last: 0,
    };
    let (admitted, new, live) = {
        let mut map = lock(&LIVE);
        let new = map.get(&resource).is_none_or(|old| old.serial != serial);
        let admitted = admit(&mut map, resource, entry, cap());
        (admitted, new, map.len())
    };
    if !admitted {
        STATS[REFUSED].fetch_add(1, Relaxed);
        return false;
    }
    if !new {
        return true;
    }
    STATS[match why {
        Why::Scan => SCANNED,
        Why::Forced => FORCED,
    }]
    .fetch_add(1, Relaxed);
    static WARNED: AtomicU32 = AtomicU32::new(0);
    if WARNED.fetch_add(1, Relaxed) < 20 {
        let (width, height, format) = shape.map_or(("?".to_string(), "?".to_string(), "?".to_string()), |(w, h, f)| {
            (w.to_string(), h.to_string(), f.to_string())
        });
        tracing::warn!(
            "live textures: texture {resource:#x} {width}x{height} format {format} made live ({}): {len} bytes of memory at {memory:#x}, {}; {live} live",
            match why {
                Why::Scan => "its memory changed after its upload",
                Why::Forced => "forced",
            },
            if crate::watch::view_memory(memory, memory + len) { "view memory" } else { "write-watched memory" }
        );
    }
    true
}

/// Names every live texture in `list` (the first list of a submission, with
/// the submission lock held) as one a draw samples through a table: at the
/// submission its staging buffer is asked of the write watch or the guard,
/// detiled if the title wrote it, and uploaded by the list's prelude, before
/// the commands of that submission.
pub(crate) fn enlist(list: &crate::host::HostList) {
    let entries: Vec<(usize, u32, u64, usize)> = {
        let live = lock(&LIVE);
        if live.is_empty() {
            return;
        }
        live.iter().map(|(&this, l)| (this, l.first, l.serial, l.len)).collect()
    };
    STATS[SUBMISSIONS].fetch_add(1, Relaxed);
    // (Recorded as a texture read through a table, not one picked by index:
    // kept and checked from here on.)
    let picking = PICKING.replace(None);
    let mut gone = Vec::new();
    let mut bytes = 0u64;
    for &(this, first, serial, len) in &entries {
        // The title may release the texture on another thread: a reference
        // keeps it (taken under the table of textures, which is let go
        // before the upload: that may wait) until its upload is recorded.
        let held = crate::resource::hold(this);
        if held.is_some() && crate::resource::made_copy(this as This).is_some_and(|copy| copy.serial == serial) {
            super::upload_from(list, this as This, first);
            bytes += len as u64;
        } else {
            gone.push((this, serial));
        }
        drop(held);
    }
    PICKING.set(picking);
    STATS[ENLISTED].fetch_add((entries.len() - gone.len()) as u64, Relaxed);
    STATS[ENLISTED_KB].fetch_add(bytes >> 10, Relaxed);
    if !gone.is_empty() {
        let mut live = lock(&LIVE);
        for (this, serial) in gone {
            if live.get(&this).is_some_and(|l| l.serial == serial) {
                live.remove(&this);
            }
        }
    }
}

/// The title memory of a texture seen, and the journal's asking at its last
/// look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    start: usize,
    end: usize,
    since: u64,
}

/// What the journal answers: this asking's number, and the pages written (page
/// number, asking that found it written) in page order. `None`: it cannot.
type Answer = Option<(u64, Vec<(usize, u64)>)>;

/// An answer for the spans `from..to`.
struct Asked {
    from: usize,
    to: usize,
    answer: Answer,
}

/// Groups `spans` (by start) into runs of consecutive ones, each as `from..to`
/// indices: a span joins the run when it begins within `gap` bytes of the
/// run's end and the run stays within `most` bytes. A span larger than `most`
/// is a run of its own.
fn runs(spans: &[Span], gap: usize, most: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut end = 0usize;
    for (i, s) in spans.iter().enumerate() {
        let joins = out
            .last()
            .is_some_and(|&(from, _)| s.start <= end.saturating_add(gap) && s.end.max(end) - spans[from].start <= most);
        if let (true, Some(run)) = (joins, out.last_mut()) {
            run.1 = i + 1;
            end = end.max(s.end);
        } else {
            out.push((i, i + 1));
            end = s.end;
        }
    }
    out
}

/// Whether a page of `span` was written after its last look: `pages` as
/// [`Answer`] gives them, in page order.
fn touched(span: &Span, pages: &[(usize, u64)]) -> bool {
    let (first, last) = (span.start / crate::watch::PAGE, span.end.div_ceil(crate::watch::PAGE));
    let lo = pages.partition_point(|p| p.0 < first);
    pages[lo..].iter().take_while(|p| p.0 < last).any(|p| p.1 > span.since)
}

/// Asks `ask(start, end)` for each run of `spans`. A run it cannot answer for
/// is asked again in halves, down to one span, which then stays `None`: one
/// span out of the journal's reach does not hide the others.
fn ask_spans(spans: &[Span], gap: usize, most: usize, mut ask: impl FnMut(usize, usize) -> Answer) -> Vec<Asked> {
    fn halves(spans: &[Span], from: usize, to: usize, ask: &mut impl FnMut(usize, usize) -> Answer, out: &mut Vec<Asked>) {
        let start = spans[from].start;
        let end = spans[from..to].iter().map(|s| s.end).max().unwrap_or(start);
        let answer = ask(start, end);
        if answer.is_none() && to - from > 1 {
            let mid = from + (to - from) / 2;
            halves(spans, from, mid, ask, out);
            halves(spans, mid, to, ask, out);
        } else {
            out.push(Asked { from, to, answer });
        }
    }
    let mut out = Vec::new();
    for (from, to) in runs(spans, gap, most) {
        halves(spans, from, to, &mut ask, &mut out);
    }
    out
}

/// What the scanner may compare: a texture's address, the bytes of its memory
/// and whether it was zeros.
struct Candidate {
    this: usize,
    bytes: u64,
    zero: bool,
    /// Its `Seen::since`: the longest unlooked at go first, so that ones
    /// touched every pass cannot keep the others waiting.
    since: u64,
}

/// The candidates the scanner reads this pass, as indices into `cands`: the
/// ones that were zeros first, each group the longest unlooked at first (then
/// by address), until `budget` bytes are spent (the one that crosses it is
/// read). What is left waits for the next pass.
fn order(cands: &[Candidate], budget: u64) -> Vec<usize> {
    let mut all: Vec<usize> = (0..cands.len()).collect();
    all.sort_by_key(|&i| (!cands[i].zero, cands[i].since, cands[i].this));
    let mut spent = 0u64;
    all.into_iter()
        .take_while(|&i| {
            let more = spent < budget;
            spent += cands[i].bytes;
            more
        })
        .collect()
}

/// Counts a pass in which `live`'s memory had the digest `digest` (`None`:
/// it could not be read, which counts as quiet). Whether it has held the
/// same bytes for [`QUIET_PASSES`] passes.
fn quiet_step(live: &mut Live, digest: Option<u128>) -> bool {
    match digest {
        Some(digest) if live.last != digest => {
            live.quiet = 0;
            live.last = digest;
        }
        _ => live.quiet = live.quiet.saturating_add(1),
    }
    live.quiet >= QUIET_PASSES
}

/// Called with the periodic report: starts the scanner's thread the first
/// time, and says what live textures did.
pub(crate) fn tick() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("live textures".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(PERIOD_MS));
                pass();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(?e, "live textures thread not started");
        }
    });
    let live = lock(&LIVE).len();
    let (seen, unwatched) = {
        let map = lock(&SEEN);
        (map.len(), map.values().filter(|s| s.unwatched).count())
    };
    let stat = |i: usize| STATS[i].load(Relaxed);
    tracing::info!(
        "live textures: {live} live ({} at most), promoted {} by the scanner / {} forced, {} refused, {} demoted, {:.1} enlisted per \
         submission ({} KB refreshed), scanner {} MB in {} passes, {} changes, {:.0} ms; {seen} seen, {unwatched} unwatched, {} askings {:.0} ms, {} with pages written",
        cap(),
        stat(SCANNED),
        stat(FORCED),
        stat(REFUSED),
        stat(DEMOTED),
        stat(ENLISTED) as f64 / stat(SUBMISSIONS).max(1) as f64,
        stat(ENLISTED_KB),
        stat(SCAN_BYTES) >> 20,
        stat(SCAN_PASSES),
        stat(SCAN_CHANGES),
        stat(SCAN_US) as f64 / 1e3,
        stat(ASKS),
        stat(ASK_US) as f64 / 1e3,
        stat(TRIGGERED)
    );
}

/// One pass of the scanner's thread: live textures that were quiet for long,
/// or that the host lost, go back to being ordinary ones, and the textures
/// seen whose pages the journal says were written are compared, for ones the
/// title wrote after their upload.
fn pass() {
    let began = std::time::Instant::now();
    STATS[SCAN_PASSES].fetch_add(1, Relaxed);
    let mut buffer: Vec<u8> = Vec::new();
    // What the live textures hold now. (No lock held while memory is read or
    // the host side is asked.)
    let snapshot: Vec<(usize, Live)> = lock(&LIVE).iter().map(|(&this, l)| (this, *l)).collect();
    let mut looked: Vec<(usize, u64, Option<u128>, Option<bool>)> = Vec::with_capacity(snapshot.len());
    for (this, l) in &snapshot {
        let placed = crate::resource::live_check(*this, l.serial);
        buffer.clear();
        buffer.resize(l.len, 0);
        let digest = (placed.is_some() && crate::host::read(l.memory as *const u8, buffer.as_mut_ptr(), buffer.len()))
            .then(|| super::digest(&buffer).0);
        looked.push((*this, l.serial, digest, placed));
    }
    let mut degrade: Vec<(usize, u64, usize, usize, Option<bool>)> = Vec::new();
    {
        let mut live = lock(&LIVE);
        for &(this, serial, digest, placed) in &looked {
            let Some(l) = live.get_mut(&this).filter(|l| l.serial == serial) else {
                continue;
            };
            let quiet = quiet_step(l, digest);
            if quiet || placed.is_none() {
                degrade.push((this, serial, l.memory, l.len, placed));
            }
        }
        for &(this, ..) in &degrade {
            live.remove(&this);
        }
    }
    for (this, serial, memory, len, placed) in degrade {
        STATS[DEMOTED].fetch_add(1, Relaxed);
        // The staging buffer goes with it: left behind it would be tabled
        // with nobody to look at it.
        crate::resource::audit_refill(this, serial);
        if placed == Some(true) {
            crate::descriptor::host::remapped(memory, len);
        }
    }
    // The textures seen, that are not live and that the journal can answer
    // for: it is asked which pages were written since each was looked at, and
    // only those are compared. (No lock held while it is asked.)
    let budget = scan_mb() << 20;
    if budget > 0 {
        let live: HashSet<usize> = lock(&LIVE).keys().copied().collect();
        let mut seen: Vec<(usize, Seen)> = lock(&SEEN)
            .iter()
            .filter(|(this, s)| !live.contains(this) && !s.unwatched && s.read > 0)
            .map(|(&this, s)| (this, s.clone()))
            .collect();
        seen.sort_by_key(|(_, s)| s.memory);
        let spans: Vec<Span> = seen
            .iter()
            .map(|(_, s)| Span {
                start: s.memory,
                end: s.memory + s.read,
                since: s.since,
            })
            .collect();
        let asked = ask_spans(&spans, WATCH_GAP, RUN_MOST, |start, end| {
            let asking = std::time::Instant::now();
            let answer = crate::watch::writes(start, end, false);
            STATS[ASKS].fetch_add(1, Relaxed);
            STATS[ASK_US].fetch_add(asking.elapsed().as_micros() as u64, Relaxed);
            answer
        });
        // Indices into `seen`: the ones out of the journal's reach, the ones
        // with a page written (and the asking), and the ones whose record is
        // old enough to compare.
        let mut unwatched: Vec<usize> = Vec::new();
        let mut touched_now: Vec<(usize, u64)> = Vec::new();
        for Asked { from, to, answer } in asked {
            let Some((now, pages)) = answer else {
                unwatched.extend(from..to);
                continue;
            };
            for i in from..to {
                if !touched(&spans[i], &pages) {
                    continue;
                }
                STATS[TRIGGERED].fetch_add(1, Relaxed);
                // A record the checks of the texture's slots (frames 4 to
                // 400) may not have looked at yet: it waits, `since` as it was.
                let old = lock(&seen[i].1.record)
                    .as_ref()
                    .and_then(|r| r.first().map(|l| l.moment))
                    .is_some_and(|moment| crate::host::long_ago(moment, 1000, 0));
                if old {
                    touched_now.push((i, now));
                }
            }
        }
        let cands: Vec<Candidate> = touched_now
            .iter()
            .map(|&(i, _)| Candidate {
                this: seen[i].0,
                bytes: seen[i].1.read as u64,
                zero: seen[i].1.zero,
                since: seen[i].1.since,
            })
            .collect();
        // What is touched and not compared now is next pass, `since` as it was.
        let picked: Vec<(usize, u64)> = order(&cands, budget).into_iter().map(|c| touched_now[c]).collect();
        for &(i, _) in &picked {
            let (this, s) = &seen[i];
            scan(*this, s, &mut buffer);
        }
        if !unwatched.is_empty() || !picked.is_empty() {
            // Only if it is still the same host copy over the same memory.
            fn same<'a>(map: &'a mut HashMap<usize, Seen>, (this, s): &(usize, Seen)) -> Option<&'a mut Seen> {
                map.get_mut(this).filter(|now| now.serial == s.serial && now.memory == s.memory)
            }
            let mut map = lock(&SEEN);
            for i in unwatched {
                if let Some(now) = same(&mut map, &seen[i]) {
                    now.unwatched = true;
                }
            }
            // Looked at even if the read failed: it would fail again.
            for (i, asking) in picked {
                if let Some(now) = same(&mut map, &seen[i]) {
                    now.since = now.since.max(asking);
                }
            }
        }
    }
    STATS[SCAN_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// Reads the levels of seen texture `this` and makes it live if one changed
/// since it was detiled and is not zeros now.
fn scan(this: usize, s: &Seen, buffer: &mut Vec<u8>) {
    // A texture that was released, or has another host copy now, is not
    // looked at again: its entry goes (it would take budget and a place).
    let Some(placed) = crate::resource::live_check(this, s.serial) else {
        let mut seen = lock(&SEEN);
        if seen.get(&this).is_some_and(|now| now.serial == s.serial) {
            seen.remove(&this);
        }
        return;
    };
    let record = lock(&s.record).clone();
    let Some(record) = record else {
        return;
    };
    let (mut differ, mut zeros_only) = (false, true);
    for level in record.iter() {
        buffer.clear();
        buffer.resize(level.len as usize, 0);
        // Through the kernel: a page that is not there fails the read.
        if !crate::host::read((s.memory + level.start as usize) as *const u8, buffer.as_mut_ptr(), buffer.len()) {
            return;
        }
        STATS[SCAN_BYTES].fetch_add(level.len, Relaxed);
        if super::digest(buffer).0 != level.digest {
            differ = true;
            zeros_only &= buffer.iter().all(|&b| b == 0);
        }
    }
    if !differ || zeros_only {
        return;
    }
    STATS[SCAN_CHANGES].fetch_add(1, Relaxed);
    if super::host_wrote(this) {
        return;
    }
    if promote(this, s.first, s.serial, s.memory, s.read, Why::Scan, None) && placed {
        // A slot that shows it was marked done: looked at again.
        crate::descriptor::host::remapped(s.memory, s.read);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live(serial: u64) -> Live {
        Live {
            serial,
            first: 0,
            memory: 0x1000,
            len: 64,
            quiet: 0,
            last: 0,
        }
    }

    #[test]
    fn force_is_read_from_its_three_forms() {
        assert_eq!(parse_force("r32f-128x72"), Some(Force::R32f128x72));
        assert_eq!(parse_force(" R32F-128x72 "), Some(Force::R32f128x72));
        assert_eq!(parse_force("zeros"), Some(Force::Zeros));
        assert_eq!(parse_force("54"), Some(Force::Kib(54)));
        assert_eq!(parse_force("0"), None);
        assert_eq!(parse_force("-3"), None);
        assert_eq!(parse_force("r32f"), None);
        assert_eq!(parse_force(""), None);
    }

    #[test]
    fn admitting_stops_at_the_cap_and_repeats_harmlessly() {
        let mut map = HashMap::new();
        assert!(admit(&mut map, 1, live(1), 2));
        assert!(admit(&mut map, 2, live(1), 2));
        // Full: another is refused, the ones in are not.
        assert!(!admit(&mut map, 3, live(1), 2));
        assert!(admit(&mut map, 1, live(1), 2));
        assert_eq!(map.len(), 2);
        // The same host copy again keeps what was counted.
        map.get_mut(&1).unwrap().quiet = 7;
        assert!(admit(&mut map, 1, live(1), 2));
        assert_eq!(map[&1].quiet, 7);
        // Another host copy of the same texture replaces it, even when full.
        assert!(admit(&mut map, 1, live(2), 2));
        assert_eq!((map[&1].serial, map[&1].quiet), (2, 0));
        assert_eq!(map.len(), 2);
    }

    fn span(start: usize, end: usize, since: u64) -> Span {
        Span { start, end, since }
    }

    #[test]
    fn runs_join_close_spans_and_stop_at_most() {
        let s = [span(0, 10, 0), span(15, 20, 0), span(100, 110, 0), span(112, 120, 0), span(125, 140, 0)];
        // Within the gap they join; beyond it they do not.
        assert_eq!(runs(&s, 5, 1000), [(0, 2), (2, 5)]);
        assert_eq!(runs(&s, 0, 1000), [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
        // A run stops at `most` bytes.
        assert_eq!(runs(&s, 5, 20), [(0, 2), (2, 4), (4, 5)]);
        // A span over `most` is a run of its own.
        assert_eq!(runs(&[span(0, 50, 0), span(51, 55, 0)], 5, 10), [(0, 1), (1, 2)]);
        assert!(runs(&[], 5, 10).is_empty());
    }

    #[test]
    fn touched_wants_a_page_written_after_since() {
        let page = crate::watch::PAGE;
        // Pages 2 and 3.
        let s = span(2 * page + 100, 3 * page + 100, 5);
        // Asking 5 is not after 5; 6 is; other pages do not count.
        assert!(!touched(&s, &[(2, 5), (3, 4)]));
        assert!(touched(&s, &[(1, 9), (3, 6)]));
        assert!(!touched(&s, &[(1, 9), (4, 9)]));
        assert!(!touched(&s, &[]));
        // Never looked at: any page written counts.
        assert!(touched(&span(2 * page, 3 * page, 0), &[(2, 1)]));
    }

    #[test]
    fn ask_spans_halves_a_refused_run() {
        // Four spans, one run; the one at 30 is out of the journal's reach.
        let s = [span(0, 10, 0), span(10, 20, 0), span(30, 40, 0), span(40, 50, 0)];
        let mut asked = Vec::new();
        let out = ask_spans(&s, 10, 1000, |start, end| {
            asked.push((start, end));
            (!(start <= 30 && 40 <= end)).then(|| (7, vec![(0, 7)]))
        });
        // The whole run is refused, then the halves: the first answers, the
        // second is refused and halved, and only the span at 30 stays refused.
        assert_eq!(asked, [(0, 50), (0, 20), (30, 50), (30, 40), (40, 50)]);
        let shape: Vec<(usize, usize, bool)> = out.iter().map(|a| (a.from, a.to, a.answer.is_some())).collect();
        assert_eq!(shape, [(0, 2, true), (2, 3, false), (3, 4, true)]);
    }

    #[test]
    fn order_reads_zeros_first_and_stops_at_its_budget() {
        let c = |list: &[(usize, u64, bool)]| -> Vec<Candidate> {
            list.iter().map(|&(this, bytes, zero)| Candidate { this, bytes, zero, since: 0 }).collect()
        };
        let addresses = |c: &[Candidate], picked: &[usize]| -> Vec<usize> { picked.iter().map(|&i| c[i].this).collect() };
        let list = c(&[(40, 100, false), (10, 100, false), (30, 100, true), (20, 100, false), (50, 100, true)]);
        // Zeros by address, then the others by address.
        assert_eq!(addresses(&list, &order(&list, 1000)), [30, 50, 10, 20, 40]);
        // The one that crosses the budget is read.
        assert_eq!(addresses(&list, &order(&list, 250)), [30, 50, 10]);
        assert_eq!(addresses(&list, &order(&list, 200)), [30, 50]);
        assert!(order(&list, 0).is_empty());
        assert!(order(&[], 250).is_empty());
        // Within a group, the longest unlooked at first.
        let mut list = c(&[(10, 100, false), (20, 100, false)]);
        list[0].since = 7;
        assert_eq!(addresses(&list, &order(&list, 100)), [20]);
    }

    #[test]
    fn a_live_texture_that_stays_quiet_is_demoted_after_its_passes() {
        let mut l = live(1);
        // The first look takes its digest; a change starts the count again.
        assert!(!quiet_step(&mut l, Some(9)));
        for _ in 1..QUIET_PASSES {
            assert!(!quiet_step(&mut l, Some(9)));
        }
        assert_eq!(l.quiet, QUIET_PASSES - 1);
        assert!(!quiet_step(&mut l, Some(10)));
        assert_eq!(l.quiet, 0);
        for _ in 0..QUIET_PASSES - 1 {
            assert!(!quiet_step(&mut l, Some(10)));
        }
        assert!(quiet_step(&mut l, Some(10)));
    }

    #[test]
    fn a_live_texture_that_cannot_be_read_counts_as_quiet() {
        let mut l = live(1);
        assert!(!quiet_step(&mut l, Some(9)));
        for _ in 1..QUIET_PASSES {
            assert!(!quiet_step(&mut l, None));
        }
        assert!(quiet_step(&mut l, None));
    }
}
