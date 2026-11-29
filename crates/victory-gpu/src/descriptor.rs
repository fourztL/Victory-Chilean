//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    // Renderer port #2: its record is looked at again with the title's own.
    crate::port_descriptors::mark(handle);
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                drop(r);
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                let _ = std::panic::catch_unwind(sync_heaps);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut job_ns = [0u64; 3];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        let (pages_a_job, records_a_job) = sync_jobs();
        let phase = crate::timeline::span("the heaps' records: those that waited");
        crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
            for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
        });
        phase.end();
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let mut taken_in_check: Vec<(u32, u32)> = Vec::new();
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written, looked at whole.
            let phase = crate::timeline::span("the heaps' records: the marks taken (renderer port 2)");
            let runs = crate::port_descriptors::take(start).unwrap_or_default();
            phase.end();
            if crate::port_descriptors::ask_due(frame) {
                let began = std::time::Instant::now();
                let phase = crate::timeline::span("the heaps' records: asking (renderer port 2's fallback)");
                let taken = written.take(start as usize, end as usize);
                phase.end();
                spent[0] += since(began);
                crate::port_descriptors::asked(&taken);
            }
            let pages = crate::port_descriptors::to_check(frame);
            (parts, taken_in_check) = crate::port_descriptors::plan_parts(start, end, step, mirrored_count, &runs, &pages, crate::watch::PAGE);
        } else {
            let began = std::time::Instant::now();
            let phase = crate::timeline::span("the heaps' records: asking");
            let taken = written.take(start as usize, end as usize);
            phase.end();
            spent[0] += since(began);
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        // The marks' runs are short: more of them a job.
        let pages_a_job = if port { pages_a_job.max(parts.len() / 48) } else { pages_a_job };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        let phase = crate::timeline::span("the heaps' records: pages read and compared");
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            let mut bits: Vec<u64> = Vec::new();
            for &(from, to, check) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let checking = check.then(std::time::Instant::now);
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let records: &[u8] = if in_place {
                    // Read where they are, each record once, and compared
                    // as it is read (`host::Copied::changes_in_place`).
                    let at = std::time::Instant::now();
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    // SAFETY: as below; title memory is read by a copy that
                    // fails where a page is not there.
                    let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                    out.ns[1] += since(at);
                    // (A run of marked slots is no page; nor does it ask the guards.)
                    if !port || check {
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                    }
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // What was read of the changed records is in the records
                    // last seen now.
                    // SAFETY: this part's records alone, which nothing else
                    // writes meanwhile.
                    unsafe { copied.seen(first as u32, count as usize) }
                } else {
                    // The page's records are read through the kernel, into a
                    // copy: a page the title unmaps meanwhile fails the read
                    // where 2,048 reads in place would fault.
                    let at = std::time::Instant::now();
                    page_bytes.resize(to - from, 0);
                    if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                        continue;
                    }
                    out.ns[0] += since(at);
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    // Only the records that are not the ones last seen
                    // there (`host::Copied::changes`).
                    changed.clear();
                    let at = std::time::Instant::now();
                    // SAFETY: the parts are ranges of the heap apart from one
                    // another, and only records that lie whole in one are its.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                    out.ns[1] += since(at);
                    records
                };
                let at = std::time::Instant::now();
                for &index in &changed {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if check && !crate::port_descriptors::was_taken_in_check(&taken_in_check, index) {
                        // Renderer port #2's fallback: what no mark told of.
                        crate::port_descriptors::missed(index, start + u64::from(index) * step, !samplers && word(0) == VIEW_TAG, host.copied_tabled(index, frame));
                    }
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
                out.ns[2] += since(at);
                if let Some(began) = checking {
                    crate::port_descriptors::CHECKED[4].fetch_add(since(began), Relaxed);
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        phase.end();
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            for (ns, n) in job_ns.iter_mut().zip(part.ns) {
                *ns += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        let phase = crate::timeline::span("the heaps' records: made");
        crate::land::each_view(true, make.len().div_ceil(records_a_job), &|n| {
            for &index in make.chunks(records_a_job).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
        phase.end();
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNC_JOBS_NS.iter().zip(job_ns) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=0`: into a copy of the page first, then
/// compared, as before).
///
/// The copy and the compare were each a pass over all of the page: 7.4 and
/// 5.3 ms a frame of the six threads for 35 MB (run heapsync-ab1, in the
/// street). A page the title unmaps meanwhile fails where the copy failed;
/// the records before the place are taken as they were read.
///
/// On by default since run heapsync-ab2 (A/B in the street: the pass 12.7 ms
/// a frame against 15.7-16.2, the copy and compare 7.4 ms of its threads
/// against 13.3, the submitting thread's wait for it 2.0 ms against 2.2-2.6;
/// the picture the same).
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Of [`sync_heaps`]'s page jobs since the last frame line, on all threads:
/// nanoseconds reading pages, comparing them with what was last seen, and
/// sorting out the records that changed.
#[cfg(windows)]
static SYNC_JOBS_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// otherwise [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// A round for a submission finds a dozen pages or so: by eight a job that
/// was two jobs, on two of the six threads, while the submission waited
/// for the round (2 to 3.4 ms at a time, run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let default_fine = || *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    let fine = crate::ab::pick("VICTORY_SYNC_FINE").unwrap_or_else(default_fine);
    #[cfg(not(feature = "diagnostics"))]
    let fine = default_fine();
    if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) }
}

#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;

#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Nanoseconds reading, comparing, sorting out ([`SYNC_JOBS_NS`]).
    ns: [u64; 3],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::port_descriptors::line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let jobs = [0, 1, 2].map(|i| SYNC_JOBS_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / frames);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "the heaps' records' jobs per frame (VICTORY_SYNC_FINE={}, VICTORY_SYNC_IN_PLACE={}): on all threads {:.2} ms reading pages, \
         {:.2} comparing (in place: reading too), {:.2} sorting out; writes of slots {:.0} leaving the spans alone (VICTORY_SPANS_QUICK), \
         {:.0} under their lock; {} pages read in place not all there",
        u8::from(sync_jobs().0 == SYNC_PAGES_FINE),
        u8::from(sync_in_place()),
        jobs[0],
        jobs[1],
        jobs[2],
        quick[0],
        quick[1],
        short
    );
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures, however
/// often it moves them). A buffer's shape also carries its width,
/// FirstElement and NumElements, which change with every temporary
/// sub-allocation, so buffer shapes have a cap of their own
/// (`VICTORY_VIEW_BUFFER_SHAPES`, 65,536): past it a buffer's view is a table
/// entry, which [`sweep_views`] frees.
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
///
/// The entries that carry no resource (constant buffer views and views of
/// placed memory that did not fit a record: shapes full, an address past
/// 1 TiB, or `VICTORY_VIEW_INLINE=0`) are freed by [`sweep_views`] when no
/// descriptor slot holds them any more and nobody looked them up for a
/// while (`VICTORY_VIEW_IDLE_FRAMES`, 120; 0: never, as before).
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    /// In step with `list`: who holds each entry, and when it was last used.
    meta: Vec<Meta>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    /// Freed entries, oldest first: the one freed longest ago is reused
    /// first, which leaves a freed entry's view intact (and its descriptors
    /// resurrectable) as long as possible.
    free: std::collections::VecDeque<u32>,
    /// How many entries are freed and not reused or resurrected yet (`free`
    /// may hold more: the ones resurrected, which `entry` passes over).
    freed_count: usize,
    /// Where the next sweep starts in `list`.
    sweep_at: usize,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
    /// Of the shapes, those of buffers (resource dimension 1).
    buffer_shapes: u32,
}

/// What the sweep needs to know of an entry.
#[derive(Default)]
struct Meta {
    /// Descriptor slots that hold the entry (written by `record` or copied
    /// by `copy_simple`; a title copying descriptor bytes itself is not
    /// seen).
    holders: AtomicU32,
    /// The frame the entry was last made, looked up or checked.
    last_used: AtomicU32,
    /// The generation the entry had when the sweep freed it (0: never, or
    /// freed by `forget` since).
    swept_gen: AtomicU32,
    /// The frame the sweep freed it: the entry is not reused for `idle`
    /// frames after (its quarantine), so that a descriptor the title copied
    /// as bytes can still bring it back.
    swept_at: AtomicU32,
    /// In `free`: freed by the sweep or `forget`, and not reused yet (the
    /// view in `list` is still the one it was).
    freed: AtomicBool,
    /// Waiting in [`PENDING`] to be resurrected.
    pending: AtomicBool,
}

/// Entries (and the generation a descriptor named) found while reading that
/// the sweep had freed but nobody had reused: [`sweep_views`] brings them
/// back.
static PENDING: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());

/// Entries looked at, and entries freed, per lock taking of the sweep.
const SWEEP_CHUNK: usize = 4096;
const SWEEP_FREE_CHUNK: usize = 1024;

/// Entries the sweep looks at in a frame: a lap of the table in half of
/// `idle` frames, and at least a chunk.
fn sweep_budget(len: usize, idle: u32) -> usize {
    (len.saturating_mul(2) / idle.max(1) as usize).max(SWEEP_CHUNK)
}

/// The next generation of an entry (below the bits that say a record is no
/// table entry, and never 0), as `forget` and the sweep give it.
fn next_generation(generation: u32) -> u32 {
    ((generation + 1) & GENERATIONS).max(1)
}

/// Whether an entry swept at frame `swept_at` is still in its quarantine at
/// frame `now`. A stamp ahead of `now` (another thread's frame) counts as
/// fresh.
fn quarantined(now: u32, swept_at: u32, quarantine: u32) -> bool {
    let age = now.wrapping_sub(swept_at);
    age < quarantine || age > u32::MAX / 2
}

/// Live entries below which the sweep does not run:
/// `VICTORY_VIEW_SWEEP_ABOVE`, 1,000,000 unless set (0: always sweeps). A
/// table that small costs little, and a descriptor the title copied as bytes
/// (not counted) is then never at risk.
fn sweep_above() -> usize {
    static ABOVE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ABOVE.get_or_init(|| match std::env::var("VICTORY_VIEW_SWEEP_ABOVE") {
        Ok(v) => v.trim().parse().unwrap_or_else(|_| {
            tracing::warn!(value = %v, "VICTORY_VIEW_SWEEP_ABOVE is not a number: 1000000 entries");
            1_000_000
        }),
        Err(_) => 1_000_000,
    })
}

/// Since the start: entries freed by the sweep, entries it brought back, and
/// lookups of an entry the sweep had freed and somebody had reused (a
/// descriptor still named it: a view that went null). Generation 0 is no
/// such lookup: no record names it, and the host asks for it in a slot
/// nothing was made in.
static FREED_SWEEP: AtomicU64 = AtomicU64::new(0);
static RESURRECTED: AtomicU64 = AtomicU64::new(0);
static SWEPT_LOOKUPS: AtomicU64 = AtomicU64::new(0);

/// The frame last swept (the clock of `last_used`).
static FRAME: AtomicU32 = AtomicU32::new(0);

fn clock() -> u32 {
    FRAME.load(Relaxed)
}

/// Frames a constant or placed view nobody holds waits before the sweep
/// frees it: `VICTORY_VIEW_IDLE_FRAMES`, 120 unless set; 0 turns the sweep
/// off (and the counting of holders with it).
fn idle_frames() -> u32 {
    static IDLE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *IDLE.get_or_init(|| match std::env::var("VICTORY_VIEW_IDLE_FRAMES") {
        Ok(v) => v.trim().parse().unwrap_or_else(|_| {
            tracing::warn!(value = %v, "VICTORY_VIEW_IDLE_FRAMES is not a number: 120 frames");
            120
        }),
        Err(_) => 120,
    })
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views::new());
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Buffer shapes held at most: `VICTORY_VIEW_BUFFER_SHAPES`, 65,536 unless
/// set (0: no buffer has a shape). A buffer's shape carries its width and
/// element range, which change with every temporary sub-allocation, so
/// past this its views go on as table entries (which the sweep frees).
fn buffer_shape_cap() -> u32 {
    static CAP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| match std::env::var("VICTORY_VIEW_BUFFER_SHAPES") {
        Ok(v) => v.trim().parse().unwrap_or_else(|_| {
            tracing::warn!(value = %v, "VICTORY_VIEW_BUFFER_SHAPES is not a number: 65536 shapes");
            65_536
        }),
        Err(_) => 65_536,
    })
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
///
/// Words 1 and 13 of the resource description are the filler of its layout
/// (after the dimension, and at the end): the title leaves there what its
/// stack held, and nothing reads them (`resource::texture_at` leaves them
/// out of its key too). With them in the key one texture was a shape per
/// stack content: the 4,194,304 shapes of a world run were mostly one
/// texture each many times over.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut resource = *resource;
    resource[1] = 0;
    resource[13] = 0;
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The last new buffer shape, and for each word (14 of the resource, then 14
/// of the rest) how many new buffer shapes differed from the one before in it.
#[cfg(feature = "diagnostics")]
static BUFFER_SHAPE_WORDS: std::sync::Mutex<(Option<Shape>, [u64; 28])> =
    std::sync::Mutex::new((None, [0; 28]));

/// Counts which words make new buffer shapes (diagnostics only), and says so
/// once when they reach their cap.
#[cfg(feature = "diagnostics")]
fn note_buffer_shape(shape: &Shape, at_cap: bool) {
    let mut state = BUFFER_SHAPE_WORDS.lock().unwrap_or_else(|e| e.into_inner());
    let (last, differs) = &mut *state;
    if let Some(before) = last.as_ref() {
        for k in 0..14 {
            differs[k] += u64::from(before.1[k] != shape.1[k]);
            differs[14 + k] += u64::from(before.2[k] != shape.2[k]);
        }
    }
    *last = Some(*shape);
    if at_cap {
        tracing::info!(
            resource_words = ?&differs[..14],
            rest_words = ?&differs[14..],
            "placed buffer shapes reached their cap: new shapes that differed from the one before, per word"
        );
    }
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    const fn new() -> Self {
        Views {
            list: Vec::new(),
            meta: Vec::new(),
            index: std::collections::BTreeMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            free: std::collections::VecDeque::new(),
            freed_count: 0,
            sweep_at: 0,
            shapes: Vec::new(),
            shape_index: std::collections::BTreeMap::new(),
            buffer_shapes: 0,
        }
    }

    /// Whether a new `shape` would fit: the table is not full, and a buffer's
    /// shape is under `buffer_cap` ([`buffer_shape_cap`]).
    fn has_room(&self, shape: &Shape, buffer_cap: u32) -> bool {
        self.shapes.len() < SHAPES && (shape.1[0] != 1 || self.buffer_shapes < buffer_cap)
    }

    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// there is no room for it (the view is then a table entry).
    fn shape(&mut self, shape: Shape, buffer_cap: u32) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if !self.has_room(&shape, buffer_cap) {
            return None;
        }
        let at = self.shapes.len() as u32;
        // (Resource dimension 1 is a buffer.)
        self.buffer_shapes += u32::from(shape.1[0] == 1);
        #[cfg(feature = "diagnostics")]
        if shape.1[0] == 1 {
            note_buffer_shape(&shape, self.buffer_shapes >= buffer_cap);
        }
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one (marked
    /// used at frame `now`).
    fn entry_of(&self, view: &View, now: u32) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        let meta = &self.meta[i as usize];
        if meta.last_used.load(Relaxed) != now {
            meta.last_used.store(now, Relaxed);
        }
        Some([i, self.list[i as usize].1])
    }

    /// The freed entry to reuse at frame `now`, the one freed longest ago
    /// that may be: not one resurrected since (no longer freed), not one
    /// still in its quarantine (`quarantine` frames after the sweep freed
    /// it), not one a lookup has queued for resurrection. Those passed over
    /// stay where they were in the queue.
    fn reusable(&mut self, now: u32, quarantine: u32) -> Option<u32> {
        /// The most entries passed over before a new entry is made.
        const PASSED: usize = 16;
        let mut passed: Vec<u32> = Vec::new();
        let found = loop {
            let Some(i) = self.free.pop_front() else {
                break None;
            };
            let meta = &self.meta[i as usize];
            if !meta.freed.load(Relaxed) {
                continue;
            }
            let swept = meta.swept_gen.load(Relaxed) != 0;
            if meta.pending.load(Relaxed)
                || (swept && quarantined(now, meta.swept_at.load(Relaxed), quarantine))
            {
                passed.push(i);
                if passed.len() >= PASSED {
                    break None;
                }
                continue;
            }
            break Some(i);
        };
        for i in passed.into_iter().rev() {
            self.free.push_front(i);
        }
        found
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    /// Made or found at frame `now`; a swept entry is reused only after its
    /// `quarantine` frames.
    fn entry(&mut self, view: View, now: u32, quarantine: u32) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.reusable(now, quarantine) {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        let meta = &self.meta[i as usize];
                        meta.holders.store(0, Relaxed);
                        meta.freed.store(false, Relaxed);
                        self.freed_count = self.freed_count.saturating_sub(1);
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.meta.push(Meta::default());
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        self.meta[i as usize].last_used.store(now, Relaxed);
        [i, self.list[i as usize].1]
    }

    /// One more (or one fewer) holder for the entry a descriptor record
    /// names, if it names one of the table's, of the current generation, or
    /// one the sweep freed and nobody has reused (a lookup may bring it back,
    /// and the holders it then has are these).
    fn adjust(&self, record: [u32; 3], up: bool) {
        let [tag, i, generation] = record;
        if tag != VIEW_TAG || generation >> KIND_SHIFT != 0 {
            return;
        }
        let i = i as usize;
        let Some((_, current)) = self.list.get(i) else {
            return;
        };
        let meta = &self.meta[i];
        if *current != generation
            && !(meta.freed.load(Relaxed)
                && meta.swept_gen.load(Relaxed) == generation
                && *current == next_generation(generation))
        {
            return;
        }
        let holders = &meta.holders;
        if up {
            holders.fetch_add(1, Relaxed);
        } else {
            let _ = holders.fetch_update(Relaxed, Relaxed, |h| h.checked_sub(1));
        }
    }

    /// A descriptor slot that held `old` now holds `new`. The new entry's
    /// holders go up before the old one's go down, so writing the same view
    /// over itself changes nothing.
    fn hold(&self, new: [u32; 3], old: [u32; 3]) {
        self.adjust(new, true);
        self.adjust(old, false);
    }

    /// Whether entry `i` is still of `generation`; marks it used (at `now`)
    /// if so.
    ///
    /// An entry the sweep freed whose view nobody has replaced yet (it is
    /// still in `free`, intact) counts as current too, and is queued in
    /// [`PENDING`]: a descriptor still names it (the title copied it as
    /// bytes, which `holders` does not see), and [`sweep_views`], which has
    /// the write lock this read lock cannot give, brings it back before it
    /// sweeps. What is left is a lookup of an entry already reused: it counts
    /// in [`SWEPT_LOOKUPS`].
    fn is_current(&self, i: u32, generation: u32, now: u32) -> bool {
        let i = i as usize;
        let Some((_, current)) = self.list.get(i) else {
            return false;
        };
        let meta = &self.meta[i];
        // No record names generation 0 (generations start at 1 and
        // `next_generation` skips it): a key of 0 is a slot nothing was made
        // in.
        if generation == 0 {
            return false;
        }
        if *current == generation {
            if meta.last_used.load(Relaxed) != now {
                meta.last_used.store(now, Relaxed);
            }
            return true;
        }
        if meta.swept_gen.load(Relaxed) != generation {
            return false;
        }
        if meta.freed.load(Relaxed) && *current == next_generation(generation) {
            if !meta.pending.swap(true, Relaxed) {
                PENDING
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((i as u32, generation));
            }
            return true;
        }
        SWEPT_LOOKUPS.fetch_add(1, Relaxed);
        false
    }

    /// The view of entry `i` if `generation` is still its own.
    fn find(&self, i: u32, generation: u32, now: u32) -> Option<View> {
        self.is_current(i, generation, now)
            .then(|| self.list[i as usize].0.clone())
    }

    /// Brings back entry `i` the sweep freed at `generation`, if nobody has
    /// reused it (nor made its view elsewhere): same view, same generation,
    /// so the descriptors that name it are valid again. Under the write lock.
    fn resurrect(&mut self, i: u32, generation: u32, now: u32) -> bool {
        let i = i as usize;
        let Some(meta) = self.meta.get(i) else {
            return false;
        };
        meta.pending.store(false, Relaxed);
        if !meta.freed.load(Relaxed)
            || meta.swept_gen.load(Relaxed) != generation
            || self.list[i].1 != next_generation(generation)
            || self.index.contains_key(&self.list[i].0)
        {
            return false;
        }
        self.index.insert(self.list[i].0.clone(), i as u32);
        self.list[i].1 = generation;
        meta.freed.store(false, Relaxed);
        // (The holders stay: descriptors copied since the sweep were counted
        // on the swept entry, see `adjust`.)
        meta.last_used.store(now, Relaxed);
        self.freed_count = self.freed_count.saturating_sub(1);
        true
    }

    /// The entries live: not freed (and not yet reused).
    fn live(&self) -> usize {
        self.list.len().saturating_sub(self.freed_count)
    }

    /// Drops from `free` the entries that are not freed any more
    /// (resurrected), when they are most of it: `entry` passes them over
    /// anyway, so this only keeps the queue from growing. A walk of the whole
    /// queue, hence the condition.
    fn trim_free(&mut self) {
        if self.free.len() <= 2 * self.freed_count + 1024 {
            return;
        }
        let meta = &self.meta;
        self.free.retain(|&i| meta[i as usize].freed.load(Relaxed));
    }

    /// Frees constant and placed entries nobody holds and nobody used for
    /// `idle` frames, looking at `budget` entries from where the last sweep
    /// stopped, and stopping early after `max_freed` freed. Frees them as
    /// `forget` does; no GPU object is released. Returns how many it looked
    /// at and how many it freed. It does nothing while fewer than `above`
    /// entries are live.
    fn sweep(&mut self, now: u32, idle: u32, budget: usize, max_freed: usize, above: usize) -> (usize, usize) {
        let len = self.list.len();
        if len == 0 || self.live() < above {
            return (0, 0);
        }
        let mut at = if self.sweep_at >= len { 0 } else { self.sweep_at };
        let budget = budget.min(len);
        let (mut looked, mut freed) = (0, 0);
        while looked < budget && freed < max_freed {
            let i = at;
            at = if at + 1 == len { 0 } else { at + 1 };
            looked += 1;
            let meta = &self.meta[i];
            // An age beyond half the range is a `last_used` ahead of `now`
            // (a frame stamped by another thread): fresh, not ancient.
            let age = now.wrapping_sub(meta.last_used.load(Relaxed));
            if meta.holders.load(Relaxed) != 0
                || meta.freed.load(Relaxed)
                || age < idle
                || age > u32::MAX / 2
                || !matches!(self.list[i].0, View::Placed(..) | View::Constant(..))
            {
                continue;
            }
            self.index.remove(&self.list[i].0);
            let generation = self.list[i].1;
            meta.swept_gen.store(generation, Relaxed);
            meta.swept_at.store(now, Relaxed);
            meta.freed.store(true, Relaxed);
            self.list[i].1 = next_generation(generation);
            self.free.push_back(i as u32);
            self.freed_count += 1;
            freed += 1;
        }
        self.sweep_at = at;
        (looked, freed)
    }
}

/// Frees idle views no descriptor holds (called as each frame is shown): a
/// share of the table sized for a lap in half of the idle frames, in chunks
/// (the lock is released between them so recorders are not held for long).
/// First it brings back the entries lookups found freed but not reused.
pub(crate) fn sweep_views(frame: u64) {
    let idle = idle_frames();
    if idle == 0 {
        return;
    }
    let now = frame as u32;
    FRAME.store(now, Relaxed);
    let pending = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    let mut left = None;
    let mut freed_total = 0;
    loop {
        let mut views = views_write();
        let n = match left {
            Some(n) => n,
            None => {
                let back = pending
                    .iter()
                    .filter(|&&(i, generation)| views.resurrect(i, generation, now))
                    .count();
                if back > 0 {
                    RESURRECTED.fetch_add(back as u64, Relaxed);
                }
                views.trim_free();
                sweep_budget(views.list.len(), idle).min(views.list.len())
            }
        };
        if n == 0 {
            break;
        }
        let (looked, freed) = views.sweep(now, idle, n.min(SWEEP_CHUNK), SWEEP_FREE_CHUNK, sweep_above());
        drop(views);
        freed_total += freed;
        if looked == 0 || looked >= n {
            break;
        }
        left = Some(n - looked);
    }
    if freed_total > 0 {
        FREED_SWEEP.fetch_add(freed_total as u64, Relaxed);
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let cap = buffer_shape_cap();
                    let (known, room) = {
                        let views = views_read();
                        (views.shape_index.get(&shape).copied(), views.has_room(&shape, cap))
                    };
                    // Past the cap a buffer's view goes on as a table entry
                    // without taking the write lock twice (`shape` checks the
                    // room again under it).
                    let shape = known.or_else(|| room.then(|| views_write().shape(shape, cap)).flatten());
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    let now = clock();
    if let Some(words) = views_read().entry_of(&view, now) {
        return words;
    }
    views_write().entry(view, now, idle_frames())
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory; then the shapes
/// that are of buffers, the shapes that are of textures, the entries freed
/// by the sweep since the start, those it brought back, and the lookups of a
/// swept entry that had been reused. (The entries live are the first number
/// less the second; the constant and placed entries counted are the live
/// ones.) Last, the shapes made per minute since the last call (a shape is
/// made for a placed view whose description, address apart, was not seen: if
/// it does not fall to nothing, a word of the descriptions that is no part
/// of what a view is, is still in the key).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 14] {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::Mutex<Option<(usize, std::time::Instant)>> = std::sync::Mutex::new(None);
    let views = views_read();
    let per_minute = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let (before, then) = last.unwrap_or((0, now));
        *last = Some((views.shapes.len(), now));
        let minutes = now.duration_since(then).as_secs_f64() / 60.0;
        if minutes > 0.0 { ((views.shapes.len() - before) as f64 / minutes) as u64 } else { 0 }
    };
    let each = (size_of::<(View, u32)>() + size_of::<Meta>()) as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for ((view, _), meta) in views.list.iter().zip(&views.meta) {
        if meta.freed.load(Relaxed) {
            continue;
        }
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.freed_count as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
        u64::from(views.buffer_shapes),
        views.shapes.len() as u64 - u64::from(views.buffer_shapes),
        FREED_SWEEP.load(Relaxed),
        RESURRECTED.load(Relaxed),
        SWEPT_LOOKUPS.load(Relaxed),
        per_minute,
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    // Samplers are never swept: no one counts their holders. Nor is
    // anything counted with the sweep off (`VICTORY_VIEW_IDLE_FRAMES=0`).
    let counts = idle_frames() != 0 && !matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    // The title's memory is read and written outside the table's lock. Two
    // threads writing one slot at once is the title's own race (the slot
    // ends up with one of the two views either way; only the holders of the
    // views could then be off by one, which the sweep tolerates: see
    // `Views::is_current`).
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    let old = if counts { unsafe { (handle as *const [u32; 3]).read_unaligned() } } else { [0; 3] };
    let [i, generation] = words_for(view);
    let new = [VIEW_TAG, i, generation];
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned(new) };
    // Only records that name a table entry have holders to count (the
    // others name their view whole).
    if counts && (generation >> KIND_SHIFT == 0 || (old[0] == VIEW_TAG && old[2] >> KIND_SHIFT == 0)) {
        views_read().hold(new, old);
    }
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = next_generation(generation);
        // Freed for good: not to be resurrected as a swept entry is.
        let meta = &views.meta[i as usize];
        meta.swept_gen.store(0, Relaxed);
        meta.freed.store(true, Relaxed);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push_back(i);
        views.freed_count += 1;
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => views_read().find(i, generation, clock()),
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(mut resource), Some(desc)) = (words(resource), words(desc)) {
        // The filler words (see `shape_of`) are no part of the view: the
        // entries of views that differ only in them are one.
        (resource[1], resource[13]) = (0, 0);
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(mut resource), Some(desc)) = (words(resource), words(desc)) {
        (resource[1], resource[13]) = (0, 0);
        const BUFFER: u32 = 1;
        if resource[0] != BUFFER {
            note_placed_texture_uav(&resource, &desc);
        }
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Placed unordered access views of textures the title asked for, without a
/// memory address and with one (measurement). The host leaves them null
/// (`descriptor::host`, "placed unordered texture view not mirrored"); those
/// seen so far carry no address, which the console's documentation does not
/// allow, and a shader resource view's description (the default component
/// mapping where a mip would be), as placeholders the title never writes
/// through would.
static PLACED_TEXTURE_UAVS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Counts a placed unordered access view of a texture by whether it has an
/// address; tells the first 32 with one, and both counts at powers of two.
#[cold]
fn note_placed_texture_uav(resource: &[u32; 14], desc: &[u32; 16]) {
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let n = PLACED_TEXTURE_UAVS[usize::from(address != 0)].fetch_add(1, Relaxed) + 1;
    if address != 0 && n <= 32 {
        tracing::warn!(
            n,
            address = format_args!("{address:#x}"),
            "a placed unordered access view of a texture with a memory address (the host leaves it null): resource {resource:?}, view {:?}",
            &desc[..10]
        );
    } else if n.is_power_of_two() {
        tracing::info!(
            without_address = PLACED_TEXTURE_UAVS[0].load(Relaxed),
            with_address = PLACED_TEXTURE_UAVS[1].load(Relaxed),
            "placed unordered access views of textures asked for, by whether they have a memory address"
        );
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // Only view heaps hold what the sweep frees; samplers and the rest
        // are not counted.
        let counted = kind == VIEWS_KIND && idle_frames() != 0;
        let record = |at: u64, k: u64| {
            // SAFETY: both ranges are descriptor slots the title owns.
            unsafe { ((at + k * step) as *const [u32; 3]).read_unaligned() }
        };
        let put = |to: u64, from: u64, bytes: usize| {
            // SAFETY: both ranges are descriptor slots the title owns.
            #[cfg(windows)]
            unsafe {
                crate::titlewrite::put(to as *mut u8, from as *const u8, bytes)
            };
            // SAFETY: as above.
            #[cfg(not(windows))]
            unsafe {
                std::ptr::copy(from as *const u8, to as *mut u8, bytes)
            };
        };
        if !counted {
            put(dst, src, len as usize);
        } else {
            // In pieces of 16 slots, whose records are read on the stack
            // before the table is locked (the lock is taken twice a piece,
            // never while the title's memory is read or written). Pieces go
            // backwards where the ranges overlap and the copy moves up, as
            // a memmove does.
            const PIECE: u64 = 16;
            let pieces = u64::from(count).div_ceil(PIECE);
            let backwards = dst > src && dst < src + len;
            for p in 0..pieces {
                let first = (if backwards { pieces - 1 - p } else { p }) * PIECE;
                let m = PIECE.min(u64::from(count) - first);
                let (mut sources, mut olds) = ([[0u32; 3]; PIECE as usize], [[0u32; 3]; PIECE as usize]);
                for k in 0..m {
                    sources[k as usize] = record(src, first + k);
                    olds[k as usize] = record(dst, first + k);
                }
                {
                    // The source's holders go up first: a sweep cannot free
                    // what the copy is about to name.
                    let views = views_read();
                    for &r in &sources[..m as usize] {
                        views.adjust(r, true);
                    }
                }
                put(dst + first * step, src + first * step, (m * step) as usize);
                let views = views_read();
                for &r in &olds[..m as usize] {
                    views.adjust(r, false);
                }
            }
        }
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Renderer port #2: the title's own stores tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::port_descriptors::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// A console heap method that returns a number the title may read (0x58):
/// answered with zero rather than the `E_NOTIMPL` of a missing slot.
extern "system" fn zero(_: This) -> u32 {
    0
}

/// IUnknown 3, object 4, device child 1, heap 4.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    f[11] = zero as *const (); // 0x58
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        // (Without the filler words 1 and 13, which a shape leaves out: the
        // view read back would not be the one given.)
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A view of placed memory that is a table entry (made through
    /// [`Views::entry`], so shapes do not come into it), told apart by `n`.
    fn placed_n(n: u32) -> View {
        let mut desc = [0u32; 16];
        desc[10] = n;
        View::Placed(false, [0; 14], desc)
    }

    fn holders_of(views: &Views, record: [u32; 3]) -> u32 {
        views.meta[record[1] as usize].holders.load(Relaxed)
    }

    /// What `record` does: the entry for `view`, now held by a slot that held
    /// `old`; the slot's new record.
    /// (Without a quarantine: a freed entry is reused at once. The quarantine
    /// has tests of its own.)
    fn enter_slot(v: &mut Views, old: [u32; 3], view: View, now: u32) -> [u32; 3] {
        let [i, generation] = v.entry(view, now, 0);
        let new = [VIEW_TAG, i, generation];
        v.hold(new, old);
        new
    }

    /// What the sweep freed, of all the table at once.
    fn sweep_all(v: &mut Views, now: u32, idle: u32) -> usize {
        v.sweep(now, idle, usize::MAX, usize::MAX, 0).1
    }

    #[test]
    fn enter_counts_holders() {
        let mut v = Views::new();
        let a = View::Constant(0x1000, 16);
        let r1 = enter_slot(&mut v, [0; 3], a.clone(), 1);
        assert_eq!(holders_of(&v, r1), 1);
        // The same view over itself in the same slot: no change.
        let r2 = enter_slot(&mut v, r1, a.clone(), 2);
        assert_eq!(r2, r1);
        assert_eq!(holders_of(&v, r1), 1);
        // Another slot holding it too.
        let r3 = enter_slot(&mut v, [0; 3], a, 3);
        assert_eq!(holders_of(&v, r3), 2);
        // Overwriting one slot with another view lowers it.
        let r4 = enter_slot(&mut v, r2, View::Constant(0x2000, 16), 4);
        assert_eq!(holders_of(&v, r1), 1);
        assert_eq!(holders_of(&v, r4), 1);
        // A stale old record changes nothing (and never goes below zero).
        let mut stale = r1;
        stale[2] += 1;
        enter_slot(&mut v, stale, View::Constant(0x2000, 16), 5);
        assert_eq!(holders_of(&v, r1), 1);
        // A record that names a view whole is no entry: nothing to count.
        v.hold([VIEW_TAG, 0, PLACED << KIND_SHIFT], [VIEW_TAG, 0, CONSTANT << KIND_SHIFT]);
        assert_eq!(holders_of(&v, r1), 1);
    }

    #[test]
    fn sweep_frees_orphaned_idle_placed() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        let r = enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(sweep_all(&mut v, 1000, 120), 1);
        assert_eq!(v.index.len(), 1);
        assert_eq!(v.free.len(), 1);
        assert_eq!(v.list[v.free[0] as usize].1, 2);
        assert_eq!(v.meta[v.free[0] as usize].swept_gen.load(Relaxed), 1);
        // The held one stays; the freed entry is reused.
        let r2 = enter_slot(&mut v, [0; 3], placed_n(3), 1000);
        assert_eq!(v.list.len(), 2);
        assert_ne!(r2[1], r[1]);
    }

    #[test]
    fn sweep_keeps_held() {
        let mut v = Views::new();
        enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, [0; 3], View::Constant(7, 4), 10);
        assert_eq!(sweep_all(&mut v, 100_000, 120), 0);
        assert!(v.free.is_empty());
    }

    #[test]
    fn sweep_keeps_recently_used() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(sweep_all(&mut v, 129, 120), 0);
        assert_eq!(sweep_all(&mut v, 130, 120), 1);
    }

    #[test]
    fn sweep_skips_what_it_does_not_own() {
        let mut v = Views::new();
        // A view of a resource (freed with the resource) and samplers.
        let r = enter_slot(&mut v, [0; 3], View::Shader(5, None), 10);
        enter_slot(&mut v, r, View::Sampler([0; 13]), 10);
        assert_eq!(sweep_all(&mut v, 100_000, 120), 0);
        assert!(v.free.is_empty());
    }

    #[test]
    fn no_growth_under_churn() {
        let mut v = Views::new();
        let mut slots = [[0u32; 3]; 100];
        let mut n = 0;
        for frame in 1..=2_000u32 {
            for slot in slots.iter_mut() {
                n += 1;
                *slot = enter_slot(&mut v, *slot, placed_n(n), frame);
            }
            let budget = sweep_budget(v.list.len(), 120);
            v.sweep(frame, 120, budget, SWEEP_FREE_CHUNK, 0);
        }
        assert!(v.list.len() < 20_000, "{} entries", v.list.len());
        for slot in slots {
            assert_eq!(holders_of(&v, slot), 1);
            assert!(v.find(slot[1], slot[2], 2_000).is_some());
        }
    }

    /// A descriptor copied as bytes by the title (not counted) still names a
    /// swept entry: nobody reused it, so the look brings it back.
    #[test]
    fn swept_entry_is_resurrected() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(sweep_all(&mut v, 1000, 120), 1);
        assert_eq!(v.index.len(), 1);
        // The read: the view comes back as it was, and is queued.
        assert_eq!(v.find(r[1], r[2], 1000), Some(placed_n(1)));
        assert!(v.meta[r[1] as usize].pending.load(Relaxed));
        // The sweep's side, under the write lock.
        assert_eq!(v.freed_count, 1);
        assert!(v.resurrect(r[1], r[2], 1001));
        assert_eq!(v.freed_count, 0);
        assert_eq!(v.live(), 2);
        assert_eq!(v.index.len(), 2);
        assert_eq!(v.list[r[1] as usize].1, r[2]);
        assert_eq!(v.find(r[1], r[2], 1001), Some(placed_n(1)));
        // It is swept again once idle again, and a second resurrection
        // works as well.
        assert_eq!(sweep_all(&mut v, 1001 + 120, 120), 1);
        assert!(v.resurrect(r[1], r[2], 1200));
    }

    #[test]
    fn swept_entry_already_reused_is_not_resurrected() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(sweep_all(&mut v, 1000, 120), 1);
        // Somebody takes the entry.
        let other = enter_slot(&mut v, [0; 3], placed_n(3), 1000);
        assert_eq!(other[1], r[1]);
        assert_eq!(v.find(r[1], r[2], 1001), None);
        assert!(!v.resurrect(r[1], r[2], 1001));
        // The new tenant is untouched.
        assert_eq!(v.find(other[1], other[2], 1001), Some(placed_n(3)));
    }

    /// A swept entry's index is not reused until its quarantine is over, so
    /// that a descriptor the title copied as bytes can still bring it back.
    #[test]
    fn swept_index_is_quarantined() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(sweep_all(&mut v, 1000, 120), 1);
        // Within the quarantine a new view gets a new entry; the swept one
        // keeps its place in the queue.
        let [a, _] = v.entry(placed_n(3), 1000, 120);
        assert_ne!(a, r[1]);
        let [b, _] = v.entry(placed_n(4), 1119, 120);
        assert_ne!(b, r[1]);
        assert_eq!(v.free.front().copied(), Some(r[1]));
        // And it can be brought back meanwhile.
        assert_eq!(v.find(r[1], r[2], 1119), Some(placed_n(1)));
        assert!(v.resurrect(r[1], r[2], 1119));
        // Another entry swept, after its quarantine its index is reused.
        let mut w = Views::new();
        let r = enter_slot(&mut w, [0; 3], placed_n(1), 10);
        enter_slot(&mut w, r, placed_n(2), 10);
        assert_eq!(sweep_all(&mut w, 1000, 120), 1);
        let [c, generation] = w.entry(placed_n(5), 1120, 120);
        assert_eq!((c, generation), (r[1], 2));
        // An entry `forget` freed has no quarantine.
        assert!(!quarantined(1000, 1000 - 120, 120));
        assert!(quarantined(1000, 1000 - 119, 120));
        assert!(quarantined(1000, 1001, 120), "a stamp ahead of now is fresh");
    }

    /// A sweep waits for the table to pass a size.
    #[test]
    fn sweep_waits_for_the_threshold() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(v.live(), 2);
        // Two live: below 3 nothing is freed, at 2 the orphan is.
        assert_eq!(v.sweep(1000, 120, usize::MAX, usize::MAX, 3), (0, 0));
        assert_eq!(v.freed_count, 0);
        assert_eq!(v.sweep(1000, 120, usize::MAX, usize::MAX, 2).1, 1);
        assert_eq!(v.live(), 1);
        // One live is below 2: no more sweeping.
        assert_eq!(v.sweep(2000, 120, usize::MAX, usize::MAX, 2), (0, 0));
    }

    /// An entry a lookup queued for resurrection is passed over when an index
    /// is to be reused (the sweep brings it back next frame).
    #[test]
    fn pending_entry_is_not_reused() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(sweep_all(&mut v, 1000, 120), 1);
        assert_eq!(v.find(r[1], r[2], 1000), Some(placed_n(1)));
        assert!(v.meta[r[1] as usize].pending.load(Relaxed));
        // No quarantine here: only the queued lookup keeps it.
        let [a, _] = v.entry(placed_n(3), 5000, 0);
        assert_ne!(a, r[1]);
        assert_eq!(v.free.front().copied(), Some(r[1]));
        assert!(v.resurrect(r[1], r[2], 5001));
        // Once resurrected it is no free entry: the next new view is new too.
        let [b, _] = v.entry(placed_n(4), 5001, 0);
        assert_ne!(b, r[1]);
        assert!(v.free.is_empty());
    }

    /// Descriptors copied on to a swept entry are holders that stay when the
    /// entry is brought back, and keep it from being swept again.
    #[test]
    fn holders_stay_through_a_resurrection() {
        let mut v = Views::new();
        let r = enter_slot(&mut v, [0; 3], placed_n(1), 10);
        enter_slot(&mut v, r, placed_n(2), 10);
        assert_eq!(holders_of(&v, r), 0);
        assert_eq!(sweep_all(&mut v, 1000, 120), 1);
        // A copy of the old record, made after the sweep.
        v.hold(r, [0; 3]);
        assert_eq!(holders_of(&v, r), 1);
        assert_eq!(v.find(r[1], r[2], 1001), Some(placed_n(1)));
        assert!(v.resurrect(r[1], r[2], 1001));
        assert_eq!(holders_of(&v, r), 1);
        assert_eq!(sweep_all(&mut v, 5000, 120), 0);
        // The copy overwritten: the entry has no holder, and goes.
        v.hold([0; 3], r);
        assert_eq!(holders_of(&v, r), 0);
        assert_eq!(sweep_all(&mut v, 5000, 120), 1);
    }

    /// Copying a descriptor makes a holder; overwriting the original leaves
    /// the copy's view alive.
    #[test]
    fn copy_moves_holders() {
        if idle_frames() == 0 {
            return; // `VICTORY_VIEW_IDLE_FRAMES=0`: nothing is counted
        }
        let null = std::ptr::null();
        let heap = [0u64; 2 * 4]; // two 32-byte slots
        let (s0, s1) = (heap.as_ptr() as u64, heap.as_ptr() as u64 + 32);
        // Views of a resource no other test uses: table entries.
        create_srv(null, 0x7a00_0001usize as This, std::ptr::null(), s0);
        // SAFETY: both slots are in `heap`.
        let first = unsafe { *(s0 as *const [u32; 3]) };
        let count = |r: [u32; 3]| holders_of(&views_read(), r);
        assert_eq!(count(first), 1);
        copy_simple(null, 1, s1, s0, 0);
        assert_eq!(count(first), 2);
        create_srv(null, 0x7a00_0002usize as This, std::ptr::null(), s0);
        assert_eq!(count(first), 1);
        assert_eq!(view(s1), Some(View::Shader(0x7a00_0001, None)));
        assert_eq!(view(s0), Some(View::Shader(0x7a00_0002, None)));
        // Copied over itself: no change.
        copy_simple(null, 1, s1, s1, 0);
        assert_eq!(count(first), 1);
        // Copied over by another: the last holder goes.
        copy_simple(null, 1, s1, s0, 0);
        assert_eq!(count(first), 0);
        forget(0x7a00_0001);
        forget(0x7a00_0002);
    }

    /// The filler words of the resource description (1 and 13) are what the
    /// title's stack held: they are no part of a shape.
    #[test]
    fn shape_key_ignores_filler_words() {
        let a: [u32; 14] = std::array::from_fn(|k| 100 + k as u32);
        let mut b = a;
        (b[1], b[13]) = (0xdead_beef, 0x3f80_0000);
        let desc: [u32; 16] = std::array::from_fn(|k| 7 + k as u32);
        assert_eq!(shape_of(false, &a, &desc), shape_of(false, &b, &desc));
        let mut v = Views::new();
        let first = v.shape(shape_of(false, &a, &desc).0, u32::MAX);
        let again = v.shape(shape_of(false, &b, &desc).0, u32::MAX);
        assert_eq!(first, again);
        assert_eq!(v.shapes.len(), 1);
        // Any other word of the description, or the unordered flag, does
        // make another shape.
        let mut c = a;
        c[4] += 1;
        assert_ne!(shape_of(false, &a, &desc).0, shape_of(false, &c, &desc).0);
        assert_ne!(shape_of(false, &a, &desc).0, shape_of(true, &a, &desc).0);
        // Buffers (dimension 1) and textures are told apart in the count.
        let mut buffer = a;
        buffer[0] = 1;
        v.shape(shape_of(false, &buffer, &desc).0, u32::MAX);
        assert_eq!((v.shapes.len(), v.buffer_shapes), (2, 1));
    }

    /// A buffer's resource description in a shape: its width (word 4) is what
    /// the title changes with every sub-allocation.
    fn buffer_shape(width: u32) -> Shape {
        let mut resource = [0u32; 14];
        (resource[0], resource[4]) = (1, width);
        (false, resource, [0u32; 14])
    }

    fn texture_shape(width: u32) -> Shape {
        let mut resource = [0u32; 14];
        (resource[0], resource[4]) = (3, width);
        (false, resource, [0u32; 14])
    }

    /// Buffer shapes stop at their own cap, and textures go on past it.
    #[test]
    fn buffer_shapes_have_a_cap_of_their_own() {
        let mut v = Views::new();
        for width in 0..4 {
            assert_eq!(v.shape(buffer_shape(width), 4), Some(width));
        }
        for width in 4..10 {
            assert_eq!(v.shape(buffer_shape(width), 4), None);
        }
        assert_eq!(v.buffer_shapes, 4);
        // One it knows still gives its number.
        assert_eq!(v.shape(buffer_shape(2), 4), Some(2));
        // A texture is no buffer: it still has room.
        assert_eq!(v.shape(texture_shape(1), 4), Some(4));
        assert_eq!(v.buffer_shapes, 4);
        assert!(!v.has_room(&buffer_shape(99), 4));
        assert!(v.has_room(&texture_shape(99), 4));
        assert!(v.has_room(&buffer_shape(99), 5));
        // A cap of 0: no buffer has a shape.
        let mut none = Views::new();
        assert_eq!(none.shape(buffer_shape(1), 0), None);
        assert_eq!(none.shape(texture_shape(1), 0), Some(0));
        assert_eq!(none.buffer_shapes, 0);
    }

    /// A buffer width that is new every time (a temporary sub-allocation):
    /// past the cap the views are table entries, which the sweep frees.
    #[test]
    fn buffer_churn_past_the_cap_stays_bounded() {
        let mut v = Views::new();
        let mut slots = [[0u32; 3]; 100];
        let mut n = 0u32;
        for frame in 1..=2_000u32 {
            for slot in slots.iter_mut() {
                n += 1;
                let (unordered, resource, rest) = buffer_shape(n);
                let view = match v.shape((unordered, resource, rest), 16) {
                    // (Held whole in a record in the real thing: no entry.)
                    Some(_) => placed_n(n),
                    None => {
                        let mut desc = [0u32; 16];
                        desc[10] = n;
                        View::Placed(unordered, resource, desc)
                    }
                };
                *slot = enter_slot(&mut v, *slot, view, frame);
            }
            let budget = sweep_budget(v.list.len(), 120);
            v.sweep(frame, 120, budget, SWEEP_FREE_CHUNK, 0);
        }
        assert!(v.shapes.len() <= 16, "{} shapes", v.shapes.len());
        assert!(v.list.len() < 20_000, "{} entries", v.list.len());
        for slot in slots {
            assert_eq!(holders_of(&v, slot), 1);
            assert!(v.find(slot[1], slot[2], 2_000).is_some());
        }
    }

    /// Nothing is named generation 0: a lookup of it is a slot nothing was
    /// made in, and no lookup of a swept entry.
    #[test]
    fn generation_zero_is_no_lookup_of_a_swept_entry() {
        let mut v = Views::new();
        // Entry 0 exists, and its swept generation is 0 too.
        enter_slot(&mut v, [0; 3], placed_n(1), 1);
        let before = SWEPT_LOOKUPS.load(Relaxed);
        for _ in 0..10_000 {
            assert_eq!(v.find(0, 0, 10), None);
        }
        // (Other tests may count theirs at the same time.)
        assert!(SWEPT_LOOKUPS.load(Relaxed) - before < 10_000);
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }
}
