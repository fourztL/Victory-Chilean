//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`victory_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists, entries only ever go from empty to filled.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! shortcut: a page held for anything else is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, RwLock};

use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes.
const ARENA: u64 = 64 << 20;
/// Since the start: arenas made (they live for the run) and the PC memory
/// of their own they took (what `upload::reserve` gave), for the memory line.
static ARENAS_MADE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`ARENAS_MADE`]: how many, and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn arenas_made() -> [u64; 2] {
    [0, 1].map(|i| ARENAS_MADE[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (3 GiB).
const MOST: usize = 3 << 14;
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded.
const SPARE: usize = 1024;
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
const BUILT: u64 = 4 << 20;
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults, of one frame and in all, at most: a ray in a
/// structure that is not right goes anywhere, and 2,048 a frame took all the
/// pages there are in the first seconds (run light-4).
/// `VICTORY_BVH_FAULTS` and `VICTORY_BVH_FAULTS_ALL` change them.
const FAULTS: usize = 128;
const FAULTS_ALL: usize = 2048;
/// The most either may be set to.
const FAULTS_MOST: usize = 65536;
const FAULTS_ALL_MOST: usize = 1 << 20;

/// `text` as a limit in `1..=most`, and whether it was a number at all
/// (`None`: not set, `default` is what it is). A number out of range is
/// brought into it.
fn parse_limit(text: Option<&str>, default: usize, most: usize) -> (usize, bool) {
    match text {
        None => (default, true),
        Some(t) => match t.trim().parse::<usize>() {
            Ok(n) => (n.clamp(1, most), true),
            Err(_) => (default, false),
        },
    }
}

/// A limit that an environment variable may set (said once if it is not a
/// number).
fn env_limit(name: &str, default: usize, most: usize) -> usize {
    let text = std::env::var(name).ok();
    let (n, ok) = parse_limit(text.as_deref(), default, most);
    if !ok {
        tracing::warn!(name, default, "title memory by address: not a number; the default stands");
    }
    n
}

/// Pages mapped from the faults of one frame, at most.
fn faults_per_frame() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_limit("VICTORY_BVH_FAULTS", FAULTS, FAULTS_MOST))
}

/// Pages mapped from the faults in all, at most.
fn faults_all() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_limit("VICTORY_BVH_FAULTS_ALL", FAULTS_ALL, FAULTS_ALL_MOST))
}

/// `VICTORY_BVH_FAULTS_REPEAT=1`: only pages that also faulted in the frame
/// before are mapped (off).
fn faults_repeat() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_FAULTS_REPEAT").is_some_and(|v| v == "1"))
}

/// Whether one more page may be taken from the faults: `made` so far this
/// frame, `faulted` in all.
fn within_limits(made: usize, faulted: usize, per_frame: usize, all: usize) -> bool {
    made < per_frame && faulted < all
}

/// `VICTORY_BVH_DIAG=1`: faults counted by kind (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn diag() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_DIAG").is_some_and(|v| v == "1"))
}

/// Whether `page` is one the directory can hold (not the last entry: see
/// [`Memory::possible`]).
fn in_directory(page: u64) -> bool {
    page >= 0x1_0000 && page < u64::from(MEMORY_PAGES) - 1
}

/// The page numbers in a faults buffer, which is cleared as they are read.
fn read_faults(faults: &(ID3D12Resource, *mut u32, u64)) -> Vec<u64> {
    let mut pages = Vec::new();
    for i in 1..MEMORY_FAULTS as usize {
        // SAFETY: inside the faults' mapping; the GPU may be writing,
        // a number missed now is written again next frame.
        let at = unsafe { faults.1.add(i) };
        // SAFETY: as above.
        let page = unsafe { at.read_volatile() };
        if page != 0 {
            pages.push(u64::from(page));
            // SAFETY: as above.
            unsafe { at.write_volatile(0) };
        }
    }
    pages
}
/// Frames over which every page is looked at once (the default of
/// `VICTORY_BVH_SWEEP`).
const SWEEP: usize = 128;
const SWEEP_MOST: usize = 4096;
/// Pages `VICTORY_BVH_LOOK_ALL` asks after in a frame, at most (the default of
/// `VICTORY_BVH_LOOK_ALL_MAX`), and the most that may be set.
const LOOK_ALL: usize = 2048;
const LOOK_ALL_MOST: usize = 1 << 20;

/// Whether a switch's text turns it on (`1`).
fn is_on(text: Option<&str>) -> bool {
    text.is_some_and(|t| t.trim() == "1")
}

/// `VICTORY_BVH_SWEEP=<frames>`: frames over which every page that arrived
/// by fault is looked at once, 1 to 4096 (128).
fn sweep() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_limit("VICTORY_BVH_SWEEP", SWEEP, SWEEP_MOST))
}

/// `VICTORY_BVH_LOOK_ALL=1`: pages held that only faults brought are asked
/// after the write watch every frame (off).
fn look_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| is_on(std::env::var("VICTORY_BVH_LOOK_ALL").ok().as_deref()))
}

/// `VICTORY_BVH_LOOK_ALL_MAX=<pages>`: the most pages [`look_all`] walks in
/// a frame (2048).
fn look_all_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_limit("VICTORY_BVH_LOOK_ALL_MAX", LOOK_ALL, LOOK_ALL_MOST))
}

/// `VICTORY_BVH_LAND_ALL=1`: at a submission, every page a list names that
/// the title wrote since it was taken is taken again, not only young ones
/// (off).
fn land_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| is_on(std::env::var("VICTORY_BVH_LAND_ALL").ok().as_deref()))
}

/// `VICTORY_BVH_ONE_COPY=1`: an arena is its own CPU side, the bytes the card
/// is sent from: no second 64 MB from `upload::reserve` (off).
fn one_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| is_on(std::env::var("VICTORY_BVH_ONE_COPY").ok().as_deref()))
}

/// The key under which a list refreshes the copies once: it changes with every
/// copy numbered.
fn refresh_key(copies: usize) -> usize {
    usize::MAX - (6 << 33) - copies
}

/// Reservations the title made without committing anything: (start, bytes,
/// the console's protection). Written by the title's allocation calls, read
/// by the diagnostics; a lock of its own, a leaf.
static RESERVATIONS: Mutex<Vec<(u64, u64, u32)>> = Mutex::new(Vec::new());
/// The most reservations kept.
const RESERVATIONS_MOST: usize = 1 << 16;

/// The title reserved `[at, at + len)` with the console's protection
/// `protect` and committed none of it.
pub fn title_reserved(at: u64, len: u64, protect: u32) {
    let mut list = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    // (The same range reserved again after it was freed: the latest stands.)
    if let Some(r) = list.iter_mut().find(|r| r.0 == at && r.1 == len) {
        r.2 = protect;
    } else if list.len() < RESERVATIONS_MOST {
        list.push((at, len, protect));
    }
}

/// What the reservation of `address` is: 0 none, 1 the CPU reaches it, 2
/// graphics bits and no access for the CPU as reserved (a CPU protection of 0
/// or PAGE_NOACCESS; the physical pages mapped there later have no protection
/// of their own told), 3 any other (no graphics bits and no CPU access).
/// The latest reservation that holds it. (The graphics bits are those from
/// PAGE_GRAPHICS_NOACCESS 0x800 up to PAGE_GRAPHICS_NOCACHE 0x40000, public
/// in winnt.h: 0x800 is no access, not a bit of the GPU.)
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn reservation_of(list: &[(u64, u64, u32)], address: u64) -> u8 {
    let Some(&(_, _, protect)) = list.iter().rev().find(|r| r.0 <= address && address - r.0 < r.1) else {
        return 0;
    };
    let cpu = protect & 0xff;
    let graphics = protect & 0x7_F800 != 0;
    let no_access = cpu == 0 || cpu == 1;
    if graphics && no_access {
        2
    } else if !no_access {
        1
    } else {
        3
    }
}

/// The runs `[first, end)` of consecutive pages of `pages` (sorted, no
/// repeats).
fn page_runs(pages: &[u64]) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &page in pages {
        match runs.last_mut() {
            Some(last) if last.1 == page => last.1 += 1,
            _ => runs.push((page, page + 1)),
        }
    }
    runs
}

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's memory, and the arena's place in `copies`.
    at: usize,
    copy: usize,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, and the one it came in.
    looked: u64,
    born: u64,
    /// The last frame a list named it in (`VICTORY_BVH_LOOK_ALL` only).
    named: Option<u64>,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    faults: (ID3D12Resource, *mut u32, u64),
    /// Copy `n` is `copies[n - 1]`.
    copies: Vec<Arc<Shadow>>,
    /// Places of title buffers' copies among `copies`.
    numbers: HashMap<usize, usize>,
    /// Arenas: place in `copies`, address.
    arenas: Vec<(usize, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers in the order they came, and where the sweep is.
    order: Vec<u64>,
    sweep: usize,
    /// Where `VICTORY_BVH_LOOK_ALL`'s walk of `order` is.
    look_cursor: usize,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free: the copy, the address in the arena.
    free: Vec<(usize, usize)>,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Numbers of the windows whose pages [`Memory::small`] declared written
    /// by the card (see [`BACK_PAGES`]).
    back_copies: std::collections::HashSet<usize>,
    /// Pages taken from faults.
    faulted: usize,
    /// Per host view heap (by address): the first slot of its run, and how
    /// many copies have their view there.
    heaps: HashMap<usize, (u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    /// The pages (sorted) that faulted in the last frame that had any.
    last_faults: Vec<u64>,
    /// `VICTORY_BVH_DIAG=1`: a faults buffer of the dispatches that read
    /// alone, and the pages given back by [`Memory::gone`].
    #[cfg(feature = "diagnostics")]
    reads: Option<(ID3D12Resource, *mut u32, u64)>,
    #[cfg(feature = "diagnostics")]
    freed: std::collections::HashSet<u64>,
    /// `VICTORY_BVH_FAULTS_BY`: a block of faults for each program (or each
    /// dispatch of one); `VICTORY_BVH_STALE`: what the stale scan keeps.
    #[cfg(feature = "diagnostics")]
    by: Option<by::ByProgram>,
    #[cfg(feature = "diagnostics")]
    stale: by::Stale,
    stats: Stats,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
    /// Game copies taken out of a window the builder wrote, on the card.
    size_copies: u64,
    /// `VICTORY_BVH_FAULTS_BY`: pages put in arenas over a copy the card
    /// wrote, and some of them.
    #[cfg(feature = "diagnostics")]
    held_over_gpu: u64,
    #[cfg(feature = "diagnostics")]
    held_over: Vec<u64>,
    /// Faults by [`Memory::kind`]: of dispatches that read, of the builder's.
    #[cfg(feature = "diagnostics")]
    kinds: [[u64; 9]; 2],
    /// Pages that also faulted the frame before, and pages that no limit
    /// let through.
    #[cfg(feature = "diagnostics")]
    repeated: u64,
    #[cfg(feature = "diagnostics")]
    capped: u64,
    /// Faulted pages that got no place, by [`Memory::why_not`], and some of
    /// them (address, why, [`reservation_of`]).
    #[cfg(feature = "diagnostics")]
    unmapped: [u64; 4],
    #[cfg(feature = "diagnostics")]
    unmapped_some: Vec<(u64, u8, u8)>,
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// The pages [`Memory::small`] declared written by the card in windows of
/// title memory, so that a game copy can be told, with no lock of `MEMORY`,
/// that its source is not one of those. Only ever grows (at most [`WINDOWS`]
/// pages); a leaf lock.
static BACK_PAGES: RwLock<BTreeSet<u64>> = RwLock::new(BTreeSet::new());

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, and watched for writes as the title's memory is.
        let entries = crate::upload::reserve(bytes as usize)?;
        let directory = crate::shadow::by_address(entries as u64, bytes)?;
        crate::host::name(&directory.buffer, || "title memory by address: directory".into());
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 4)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 4) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        #[cfg(feature = "diagnostics")]
        let reads = if diag() {
            host.shared_buffer(u64::from(MEMORY_FAULTS) * 4).map(|(buffer, data)| {
                crate::host::name(&buffer, || "title memory by address: faults of reads".into());
                // SAFETY: a fresh mapping of at least that many bytes.
                unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 4) };
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                (buffer, data.cast::<u32>(), gpu)
            })
        } else {
            None
        };
        // Blocks of 0xFF (empty is `u32::MAX`: the shaders note a page number,
        // which the directory's clamp keeps below it, and never read the
        // note), so that page 0 shows.
        #[cfg(feature = "diagnostics")]
        let by = if by::mode() != 0 {
            host.shared_buffer(by::BLOCKS as u64 * u64::from(MEMORY_FAULTS) * 4).map(|(buffer, data)| {
                crate::host::name(&buffer, || "title memory by address: faults by program".into());
                // SAFETY: a fresh mapping of at least that many bytes.
                unsafe { std::ptr::write_bytes(data, 0xFF, by::BLOCKS * MEMORY_FAULTS as usize * 4) };
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                by::ByProgram::new(buffer, data.cast::<u32>(), gpu, by::mode() == 2)
            })
        } else {
            None
        };
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        Some(Memory {
            directory: (entries as *mut u32, directory),
            faults: (faults, data.cast::<u32>(), gpu),
            copies: Vec::new(),
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            look_cursor: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            open: Default::default(),
            back_copies: Default::default(),
            faulted: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            last_faults: Vec::new(),
            #[cfg(feature = "diagnostics")]
            reads,
            #[cfg(feature = "diagnostics")]
            freed: Default::default(),
            #[cfg(feature = "diagnostics")]
            by,
            #[cfg(feature = "diagnostics")]
            stale: Default::default(),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
        })
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        debug_assert!(page < u64::from(MEMORY_PAGES));
        // SAFETY: inside the directory.
        unsafe { self.directory.0.add(page as usize * 2) }
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if !in_directory(page) || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Why a faulted `page` got no place (measurement only): 0 outside the
    /// directory, 1 not committed, 2 committed and not watched (not the
    /// title's GPU memory as far as we know), 3 the title's and still no place
    /// (a buffer without a copy, no number or arena left).
    #[cfg(feature = "diagnostics")]
    fn unmapped(&mut self, page: u64) {
        let at = (page * PAGE) as usize;
        let why = if !in_directory(page) {
            0
        } else if !crate::texture::committed(at as *const u8, PAGE as usize) {
            1
        } else if crate::watch::writes(at, at + PAGE as usize, true).is_none() {
            2
        } else {
            3
        };
        self.stats.unmapped[why] += 1;
        let some = &mut self.stats.unmapped_some;
        if some.len() < 8 && !some.iter().any(|s| s.0 == page * PAGE) {
            let reserved = reservation_of(&RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()), page * PAGE);
            some.push((page * PAGE, why as u8, reserved));
        }
    }

    /// Gives a copy a number, if one is left.
    fn number(&mut self, shadow: Arc<Shadow>) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.copies.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        self.copies.push(shadow);
        let n = self.copies.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Gives `page` a place, if it has none and the memory is the title's;
    /// whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        if self.copy_of(page).is_some() {
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone()) else {
                return false;
            };
            let (first, len) = shadow.span();
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let entry = self.entry(at / PAGE);
                    // SAFETY: an entry of the directory.
                    if unsafe { entry.read() } == 0 {
                        close(entry, n, at - first);
                    }
                    at += PAGE;
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                close(self.entry(page), n, start - first);
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow)
            {
                self.windows += 1;
                fill(self.entry(page), n, 0);
                return true;
            }
            return false;
        }
        if self.pages.len() >= MOST {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(MOST, "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if let Some((copy, at)) = self.free.pop() {
            self.hold(page, at, copy);
            return true;
        }
        if !self.another() {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        true
    }

    /// Another arena's pages.
    fn another(&mut self) -> bool {
        let (at, n, own) = if one_copy() {
            let Some(shadow) = crate::shadow::arena(ARENA) else {
                return false;
            };
            // Whole, as the first upload is today.
            shadow.resend(0, ARENA as usize);
            let at = shadow.span().0 as usize;
            let Some(n) = self.number(shadow) else {
                return false;
            };
            (at, n, 0)
        } else {
            let Some(at) = crate::upload::reserve(ARENA as usize) else {
                return false;
            };
            let Some(n) = crate::shadow::by_address(at as u64, ARENA).and_then(|s| self.number(s)) else {
                return false;
            };
            (at, n, ARENA)
        };
        self.arenas.push((n, at));
        ARENAS_MADE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ARENAS_MADE[1].fetch_add(own,std::sync::atomic::Ordering::Relaxed);
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| (n, at + i * PAGE as usize)));
        true
    }

    /// `page` is held at `at` in the arena that is `copy`.
    fn hold(&mut self, page: u64, at: usize, copy: usize) {
        self.pages.insert(page, Held { at, copy, taken: 0, looked: u64::MAX, born: self.frame, named: None, owners: 0, theirs: false });
        self.order.push(page);
        #[cfg(feature = "diagnostics")]
        self.freed.remove(&page);
        // A page an arena holds over a copy the card wrote: what the card
        // wrote there is not what the arena has.
        #[cfg(feature = "diagnostics")]
        if by::mode() != 0 && by::over_gpu(page * PAGE, PAGE) {
            self.stats.held_over_gpu += 1;
            if self.stats.held_over.len() < 8 {
                self.stats.held_over.push(page * PAGE);
            }
        }
        fill(self.entry(page), copy, at as u64 - self.copies[copy].span().0);
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            let Some(held) = self.pages.get_mut(&page) else { continue };
            held.owners = held.owners.saturating_sub(1);
            if held.owners == 0 && held.theirs {
                self.free.push((held.copy, held.at));
                self.pages.remove(&page);
                #[cfg(feature = "diagnostics")]
                if diag() {
                    self.freed.insert(page);
                }
                // SAFETY: an entry of the directory, under the mutex.
                unsafe { self.entry(page).write_volatile(0) };
            }
        }
        self.stats.gone += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    fn look_again(&mut self) {
        for _ in 0..self.order.len().div_ceil(sweep()) {
            self.sweep = (self.sweep + 1) % self.order.len();
            let page = self.order[self.sweep];
            if self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(sweep()) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let mapped = self.map(address / PAGE);
        let Some(n) = mapped.then(|| self.copy_of(address / PAGE)).flatten() else {
            return;
        };
        // Only a copy the address lies in is opened: a page that a buffer or
        // a window covers in part points at it for the rest, and an address
        // outside it is not the title's write to that buffer.
        if self.copies[n].offset_in(address).is_none() {
            return;
        }
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        self.copies[n].keep_stores();
        let (first, len) = self.copies[n].span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                fill(self.entry(page), n, page * PAGE - first);
            }
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        #[cfg(feature = "diagnostics")]
        self.note_named(first, end);
        if look_all() {
            let frame = self.frame;
            for page in first..end {
                if let Some(held) = self.pages.get_mut(&page) {
                    held.named = Some(frame);
                }
            }
        }
        self.bring(first, end);
    }

    /// `VICTORY_BVH_LOOK_ALL=1`: every frame, up to [`look_all_max`] of the
    /// pages held that no list named in this frame or the one before (the
    /// ones that only arrived by fault, and that the slow sweep would leave
    /// old) are asked after in runs of consecutive pages, and those the title
    /// wrote since they were taken are taken again. A cursor over `order`
    /// goes on where it stopped, so every page is reached in
    /// `held / look_all_max` frames.
    fn look_all(&mut self) {
        let len = self.order.len();
        if len == 0 {
            return;
        }
        let frame = self.frame;
        let mut pages = Vec::new();
        for _ in 0..look_all_max().min(len) {
            self.look_cursor = (self.look_cursor + 1) % len;
            let page = self.order[self.look_cursor];
            let Some(held) = self.pages.get(&page) else { continue };
            // (A page a list names is brought by that list, later in the
            // frame, and so is as new as it can be.)
            if held.looked == frame || held.named.is_some_and(|f| frame.saturating_sub(f) <= 1) {
                continue;
            }
            pages.push(page);
        }
        pages.sort_unstable();
        pages.dedup();
        let started = std::time::Instant::now();
        for (first, end) in page_runs(&pages) {
            let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
            self.bring_answered(first, end, answer.as_ref(), true);
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them.
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        let started = std::time::Instant::now();
        let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
        self.bring_answered(first, end, answer.as_ref(), false);
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// [`Memory::bring`] with the write watch's `answer` for `[first, end)`
    /// already asked. `only_stale`: a page that is not stale is left alone
    /// (not counted as looked at this frame, so a list that names it later
    /// in the frame still looks).
    fn bring_answered(&mut self, first: u64, end: u64, answer: Option<&(u64, Vec<(usize, u64)>)>, only_stale: bool) {
        let frame = self.frame;
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            let wrote = answer.map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if only_stale && !stale {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let shadow = &self.copies[held.copy];
            let base = held.at - shadow.span().0 as usize;
            let mut title = [0u8; PIECE];
            for piece in (0..PAGE as usize).step_by(PIECE) {
                let from = (page * PAGE) as usize + piece;
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, PIECE, false);
                // SAFETY: a page of an arena of ours, under the mutex.
                let ours = unsafe { std::slice::from_raw_parts_mut((held.at + piece) as *mut u8, PIECE) };
                if one_copy() && !never {
                    let runs = put(held.at + piece, &title, ours);
                    shadow.card_changed_runs(runs.iter().map(|&(a, b)| (base + piece + a, base + piece + b)));
                    self.stats.changed += runs.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>();
                } else {
                    self.stats.changed += merge(&title, ours, never) as u64 * 4;
                }
            }
            if never {
                shadow.resend(base, base + PAGE as usize);
            }
        }
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            let last = (address + VIEW - 1) / PAGE;
            // `VICTORY_BVH_LAND_ALL=1`: and every page the list names that the
            // title wrote since it was last taken (between recording and
            // submitting, mostly). (Asked once for the whole range, under the
            // mutex, as `bring` does.)
            let answer = if land_all() {
                crate::watch::writes((page * PAGE) as usize, ((last + 1) * PAGE) as usize, true)
            } else {
                None
            };
            for page in page..=last {
                let Some(held) = self.pages.get(&page) else { continue };
                let young = held.born + YOUNG >= self.frame;
                // (Never taken: `bring` does that, with the whole page sent.)
                let newer = held.taken != 0
                    && answer.as_ref().is_some_and(|(_, w)| {
                        w.binary_search_by_key(&(page as usize), |w| w.0).is_ok_and(|i| w[i].1 > held.taken)
                    });
                if young || newer {
                    self.take(page, 0, PAGE as usize, false);
                }
                if newer && let Some((now, _)) = &answer && let Some(held) = self.pages.get_mut(&page) {
                    held.taken = (*now).max(1);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.gone(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.theirs |= new;
                }
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        crate::watch::wrote(self.entry(page) as usize, 8);
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else { return };
        let shadow = &self.copies[held.copy];
        let base = held.at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // SAFETY: a page of an arena of ours, under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held.at + at) as *mut u8, n) };
            if one_copy() && !whole {
                let runs = put(held.at + at, &title[..n], ours);
                shadow.card_changed_runs(runs.iter().map(|&(a, b)| (base + at + a, base + at + b)));
            } else if *ours != title[..n] {
                ours.copy_from_slice(&title[..n]);
                // (An arena that is its own CPU side is not watched.)
                if !one_copy() {
                    crate::watch::wrote(held.at + at, n);
                }
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        }
    }

    /// The pages shaders found empty since the last frame.
    fn take_faults(&mut self) {
        let mut pages = read_faults(&self.faults);
        #[cfg(feature = "diagnostics")]
        let reads = self.reads.as_ref().map(read_faults).unwrap_or_default();
        #[cfg(feature = "diagnostics")]
        if diag() {
            // Looked at before anything is mapped (only with the switch: each
            // look asks the working set and walks the packed structures).
            for (which, list) in [&reads, &pages].into_iter().enumerate() {
                for &page in list {
                    let kind = self.kind(page);
                    self.stats.kinds[which][kind] += 1;
                }
            }
            pages.extend_from_slice(&reads);
        }
        // The blocks of `VICTORY_BVH_FAULTS_BY`: counted by kind and read; the
        // pages other than 0 are mapped as the rest are.
        #[cfg(feature = "diagnostics")]
        {
            let blocks = self.take_blocks();
            pages.extend_from_slice(&blocks);
        }
        if pages.is_empty() {
            self.last_faults.clear();
            return;
        }
        pages.sort_unstable();
        #[cfg(feature = "diagnostics")]
        pages.dedup();
        let (per_frame, all, repeat) = (faults_per_frame(), faults_all(), faults_repeat());
        let mut made = 0;
        for &page in &pages {
            let again = self.last_faults.binary_search(&page).is_ok();
            #[cfg(feature = "diagnostics")]
            if again {
                self.stats.repeated += 1;
            }
            if (repeat && !again) || self.copy_of(page).is_some() {
                continue;
            }
            if !within_limits(made, self.faulted, per_frame, all) {
                #[cfg(feature = "diagnostics")]
                {
                    self.stats.capped += 1;
                }
                continue;
            }
            if self.map(page) {
                made += 1;
                self.faulted += 1;
                self.bring(page, page + 1);
            } else {
                #[cfg(feature = "diagnostics")]
                if diag() {
                    self.unmapped(page);
                }
            }
        }
        self.stats.faults += pages.len() as u64;
        self.last_faults = pages.clone();
        // Each is an access that read 0 or was dropped.
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if said < 40 || said.is_multiple_of(100) {
            let some: Vec<String> = pages
                .iter()
                .step_by(pages.len().div_ceil(12))
                .map(|&p| format!("{:#x}", p * PAGE))
                .collect();
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                ?some,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now"
            );
        }
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each.
    fn named_in_upload(&mut self, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        let mut seen = std::collections::HashSet::new();
        for &word in words {
            if word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word) && seen.insert(word / PAGE) && self.map(word / PAGE) {
                let page = word / PAGE;
                #[cfg(feature = "diagnostics")]
                self.note_named(page, page + 1);
                self.bring(page, page + 1);
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.copy_of(page)
                && !self.pages.contains_key(&page)
            {
                self.copies[k].refresh(list, at, n);
                self.copies[k].gpu_writes(list, at, n);
                self.stats.back += 1;
                // A window (not the buffer's own copy): a game copy out of it
                // may be done on the card ([`written_by_address`]).
                if !matches!(crate::shadow::peek(page * PAGE, PAGE), Some(s) if Arc::ptr_eq(&s, &self.copies[k])) {
                    self.back_copies.insert(k);
                    // (Looked at with the read lock first: the same pages come
                    // back in every list.)
                    if !BACK_PAGES.read().unwrap_or_else(|e| e.into_inner()).contains(&page) {
                        BACK_PAGES.write().unwrap_or_else(|e| e.into_inner()).insert(page);
                    }
                }
            }
            at += n;
        }
    }

    /// The window that holds `[src, src + len)` for shaders, if the builder writes it there ([`Memory::small`]) and the
    /// directory's entry reads the same byte of it as the copy's own offset
    /// ([`slot_source`]). Not an arena's page, not a buffer's own copy, not
    /// title memory in place.
    fn by_address_source(&self, src: u64, len: u64) -> Option<Arc<Shadow>> {
        let page = src / PAGE;
        if !in_directory(page) {
            return None;
        }
        let k = self.copy_of(page)?;
        if !self.back_copies.contains(&k) || self.pages.contains_key(&page) {
            return None;
        }
        let shadow = &self.copies[k];
        if shadow.in_place() {
            return None;
        }
        let entry = self.entry(page);
        // SAFETY: an entry of the directory (two dwords), under the mutex.
        let (word, offset) = unsafe { (entry.read(), entry.add(1).read()) };
        slot_source(word, src, len, shadow.span(), offset)?;
        Some(shadow.clone())
    }

    /// Every copy is brought up to date when `list` is submitted, after what
    /// it deferred so far (once until a copy of the title's intervenes).
    fn bring_up(&self, list: &HostList) {
        let (start, len) = self.directory.1.span();
        self.directory.1.refresh(list, start, len);
        for shadow in &self.copies {
            let (start, len) = shadow.span();
            shadow.refresh(list, start, len);
        }
    }

    /// Every ten seconds or so, what was used.
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let s = std::mem::take(&mut self.stats);
        #[cfg(feature = "diagnostics")]
        if diag() {
            tracing::info!(
                "title memory by address, faults by kind: reads {:?} builds {:?}, repeated {}, capped {}; \
                 got no place: outside {} not committed {} not watched {} ours yet none {}, some (address, why, reservation) {:x?}",
                s.kinds[0],
                s.kinds[1],
                s.repeated,
                s.capped,
                s.unmapped[0],
                s.unmapped[1],
                s.unmapped[2],
                s.unmapped[3],
                s.unmapped_some
            );
        }
        #[cfg(feature = "diagnostics")]
        self.by_report();
        #[cfg(feature = "diagnostics")]
        if by::mode() != 0 {
            tracing::info!(
                "pages put in arenas over a copy the card wrote: {} {:x?}",
                s.held_over_gpu,
                s.held_over
            );
        }
        tracing::info!(
            "size copy: {} game copies taken on the card out of a window the builder wrote ({} windows)",
            s.size_copies,
            self.back_copies.len()
        );
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas, {} copies in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy, {:.1} pages turned down, {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms; {} windows; since the last line {} KB of packed structures came and {} of them went, \
             and pages for constants {}, views written {}, others {}, upload memory {}, faults in all {}",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            self.copies.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.unknown as f64 / frames,
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.came[0],
            s.came[1],
            s.came[2],
            s.came[3],
            self.faulted
        );
        self.stats.from = Some((now, self.frame));
    }
}

#[cfg(feature = "diagnostics")]
impl Memory {
    /// Why `page` had no copy when a shader touched it (a guess made after
    /// the fact, and with no effect on any state): 0 outside the directory,
    /// 1 not committed, 2 in a title buffer with unordered access, 3 in one
    /// without (or none yet), 4 in a window of small title buffers, 5 given
    /// back by [`Memory::gone`], 6 inside a known packed structure, 7 a place
    /// in an arena, 8 it has a copy by now.
    ///
    /// shortcut: it takes the first that holds, in the order 0, 8, 5, 1, 6,
    /// 2/3, 4, 7; a page that is in two is told as the first.
    fn kind(&self, page: u64) -> usize {
        if !in_directory(page) {
            return 0;
        }
        if self.copy_of(page).is_some() {
            return 8;
        }
        if self.freed.contains(&page) {
            return 5;
        }
        let start = page * PAGE;
        if !crate::texture::committed(start as *const u8, PAGE as usize) {
            return 1;
        }
        if self.packed.iter().any(|(&a, p)| a / PAGE <= page && page <= (a + p.len - 1) / PAGE) {
            return 6;
        }
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            // SAFETY: a live buffer.
            let uav = crate::shadow::peek(start, PAGE)
                .is_some_and(|s| unsafe { s.buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0);
            return if uav { 2 } else { 3 };
        }
        if crate::shadow::small_buffer_in(start, PAGE, BACK) {
            return 4;
        }
        7
    }

    /// What holds the page of `address` for shaders: an arena, a title
    /// buffer's copy, a window, or nothing.
    fn owner(&self, address: u64) -> &'static str {
        let page = address / PAGE;
        if self.pages.contains_key(&page) {
            return "arena";
        }
        let Some(k) = self.copy_of(page) else { return "none" };
        match crate::shadow::peek(page * PAGE, PAGE) {
            Some(s) if Arc::ptr_eq(&s, &self.copies[k]) => "buffer copy",
            _ => "window",
        }
    }
}

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// Whether a submission that asks for the sizes of structures is waited for,
/// and landed, before the title goes on (`VICTORY_BVH_SIZES_WAIT=1`; off).
///
/// Off: it does not help. In run light-15, with it, 33 of 154 copies had the
/// slot's old size still (all of them recorded one frame after the size was
/// asked for) against 53 of 230 in light-11, 48 of 275 dynamic structures
/// were good, and the title asks in every frame, so every frame waits (109 ms
/// against 90). The title reads the slot before our submission of the asking
/// list is through, or reads it for another purpose; not known.
///
/// The title asks for a new structure's compacted size (a program of one
/// thread stores it into a small buffer), reads it a frame or two later
/// without looking whether it is there, takes memory of that size and copies
/// the structure into it. With submissions that land up to two frames late it
/// read what the slot held before, some other structure's size, and the copy
/// wrote over its neighbours: of 230 such copies of run light-11, 99 were
/// asked for two frames earlier and landed in that frame, none of those with
/// the right size.
///
/// Why, as found later: the title's copy of the slot's 8 bytes had no host
/// copy at its destination, so it was a step of the CPU
/// ([`HostList::defer_copy`]), done when the submission is prepared, before the
/// card ran the list; and the wait comes after the submission, when that copy
/// is done already. Between submissions the order holds; within one it did
/// not. See [`written_by_address`] for the copy on the card.
fn sizes_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_SIZES_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1])
        && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
        && written.first().is_some_and(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_wait() && lists.any(|l| l.used(SIZES));
    if asked {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}

/// Where in a window's copy a game copy of `[src, src + len)` is read, if the
/// directory's `entry` (its number word) and `offset` (its second dword) say
/// the same byte as the copy that begins at `span.0` and is `span.1` long: not
/// of zero bytes, not over two pages, not of an entry that is empty or
/// read-only, not out of the copy. A shader adds the low 16 bits of the
/// address to `offset` in 32 bits.
fn slot_source(entry: u32, src: u64, len: u64, span: (u64, u64), offset: u32) -> Option<u64> {
    if len == 0 || entry == 0 || entry & MEMORY_READ_ONLY != 0 {
        return None;
    }
    let last = src.checked_add(len - 1)?;
    if src / PAGE != last / PAGE {
        return None;
    }
    let (first, size) = span;
    let at = src.checked_sub(first)?;
    if at.checked_add(len)? > size {
        return None;
    }
    let seen = ((src % PAGE) as u32).wrapping_add(offset);
    (u64::from(seen) == at & 0xFFFF_FFFF).then_some(at)
}

/// The window a game copy of `[src, src + len)` is to be read from on the card
/// ([`Memory::by_address_source`]). A game copy of a buffer whose source lies
/// in a window the builder wrote ([`Memory::small`]; the title's program of a
/// structure's compacted size stores into it, by address) is done on the card
/// at its place in the list, out of that window, into the host copy of its
/// destination (made if it has none, up to 64 MiB), which is then declared
/// written by the card, so that it comes back to title memory before the
/// title is told of the submission.
///
/// Done any other way, the copy (`sizes_wait`'s note says why the wait does not help) is a
/// step of the CPU done when the submission is prepared, before the card has
/// run the list: it copies the slot's old size, the title takes memory of
/// that size and the compaction writes over the next structure's. A copy over
/// two pages, of an entry that is closed or empty, or that does not read the
/// same byte of the window as the copy's own offset, is not taken.
///
/// For a page [`Memory::small`] never declared, it returns before `MEMORY` is
/// taken.
pub(crate) fn written_by_address(src: usize, len: usize) -> Option<Arc<Shadow>> {
    if len == 0 {
        return None;
    }
    let page = src as u64 / PAGE;
    if !BACK_PAGES.read().unwrap_or_else(|e| e.into_inner()).contains(&page) {
        return None;
    }
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let m = guard.as_mut()?;
    let shadow = m.by_address_source(src as u64, len as u64)?;
    m.stats.size_copies += 1;
    Some(shadow)
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // SAFETY: an entry of the directory, under the mutex.
    unsafe {
        entry.add(1).write_volatile(offset as u32);
        entry.write_volatile(n as u32 + 1);
    }
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// [`one_copy`]: the dwords of `ours` (at address `at`) that differ from `title` take its bytes; their runs (offsets in `ours`).
fn put(at: usize, title: &[u8], ours: &mut [u8]) -> Vec<(usize, usize)> {
    let runs = crate::shadow::word_runs(at, title, ours);
    for &(a, n) in &runs {
        ours[a..a + n].copy_from_slice(&title[a..a + n]);
    }
    runs.into_iter().map(|(a, n)| (a, a + n)).collect()
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ. How many.
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    let mut changed = 0;
    for (t, o) in title.chunks_exact(4).zip(ours.chunks_exact_mut(4)) {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
        }
    }
    changed
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
///
/// `program`: the shader's hash, and `builder`: whether it is the structure
/// builder (for `VICTORY_BVH_FAULTS_BY`).
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
    program: &str,
    builder: bool,
) -> Option<Ready> {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.take_faults();
        m.look_again();
        if look_all() {
            m.look_all();
        }
        m.report();
        #[cfg(feature = "diagnostics")]
        {
            m.by_new_frame();
            if by::stale_on() && frame.is_multiple_of(10) {
                m.stale_scan();
            }
        }
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_wait() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
    }
    while builds && m.free.len() < SPARE && m.pages.len() + m.free.len() < MOST && m.another() {}
    m.stats.uses[usize::from(builds)] += 1;
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    const READ: usize = usize::MAX - 0x6d;
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && crate::shadow::in_buffer(at, 1).is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && new
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        held.theirs = true;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            list.defer_host(move || {
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.land(at);
                }
            });
            m.bring_up(list);
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = crate::shadow::in_buffer(at, 1)
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && crate::shadow::in_buffer(at, 1).is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, BUILT);
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match crate::shadow::in_buffer(at, 1) {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                m.ready(at, if builds { VIEW } else { PAGE });
                came[2] += held(m).saturating_sub(before);
            }
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    // The pages held are counted again when this list is submitted: what was
    // written between its recording and its submission.
    #[cfg(feature = "diagnostics")]
    if builds {
        m.stale_record(list);
    }
    let key = std::ptr::from_ref(heap) as usize;
    let (base, made) = match m.heaps.get(&key) {
        Some(&run) => run,
        None => {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            // Every slot of the run: a number shows no view of another kind.
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            (base, 0)
        }
    };
    for (n, shadow) in m.copies.iter().enumerate().skip(made as usize) {
        let (_, len) = shadow.span();
        heap.raw_uav_at(base + 1 + n as u32, &shadow.buffer, 0, len);
    }
    m.heaps.insert(key, (base, m.copies.len() as u32));
    // Every copy by every list that has come to by-address memory, whoever
    // numbered it: an arena another list made while this one was being
    // recorded was brought up to date by that list's submission alone, which
    // may run after this one's (structures unpacked from zeros, and then
    // written over by the arena's first upload: in frames that stream much in
    // half of them, run light-8).
    let first_read = list.first_use(READ);
    if list.first_use(refresh_key(m.copies.len())) {
        m.bring_up(list);
    }
    if first_read {
        list.keep(&m.faults.0);
        #[cfg(feature = "diagnostics")]
        if let Some(reads) = &m.reads {
            list.keep(&reads.0);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(by) = &m.by {
            list.keep(&by.buffer.0);
        }
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    // With `VICTORY_BVH_FAULTS_BY` the block of the program (or dispatch).
    #[cfg(feature = "diagnostics")]
    let block = m.by_note(program, builder, builds, addresses, written, constants, threads);
    let directory = &m.directory.1;
    // With `VICTORY_BVH_DIAG=1` the dispatches that read note their faults
    // apart from the builder's (the same binding, another buffer).
    #[cfg(feature = "diagnostics")]
    let faults = match (block, &m.reads, use_) {
        (Some(block), _, _) => block,
        (None, Some(reads), Use::Reads) => reads.2,
        _ => m.faults.2,
    };
    #[cfg(not(feature = "diagnostics"))]
    let faults = m.faults.2;
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        faults,
        base,
    })
}

/// `VICTORY_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("VICTORY_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let arena = self.arenas.iter().position(|a| a.0 == held.copy).unwrap_or(usize::MAX);
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for &(n, _) in &self.arenas {
                let buffer = &self.copies[n].buffer;
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.list.CopyBufferRegion(&to, 0, buffer, 0, ARENA);
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

/// Diagnostics of where the faults come from (all off unless asked for):
/// `VICTORY_BVH_FAULTS_BY=program|dispatch` (a block of faults for each
/// program, or each dispatch of one, with the faults told apart by kind),
/// `VICTORY_BVH_FAULTS_WHO=1` (where the address of a fault is in what the CPU
/// can see of the dispatch) and `VICTORY_BVH_STALE=1` (pages held that title
/// memory wrote after they were taken).
#[cfg(feature = "diagnostics")]
mod by {
    use super::*;

    /// Blocks of [`MEMORY_FAULTS`] dwords in the buffer; block 0 is every
    /// program that came after the others had them all.
    pub(super) const BLOCKS: usize = 256;
    /// Pages kept as a sample, and lost-high-part guesses, of a block.
    const SAMPLE: usize = 8;
    const LOST: usize = 4;
    /// Pages whose source is looked for, of a block and an interval.
    const WHO: usize = 4;
    /// The bytes of a view looked at for a source.
    const SEARCH: usize = 256 << 10;
    /// Lines of the report.
    const LINES: usize = 16;
    const SUBS: usize = 15;
    /// Pages kept as a sample of each kind.
    const SAMPLES: usize = 4;

    /// 0 off, 1 by program, 2 by dispatch (a program's n-th in a frame).
    pub(super) fn mode_of(text: Option<&str>) -> u8 {
        match text.map(str::trim) {
            Some("program") => 1,
            Some("dispatch") => 2,
            _ => 0,
        }
    }

    pub(super) fn mode() -> u8 {
        static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *M.get_or_init(|| mode_of(std::env::var("VICTORY_BVH_FAULTS_BY").ok().as_deref()))
    }

    fn who() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_FAULTS_WHO").is_some_and(|v| v == "1"))
    }

    pub(super) fn stale_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_STALE").is_some_and(|v| v == "1"))
    }

    /// What a faulting page is (a guess made after the fact).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum Sub {
        /// 0a: page 0 (a null base).
        Null,
        /// 0b: below 0x10000 (a lost high part?).
        Low,
        /// 0c: the last entry of the directory, or past it.
        Last,
        /// 1a-b: no part of it can be read; it is in a title buffer (whole or
        /// in part).
        UnmappedBuffer,
        /// 1a-g: no part can be read; it is in a reservation for the GPU alone.
        UnmappedGpu,
        /// 1a-r: no part can be read; it is in another reservation.
        UnmappedReserved,
        /// 1a-n: no part can be read; in no buffer and no reservation.
        UnmappedNowhere,
        /// 1b: some part of it can.
        Partial,
        /// 1c: a sentinel (0xFFFFFFFF as a node pointer) from a known page.
        Sentinel,
        /// 1d: 4 GiB from a known page.
        Far,
        /// 7a: 4 to 64 MiB after a view that is written.
        Near,
        /// 7b: the rest of those that could be held.
        Rest,
        /// 7g: one that could be held, with a copy the card wrote over it
        /// (a buffer's or a window).
        RestOverGpu,
        /// 9: committed, not watched (so not held).
        Unwatched,
        /// 2-6 and 8 of [`Memory::kind`].
        Other,
    }

    impl Sub {
        fn index(self) -> usize {
            self as usize
        }
    }

    /// What [`classify`] needs to know of a page, asked of the process.
    pub(super) struct Facts {
        /// [`Memory::kind`].
        pub(super) kind: usize,
        /// Of kind 1: the kernel pages that can be read, and there are.
        pub(super) readable: (usize, usize),
        /// Of kind 7: whether the write watch answers for it.
        pub(super) watched: bool,
        /// A known page is 0x80000 or 0x7FFFF before it.
        pub(super) sentinel: bool,
        /// A known page is 4 GiB from it.
        pub(super) far: bool,
        /// Of kinds 1 and 7, the title buffer that covers most of it: 0 none,
        /// 1 whole with a copy, 2 whole without one, 3 in part with a copy, 4
        /// in part without one.
        pub(super) buffer: u8,
        /// That buffer's copy was declared written by shaders.
        pub(super) wrote: bool,
        /// A window holds it whole: 0 no, 1 yes, 2 and shaders wrote it.
        pub(super) window: u8,
        /// Of kinds 1 and 7: the reservation it is in ([`reservation_of`]).
        pub(super) reserve: u8,
    }

    /// Whether a copy the card was declared to write lies on `[address, address
    /// + len)`: a buffer's that covers most of it, or a window that holds it.
    pub(super) fn over_gpu(address: u64, len: u64) -> bool {
        crate::shadow::overlap(address, len).is_some_and(|(_, _, _, copy)| copy.is_some_and(|c| c.written()))
            || crate::shadow::window_peek(address, len).is_some_and(|w| w.written())
    }

    /// `written`: the addresses of the views the dispatch writes.
    pub(super) fn classify(page: u64, f: &Facts, written: &[u64]) -> Sub {
        match f.kind {
            0 if page == 0 => Sub::Null,
            0 if page < 0x1_0000 => Sub::Low,
            0 => Sub::Last,
            1 if f.sentinel => Sub::Sentinel,
            1 if f.far => Sub::Far,
            1 if f.readable.0 == 0 => match f.buffer {
                1 | 3 => Sub::UnmappedBuffer,
                _ if f.reserve == 2 => Sub::UnmappedGpu,
                _ if f.reserve != 0 => Sub::UnmappedReserved,
                _ => Sub::UnmappedNowhere,
            },
            1 => Sub::Partial,
            7 if !f.watched => Sub::Unwatched,
            7 if f.wrote || f.window == 2 => Sub::RestOverGpu,
            7 => {
                let at = page * PAGE;
                if written.iter().any(|&w| at.checked_sub(w).is_some_and(|d| (4 << 20..=64 << 20).contains(&d))) {
                    Sub::Near
                } else {
                    Sub::Rest
                }
            }
            _ => Sub::Other,
        }
    }

    /// D8: a fault 7b in a reservation for the GPU alone.
    pub(super) fn rest_gpu(sub: Sub, f: &Facts) -> bool {
        sub == Sub::Rest && f.reserve == 2
    }

    /// The page a low page would be with a high part: `his` are the high
    /// parts (bits 32 and up of addresses) the dispatch has about it, and
    /// `real` tells whether a page is one.
    pub(super) fn lost_high(page: u64, his: &[u64], real: impl Fn(u64) -> bool) -> Option<u64> {
        his.iter().filter(|&&h| h > 0).map(|&h| h << 16 | page).find(|&p| real(p))
    }

    /// The runs `[first, end)` of consecutive pages of `pages` (sorted, no
    /// repeats).
    pub(super) fn runs(pages: &[u64]) -> Vec<(u64, u64)> {
        super::page_runs(pages)
    }

    /// The block of a key, one it had or the next free one; block 0 when
    /// there is none (`used` counts the blocks given, 0 included).
    pub(super) fn assign(keys: &mut HashMap<(u64, u32), usize>, used: &mut usize, blocks: usize, key: (u64, u32)) -> usize {
        if let Some(&block) = keys.get(&key) {
            return block;
        }
        if *used >= blocks {
            return 0;
        }
        let block = *used;
        *used += 1;
        keys.insert(key, block);
        block
    }

    /// The page numbers a block holds (the dwords that are not `u32::MAX`,
    /// from the second: the first is a sink), which are put back to it.
    pub(super) fn read_block(block: *mut u32) -> Vec<u64> {
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the block (`MEMORY_FAULTS` dwords); the GPU may
            // be writing, a number missed now is written again next frame.
            let at = unsafe { block.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != u32::MAX {
                pages.push(u64::from(page));
                // SAFETY: as above.
                unsafe { at.write_volatile(u32::MAX) };
            }
        }
        pages
    }

    /// How an address was found in bytes of the dispatch.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum Enc {
        /// A qword whose bits 16 and up are the page.
        Qword,
        /// A dword in units of 256 bytes.
        Units256,
        /// A dword whose bits 16 and up are the page's low 16 bits (the high
        /// part lost).
        LoOnly,
        /// A node pointer: a dword in units of 8 bytes from a base (0 or the
        /// page of a view).
        NodePtr,
    }

    /// The first place in `bytes` (dword aligned) where `page` is written as
    /// an encoding, trying them in the order of [`Enc`]. Not page 0: zeros
    /// are everywhere.
    pub(super) fn find_sources(bytes: &[u8], page: u64, bases: &[u64]) -> Option<(Enc, usize)> {
        if page == 0 {
            return None;
        }
        let dwords = || bytes.chunks_exact(4).enumerate().map(|(i, c)| (i * 4, u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        let qwords = || {
            bytes
                .windows(8)
                .enumerate()
                .step_by(4)
                .map(|(i, c)| (i, u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])))
        };
        if let Some((at, _)) = qwords().find(|&(_, v)| v >> 16 == page) {
            return Some((Enc::Qword, at));
        }
        if page < 1 << 24
            && let Some((at, _)) = dwords().find(|&(_, c)| u64::from(c) >> 8 == page)
        {
            return Some((Enc::Units256, at));
        }
        if page & 0xFFFF != 0
            && let Some((at, _)) = dwords().find(|&(_, c)| u64::from(c >> 16) == page & 0xFFFF)
        {
            return Some((Enc::LoOnly, at));
        }
        let node = |c: u32| u64::from(c) << 3 >> 16;
        for base in std::iter::once(0).chain(bases.iter().copied()) {
            if let Some(offset) = page.checked_sub(base)
                && let Some((at, _)) = dwords().find(|&(_, c)| node(c) == offset)
            {
                return Some((Enc::NodePtr, at));
            }
        }
        None
    }

    /// What is known of the dispatches of a block.
    #[derive(Default)]
    pub(super) struct Info {
        program: String,
        n: u32,
        builder: bool,
        builds: bool,
        /// The frame + 1 it was last given (0: never).
        touched: u64,
        /// Since the last report.
        dispatches: u64,
        faults: u64,
        subs: [u64; SUBS],
        /// D8: the faults 7b in a reservation for the GPU alone.
        rest_gpu: u64,
        /// Pages of each kind, up to [`SAMPLES`].
        samples: [Vec<u64>; SUBS],
        lost: Vec<u64>,
        who_left: usize,
        /// Of the last dispatch.
        threads: Option<[u32; 3]>,
        views: Vec<u64>,
        written: Vec<u64>,
        constants: Vec<u32>,
    }

    impl Info {
        fn reset(&mut self) {
            self.dispatches = 0;
            self.faults = 0;
            self.subs = [0; SUBS];
            self.rest_gpu = 0;
            self.samples.iter_mut().for_each(Vec::clear);
            self.lost.clear();
            self.who_left = WHO;
        }
    }

    /// `page` is the `count`-th of its kind: kept as a sample while there is
    /// room, then in place of one when `count` is a power of two (the place by
    /// the power), so the samples of a long interval are not all its first.
    pub(super) fn keep_sample(samples: &mut Vec<u64>, count: u64, page: u64) {
        if samples.contains(&page) {
            return;
        }
        if samples.len() < SAMPLES {
            samples.push(page);
        } else if count.is_power_of_two() {
            samples[count.trailing_zeros() as usize & (SAMPLES - 1)] = page;
        }
    }

    /// The faults buffer of blocks, and what each block is.
    pub(super) struct ByProgram {
        pub(super) buffer: (ID3D12Resource, *mut u32, u64),
        /// By dispatch: the n-th of a program in a frame has its own block.
        dispatch: bool,
        keys: HashMap<(u64, u32), usize>,
        used: usize,
        nth: HashMap<u64, u32>,
        info: Vec<Info>,
    }

    impl ByProgram {
        pub(super) fn new(buffer: ID3D12Resource, data: *mut u32, gpu: u64, dispatch: bool) -> ByProgram {
            let mut info: Vec<Info> = (0..BLOCKS).map(|_| Info { who_left: WHO, ..Info::default() }).collect();
            info[0].program = "others".to_owned();
            ByProgram { buffer: (buffer, data, gpu), dispatch, keys: HashMap::new(), used: 1, nth: HashMap::new(), info }
        }
    }

    /// Pages held, and what became of them (the stale scan).
    #[derive(Default)]
    pub(super) struct Stale {
        /// The frame a page was last named by a list (or by a structure in
        /// upload memory).
        named: HashMap<u64, u64>,
        /// Pages written between a list's recording and its submission,
        /// since the last line.
        between: u64,
        /// The frame a list last had its pages asked at.
        recorded: u64,
    }

    /// Bytes the CPU can see of a dispatch, by where they are.
    type Segment = (String, Vec<u8>);

    impl Memory {
        /// A frame begins: programs are counted from the first again.
        pub(super) fn by_new_frame(&mut self) {
            if let Some(by) = &mut self.by {
                by.nth.clear();
            }
        }

        /// A dispatch is recorded: what it is is kept, and the address of its
        /// block comes back.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn by_note(
            &mut self,
            program: &str,
            builder: bool,
            builds: bool,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) -> Option<u64> {
            let frame = self.frame;
            let by = self.by.as_mut()?;
            let hash = u64::from_str_radix(program, 16).unwrap_or(0);
            let n = if by.dispatch {
                let count = by.nth.entry(hash).or_insert(0);
                *count += 1;
                *count - 1
            } else {
                0
            };
            let block = assign(&mut by.keys, &mut by.used, BLOCKS, (hash, n));
            let info = &mut by.info[block];
            if block != 0 && info.program.is_empty() {
                info.program = program.to_owned();
                info.n = n;
                info.builder = builder;
            }
            info.builds = builds;
            info.touched = frame + 1;
            info.dispatches += 1;
            info.threads = threads;
            info.views.clear();
            info.views.extend(addresses.iter().copied().take(SAMPLE));
            info.written.clear();
            info.written.extend(written.iter().copied().take(SAMPLE));
            info.constants.clear();
            info.constants.extend(constants.iter().copied().take(64));
            Some(by.buffer.2 + (block * MEMORY_FAULTS as usize * 4) as u64)
        }

        /// What the process says of `page` for [`classify`].
        fn facts(&self, page: u64) -> Facts {
            let kind = self.kind(page);
            let at = (page * PAGE) as usize;
            let known = |p: u64| self.pages.contains_key(&p) || self.copy_of(p).is_some();
            let start = page * PAGE;
            let (mut buffer, mut wrote, mut window, mut reserve) = (0, false, 0, 0);
            if kind == 1 || kind == 7 {
                if let Some((_, _, whole, copy)) = crate::shadow::overlap(start, PAGE) {
                    buffer = match (whole, copy.is_some()) {
                        (true, true) => 1,
                        (true, false) => 2,
                        (false, true) => 3,
                        (false, false) => 4,
                    };
                    wrote = copy.is_some_and(|c| c.written());
                }
                window = crate::shadow::window_peek(start, PAGE).map_or(0, |w| if w.written() { 2 } else { 1 });
            }
            if kind == 1 || kind == 7 {
                reserve = reservation_of(&RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()), start);
            }
            Facts {
                buffer,
                wrote,
                window,
                reserve,
                kind,
                readable: if kind == 1 { crate::texture::readable_count(page * PAGE, PAGE) } else { (0, 0) },
                watched: kind != 7 || crate::watch::writes(at, at + PAGE as usize, true).is_some(),
                sentinel: kind == 1 && [0x80000u64, 0x7FFFF].iter().any(|&d| page.checked_sub(d).is_some_and(known)),
                far: kind == 1 && (page.checked_sub(0x1_0000).is_some_and(known) || known(page + 0x1_0000)),
            }
        }

        /// The high parts the dispatch has about it, as `lost_high` takes
        /// them: of its views, its constants (a low dword and a high one),
        /// and the pages held.
        fn his(&self, info: &Info) -> Vec<u64> {
            let mut his: Vec<u64> = info.views.iter().map(|a| a >> 32).collect();
            for w in info.constants.windows(2) {
                if (1..=0x1F).contains(&w[1]) && w[0] >= 0x1_0000 {
                    his.push(u64::from(w[1]));
                }
            }
            his.extend(self.pages.keys().map(|p| p >> 16));
            his.retain(|&h| h > 0);
            his.sort_unstable();
            his.dedup();
            his.truncate(64);
            his
        }

        /// Whether `page` is one of the title's.
        fn real(&self, page: u64) -> bool {
            in_directory(page) && (self.copy_of(page).is_some() || crate::texture::committed((page * PAGE) as *const u8, PAGE as usize))
        }

        /// The bytes of the last dispatch of a block that the CPU can see:
        /// its constants, the upload memory of the views inside buffers, and
        /// the start of the others.
        fn segments(&self, info: &Info) -> Vec<Segment> {
            let mut out: Vec<Segment> = vec![("constants".to_owned(), info.constants.iter().flat_map(|c| c.to_le_bytes()).collect())];
            for &a in info.views.iter().filter(|&&a| a != 0).take(6) {
                let (label, from, len) = if crate::shadow::in_buffer(a, 1).is_some() {
                    let Some((from, len)) = crate::upload::block(a as usize) else { continue };
                    (format!("upload memory of view {a:#x}"), from as u64, len.min(SEARCH))
                } else {
                    (format!("view {a:#x}"), a, SEARCH)
                };
                let mut bytes = vec![0u8; len];
                for piece in (0..len).step_by(PAGE as usize) {
                    let n = (len - piece).min(PAGE as usize);
                    let at = from as usize + piece;
                    if crate::texture::committed(at as *const u8, n) {
                        crate::host::copy_mapped(bytes[piece..].as_mut_ptr(), at as *const u8, n, false);
                    }
                }
                out.push((label, bytes));
            }
            out
        }

        /// At the start of a frame: the blocks that were given lately are
        /// read and counted, and the pages other than 0 they hold come back.
        pub(super) fn take_blocks(&mut self) -> Vec<u64> {
            let Some(mut by) = self.by.take() else { return Vec::new() };
            let frame = self.frame;
            let mut out = Vec::new();
            for block in 0..by.used {
                // (A dispatch may run a few frames after it was recorded.)
                if by.info[block].touched == 0 || by.info[block].touched + 3 < frame + 1 {
                    continue;
                }
                // SAFETY: inside the buffer of `BLOCKS` blocks.
                let ptr = unsafe { by.buffer.1.add(block * MEMORY_FAULTS as usize) };
                let mut pages = read_block(ptr);
                if pages.is_empty() {
                    continue;
                }
                pages.sort_unstable();
                pages.dedup();
                let info = &mut by.info[block];
                let (mut his, mut segments): (Option<Vec<u64>>, Option<Vec<Segment>>) = (None, None);
                for &page in &pages {
                    let facts = self.facts(page);
                    let sub = classify(page, &facts, &info.written);
                    info.faults += 1;
                    info.subs[sub.index()] += 1;
                    self.stats.kinds[usize::from(info.builds)][facts.kind.min(8)] += 1;
                    keep_sample(&mut info.samples[sub.index()], info.subs[sub.index()], page);
                    if rest_gpu(sub, &facts) {
                        info.rest_gpu += 1;
                    }
                    if sub == Sub::Low && info.lost.len() < LOST {
                        let his = his.get_or_insert_with(|| self.his(info));
                        if let Some(full) = lost_high(page, his, |p| self.real(p)) {
                            info.lost.push(full);
                        }
                    }
                    if who() && info.who_left > 0 && matches!(
                            sub,
                            Sub::Low
                                | Sub::UnmappedBuffer
                                | Sub::UnmappedGpu
                                | Sub::UnmappedReserved
                                | Sub::UnmappedNowhere
                                | Sub::Partial
                                | Sub::Sentinel
                                | Sub::Far
                        ) {
                        info.who_left -= 1;
                        let segments = segments.get_or_insert_with(|| self.segments(info));
                        let bases: Vec<u64> = info.views.iter().map(|a| a / PAGE).collect();
                        let found = segments.iter().find_map(|(label, bytes)| find_sources(bytes, page, &bases).map(|(e, at)| (e, label, at)));
                        match found {
                            Some((enc, label, at)) => tracing::info!(
                                "bvh fault source: {} #{} page {:#x}: {enc:?} at {label}+{at:#x}",
                                info.program,
                                info.n,
                                page * PAGE
                            ),
                            None => tracing::info!("bvh fault source: {} #{} page {:#x}: not found", info.program, info.n, page * PAGE),
                        }
                    }
                    if page != 0 {
                        out.push(page);
                    }
                }
            }
            self.by = Some(by);
            out
        }

        /// Every ten seconds or so: the blocks with most faults, and the
        /// counts begin again.
        pub(super) fn by_report(&mut self) {
            let Some(mut by) = self.by.take() else { return };
            let mut order: Vec<usize> = (0..by.used).filter(|&b| by.info[b].faults > 0).collect();
            order.sort_by_key(|&b| std::cmp::Reverse(by.info[b].faults));
            for &b in order.iter().take(LINES) {
                let i = &by.info[b];
                let s = &i.subs;
                let n = |sub: Sub| s[sub.index()];
                let unmapped = n(Sub::UnmappedBuffer) + n(Sub::UnmappedGpu) + n(Sub::UnmappedReserved) + n(Sub::UnmappedNowhere);
                // The pages sampled of the kinds worth looking at, those that
                // have any.
                let mut pages = String::new();
                for (label, sub) in [
                    ("1a-b", Sub::UnmappedBuffer),
                    ("1a-g", Sub::UnmappedGpu),
                    ("1a-r", Sub::UnmappedReserved),
                    ("1a-n", Sub::UnmappedNowhere),
                    ("1c", Sub::Sentinel),
                    ("1d", Sub::Far),
                    ("7g", Sub::RestOverGpu),
                ] {
                    let sample = &i.samples[sub.index()];
                    if !sample.is_empty() {
                        let at: Vec<u64> = sample.iter().map(|p| p * PAGE).collect();
                        pages.push_str(&format!(" {label} {at:x?}"));
                    }
                }
                // Each view with what holds its page for shaders, and a star
                // where a copy the card wrote lies over it.
                let views: Vec<String> = i
                    .views
                    .iter()
                    .map(|&a| format!("{a:#x} {}{}", self.owner(a), if over_gpu(a, 1) { "*" } else { "" }))
                    .collect();
                tracing::info!(
                    "bvh faults by program: {} #{} {} {} dispatches {} threads {:?} faults {} | 0a {} 0b {} (lost hi {:x?}) 0c {} | 1a {} (b {} g {} r {} n {}) 1b {} 1c {} 1d {} | 7a {} 7b {} 7g {} | 9 {} | 2-6,8 {} | 7b-g {} | pages{} views [{}] written {:x?} constants {:x?}",
                    i.program,
                    i.n,
                    if i.builder { "builder" } else { "other" },
                    if i.builds { "builds" } else { "reads" },
                    i.dispatches,
                    i.threads,
                    i.faults,
                    n(Sub::Null),
                    n(Sub::Low),
                    i.lost.iter().map(|p| p * PAGE).collect::<Vec<_>>(),
                    n(Sub::Last),
                    unmapped,
                    n(Sub::UnmappedBuffer),
                    n(Sub::UnmappedGpu),
                    n(Sub::UnmappedReserved),
                    n(Sub::UnmappedNowhere),
                    n(Sub::Partial),
                    n(Sub::Sentinel),
                    n(Sub::Far),
                    n(Sub::Near),
                    n(Sub::Rest),
                    n(Sub::RestOverGpu),
                    n(Sub::Unwatched),
                    n(Sub::Other),
                    i.rest_gpu,
                    pages,
                    views.join(", "),
                    i.written,
                    &i.constants[..i.constants.len().min(16)]
                );
            }
            for i in &mut by.info {
                i.reset();
            }
            self.by = Some(by);
        }

        /// A list names the pages `[first, end)`.
        pub(super) fn note_named(&mut self, first: u64, end: u64) {
            if !stale_on() {
                return;
            }
            for page in first..end {
                if self.pages.contains_key(&page) {
                    self.stale.named.insert(page, self.frame);
                }
            }
        }

        /// Of the pages held: how many title memory wrote after they were
        /// taken, those a list named lately and those only a fault (or the
        /// sweep) brought, and the oldest look.
        pub(super) fn stale_scan(&mut self) {
            let mut pages: Vec<u64> = self.pages.keys().copied().collect();
            pages.sort_unstable();
            let frame = self.frame;
            let (mut stale, mut named, mut oldest) = (0u64, 0u64, 0u64);
            for (first, end) in runs(&pages) {
                let Some((_, wrote)) = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true) else { continue };
                for page in first..end {
                    let Some(held) = self.pages.get(&page) else { continue };
                    let Ok(i) = wrote.binary_search_by_key(&(page as usize), |w| w.0) else { continue };
                    if held.taken == 0 || wrote[i].1 <= held.taken {
                        continue;
                    }
                    stale += 1;
                    if self.stale.named.get(&page).is_some_and(|&f| frame.saturating_sub(f) <= 1) {
                        named += 1;
                    }
                    if held.looked != u64::MAX {
                        oldest = oldest.max(frame.saturating_sub(held.looked));
                    }
                }
            }
            let between = std::mem::take(&mut self.stale.between);
            tracing::info!(
                "bvh stale: held {}, written since taken {stale} (named {named}, by faults only {}, oldest {oldest} frames), written between record and submit {between}",
                pages.len(),
                stale - named
            );
        }

        /// A list that builds is recorded (once a frame): its pages are asked
        /// after, and again when it is submitted.
        pub(super) fn stale_record(&mut self, list: &HostList) {
            if !stale_on() || self.stale.recorded == self.frame + 1 {
                return;
            }
            self.stale.recorded = self.frame + 1;
            let mut pages: Vec<u64> = self.pages.keys().copied().collect();
            pages.sort_unstable();
            let marks: Vec<(u64, u64, u64)> = runs(&pages)
                .into_iter()
                .filter_map(|(first, end)| crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true).map(|(now, _)| (first, end, now)))
                .collect();
            if marks.is_empty() {
                return;
            }
            list.defer_host(move || {
                let mut written = 0u64;
                for &(first, end, now) in &marks {
                    if let Some((_, wrote)) = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true) {
                        written += wrote.iter().filter(|w| w.1 > now).count() as u64;
                    }
                }
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.stale.between += written;
                }
            });
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn facts(kind: usize) -> Facts {
            Facts { kind, readable: (0, 16), watched: true, sentinel: false, far: false, buffer: 0, wrote: false, window: 0, reserve: 0 }
        }

        #[test]
        fn faults_in_the_gpus_reservation_are_counted() {
            // 7b counts in the GPU's reservation alone.
            let gpu = Facts { reserve: 2, ..facts(1) };
            assert!(rest_gpu(Sub::Rest, &gpu));
            assert!(!rest_gpu(Sub::UnmappedGpu, &gpu));
            let other = Facts { reserve: 1, ..facts(7) };
            assert!(!rest_gpu(Sub::Rest, &other));
            assert!(!rest_gpu(Sub::Near, &gpu));
            assert!(!rest_gpu(Sub::UnmappedReserved, &gpu));
        }

        #[test]
        fn the_mode_is_read() {
            assert_eq!(mode_of(None), 0);
            assert_eq!(mode_of(Some("program")), 1);
            assert_eq!(mode_of(Some(" dispatch ")), 2);
            assert_eq!(mode_of(Some("other")), 0);
        }

        #[test]
        fn a_block_is_read_and_put_back_empty() {
            let mut block = vec![u32::MAX; MEMORY_FAULTS as usize];
            block[0] = 7;
            block[5] = 0;
            block[9] = 0x91fb;
            block[4095] = 0x1234;
            assert_eq!(read_block(block.as_mut_ptr()), vec![0, 0x91fb, 0x1234]);
            assert_eq!(block[0], 7);
            assert!(block[1..].iter().all(|&d| d == u32::MAX));
            assert!(read_block(block.as_mut_ptr()).is_empty());
        }

        #[test]
        fn pages_are_told_apart() {
            let none = &[];
            assert_eq!(classify(0, &facts(0), none), Sub::Null);
            assert_eq!(classify(0x91fb, &facts(0), none), Sub::Low);
            assert_eq!(classify(u64::from(MEMORY_PAGES) - 1, &facts(0), none), Sub::Last);
            // 1a by where it lies: a buffer (whole or in part, with a copy or
            // without), the GPU's reservation, another one, nowhere.
            assert_eq!(classify(0x2_0000, &facts(1), none), Sub::UnmappedNowhere);
            for buffer in [1, 3] {
                let f = Facts { buffer, reserve: 2, ..facts(1) };
                assert_eq!(classify(0x2_0000, &f, none), Sub::UnmappedBuffer);
            }
            for buffer in [0, 2, 4] {
                let f = Facts { buffer, reserve: 2, ..facts(1) };
                assert_eq!(classify(0x2_0000, &f, none), Sub::UnmappedGpu);
            }
            let reserved = Facts { reserve: 3, ..facts(1) };
            assert_eq!(classify(0x2_0000, &reserved, none), Sub::UnmappedReserved);
            let cpu = Facts { reserve: 1, ..facts(1) };
            assert_eq!(classify(0x2_0000, &cpu, none), Sub::UnmappedReserved);
            // A sentinel stays one wherever it lies.
            let sentinel_in_buffer = Facts { sentinel: true, buffer: 1, ..facts(1) };
            assert_eq!(classify(0x2_0000, &sentinel_in_buffer, none), Sub::Sentinel);
            // 7g: a copy the card wrote lies over it (a buffer's or a window).
            let wrote = Facts { wrote: true, buffer: 3, ..facts(7) };
            assert_eq!(classify(0x2_0000, &wrote, none), Sub::RestOverGpu);
            let window = Facts { window: 2, ..facts(7) };
            assert_eq!(classify(0x2_0000, &window, none), Sub::RestOverGpu);
            let window = Facts { window: 1, buffer: 4, ..facts(7) };
            assert_eq!(classify(0x2_0000, &window, none), Sub::Rest);
            let partial = Facts { readable: (3, 16), ..facts(1) };
            assert_eq!(classify(0x2_0000, &partial, none), Sub::Partial);
            let sentinel = Facts { sentinel: true, ..facts(1) };
            assert_eq!(classify(0x2_0000, &sentinel, none), Sub::Sentinel);
            let far = Facts { far: true, ..facts(1) };
            assert_eq!(classify(0x2_0000, &far, none), Sub::Far);
            assert_eq!(classify(0x2_0000, &facts(6), none), Sub::Other);
            assert_eq!(classify(0x2_0000, &facts(8), none), Sub::Other);
            let unwatched = Facts { watched: false, ..facts(7) };
            assert_eq!(classify(0x2_0000, &unwatched, none), Sub::Unwatched);
            // 4 to 64 MiB after a written view is 7a, the rest 7b.
            let view = 0x2_0000 * PAGE;
            assert_eq!(classify(0x2_0000 + 0x80, &facts(7), &[view]), Sub::Near);
            assert_eq!(classify(0x2_0000 + 0x10, &facts(7), &[view]), Sub::Rest);
            assert_eq!(classify(0x2_0000 + 0x1000, &facts(7), &[view]), Sub::Rest);
            assert_eq!(classify(0x2_0000 + 0x80, &facts(7), none), Sub::Rest);
        }

        #[test]
        fn a_lost_high_part_is_found() {
            let real = |p: u64| p == 0xd_91fb;
            assert_eq!(lost_high(0x91fb, &[1, 0xd, 0x2], real), Some(0xd_91fb));
            assert_eq!(lost_high(0x91fb, &[0, 1], real), None);
            assert_eq!(lost_high(0x91fb, &[], real), None);
        }

        #[test]
        fn blocks_are_given_in_turn_and_run_out() {
            let mut keys = HashMap::new();
            let mut used = 1;
            assert_eq!(assign(&mut keys, &mut used, 4, (7, 0)), 1);
            assert_eq!(assign(&mut keys, &mut used, 4, (8, 0)), 2);
            assert_eq!(assign(&mut keys, &mut used, 4, (7, 0)), 1);
            assert_eq!(assign(&mut keys, &mut used, 4, (7, 1)), 3);
            assert_eq!(assign(&mut keys, &mut used, 4, (9, 0)), 0);
            assert_eq!(assign(&mut keys, &mut used, 4, (7, 1)), 3);
            // More than 255 keys of the real buffer: the rest are block 0.
            let (mut keys, mut used) = (HashMap::new(), 1);
            let blocks: Vec<usize> = (0..300u64).map(|k| assign(&mut keys, &mut used, BLOCKS, (k, 0))).collect();
            assert_eq!(blocks[254], 255);
            assert!(blocks[255..].iter().all(|&b| b == 0));
            assert_eq!(used, BLOCKS);
        }

        fn bytes(dwords: &[u32]) -> Vec<u8> {
            dwords.iter().flat_map(|d| d.to_le_bytes()).collect()
        }

        #[test]
        fn a_source_is_found_by_its_encoding() {
            // The page 0xd91fb: address 0xd_91fb_0000.
            let page = 0xd_91fb;
            assert_eq!(find_sources(&bytes(&[1, 2, 0x91fb_0000, 0xd]), page, &[]), Some((Enc::Qword, 8)));
            // 0x91fb_0000 alone: the high part is lost.
            assert_eq!(find_sources(&bytes(&[1, 2, 0x91fb_0000, 0]), page, &[]), Some((Enc::LoOnly, 8)));
            // In units of 256 bytes.
            assert_eq!(find_sources(&bytes(&[5, 0x0091_fb00]), 0x91fb, &[]), Some((Enc::Units256, 4)));
            // A node pointer from the page of a view.
            // (0x0100_0000 * 8 is 0x800 pages.)
            let node = 0x0100_0000u32;
            assert_eq!(find_sources(&bytes(&[9, node]), 0x1_0000 + 0x800, &[0x1_0000]), Some((Enc::NodePtr, 4)));
            assert_eq!(find_sources(&bytes(&[9, node]), 0x1_0000 + 0x800, &[]), None);
            // The sentinel is found too (its low half is the page's, so as
            // that first).
            assert_eq!(find_sources(&bytes(&[u32::MAX]), 0x7FFFF, &[]), Some((Enc::LoOnly, 0)));
            assert_eq!(find_sources(&bytes(&[1, 2, 3]), page, &[]), None);
            // Page 0 is not looked for.
            assert_eq!(find_sources(&bytes(&[0, 0]), 0, &[]), None);
        }

        #[test]
        fn pages_make_runs() {
            assert!(runs(&[]).is_empty());
            assert_eq!(runs(&[3]), vec![(3, 4)]);
            assert_eq!(runs(&[3, 4, 5, 9, 10, 20]), vec![(3, 6), (9, 11), (20, 21)]);
        }

        #[test]
        fn samples_are_shared_out_over_an_interval() {
            let mut samples = Vec::new();
            // The first four of a kind are kept, a repeat is not.
            for (count, page) in (1..=4u64).zip([10u64, 11, 11, 12]) {
                keep_sample(&mut samples, count, page);
            }
            assert_eq!(samples, vec![10, 11, 12]);
            keep_sample(&mut samples, 4, 13);
            assert_eq!(samples, vec![10, 11, 12, 13]);
            // Full: only a power of two replaces one, the place by the power.
            keep_sample(&mut samples, 5, 20);
            assert_eq!(samples, vec![10, 11, 12, 13]);
            keep_sample(&mut samples, 8, 21);
            assert_eq!(samples, vec![10, 11, 12, 21]);
            keep_sample(&mut samples, 16, 22);
            assert_eq!(samples, vec![22, 11, 12, 21]);
            keep_sample(&mut samples, 32, 23);
            assert_eq!(samples, vec![22, 23, 12, 21]);
            // A page already there stays where it is.
            keep_sample(&mut samples, 64, 12);
            assert_eq!(samples, vec![22, 23, 12, 21]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        assert_eq!(merge(&title, &mut ours, true), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false), 0);
        // A dword of it.
        title[41] = 8;
        assert_eq!(merge(&title, &mut ours, false), 1);
        assert_eq!(ours, title);
    }

    #[test]
    fn put_takes_and_sends_only_changed_dwords() {
        let mut title = vec![5u8; PIECE];
        let mut ours = title.clone();
        assert!(put(0x1000, &title, &mut ours).is_empty());
        for i in [41, 42, 400, PIECE - 1] {
            title[i] = 9;
        }
        assert_eq!(put(0x1000, &title, &mut ours), [(40, 44), (400, 404), (PIECE - 4, PIECE)]);
        assert_eq!(ours, title);
        // A length that is not a multiple of 4: the last word is short.
        let title = [1u8, 2, 3, 4, 5, 6];
        let mut ours = [1u8, 2, 3, 4, 0, 0];
        assert_eq!(put(0x1000, &title, &mut ours), [(4, 6)]);
        assert_eq!(ours, title);
    }

    /// An arena that is its own CPU side (`VICTORY_BVH_ONE_COPY`): a refresh
    /// copies nothing over it, and what `put` changed is what goes up.
    #[test]
    fn an_arena_of_one_copy_sends_what_was_put() {
        let mut side = vec![5u8; PIECE];
        let data = side.as_mut_ptr();
        let arena = crate::shadow::Shadow::unbacked(data as u64, data, PIECE as u64, true);
        let mut title = vec![5u8; PIECE];
        title[100] = 1;
        title[PIECE - 2] = 1;
        let runs = put(data as usize, &title, &mut side);
        arena.card_changed_runs(runs.into_iter());
        assert_eq!(arena.update(data as usize, PIECE), 0, "a refresh copies nothing over it");
        assert_eq!(arena.card_dirty_now(), [(100, 104), (PIECE - 4, PIECE)]);
        assert_eq!(side, title);
    }

    #[test]
    fn limits_are_read_and_kept_in_range() {
        assert_eq!(parse_limit(None, 128, FAULTS_MOST), (128, true));
        assert_eq!(parse_limit(Some("256"), 128, FAULTS_MOST), (256, true));
        assert_eq!(parse_limit(Some(" 16384 "), 2048, FAULTS_ALL_MOST), (16384, true));
        // Out of range: brought in. Not a number: the default, and told.
        assert_eq!(parse_limit(Some("0"), 128, FAULTS_MOST), (1, true));
        assert_eq!(parse_limit(Some("99999999"), 128, FAULTS_MOST), (FAULTS_MOST, true));
        assert_eq!(parse_limit(Some("many"), 128, FAULTS_MOST), (128, false));
        assert_eq!(parse_limit(Some("-3"), 128, FAULTS_MOST), (128, false));
    }

    #[test]
    fn switches_turn_on_with_a_one() {
        assert!(!is_on(None));
        assert!(is_on(Some("1")));
        assert!(is_on(Some(" 1 ")));
        assert!(!is_on(Some("0")));
        assert!(!is_on(Some("yes")));
        assert!(!is_on(Some("")));
    }

    #[test]
    fn the_sweep_and_the_look_are_kept_in_range() {
        assert_eq!(parse_limit(None, SWEEP, SWEEP_MOST), (128, true));
        assert_eq!(parse_limit(Some("8"), SWEEP, SWEEP_MOST), (8, true));
        assert_eq!(parse_limit(Some("0"), SWEEP, SWEEP_MOST), (1, true));
        assert_eq!(parse_limit(Some("100000"), SWEEP, SWEEP_MOST), (4096, true));
        assert_eq!(parse_limit(Some("often"), SWEEP, SWEEP_MOST), (128, false));
        assert_eq!(parse_limit(Some("5000000"), LOOK_ALL, LOOK_ALL_MOST), (LOOK_ALL_MOST, true));
    }

    #[test]
    fn pages_are_grouped_in_runs() {
        assert!(page_runs(&[]).is_empty());
        assert_eq!(page_runs(&[7]), vec![(7, 8)]);
        assert_eq!(page_runs(&[3, 4, 5, 9, 10, 20]), vec![(3, 6), (9, 11), (20, 21)]);
    }

    #[test]
    fn the_limits_stop_pages() {
        assert!(within_limits(0, 0, 128, 2048));
        assert!(within_limits(127, 2047, 128, 2048));
        assert!(!within_limits(128, 0, 128, 2048));
        assert!(!within_limits(0, 2048, 128, 2048));
    }

    #[test]
    fn only_some_pages_are_in_the_directory() {
        assert!(!in_directory(0));
        assert!(!in_directory(0xFFFF));
        assert!(in_directory(0x1_0000));
        assert!(!in_directory(u64::from(MEMORY_PAGES) - 1));
        assert!(!in_directory(u64::from(MEMORY_PAGES)));
        assert!(!in_directory(u64::MAX));
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }

    #[test]
    fn the_refresh_key_changes_with_every_copy_numbered() {
        assert_eq!(refresh_key(10), usize::MAX - (6 << 33) - 10);
        assert_ne!(refresh_key(11), refresh_key(10));
    }

    #[test]
    fn a_reservation_is_told_by_its_protection() {
        let list = [(0x1_0000_0000u64, 0x4000_0000u64, 0x801u32), (0x2_0000_0000, 0x1000_0000, 0x4), (0x3_0000_0000, 0x1000, 0x1)];
        // Graphics bits and no CPU access (0x800 is PAGE_GRAPHICS_NOACCESS).
        assert_eq!(reservation_of(&list, 0x1_0000_0000), 2);
        assert_eq!(reservation_of(&list, 0x1_3fff_ffff), 2);
        // The CPU's.
        assert_eq!(reservation_of(&list, 0x2_0000_1000), 1);
        // Another.
        assert_eq!(reservation_of(&list, 0x3_0000_0800), 3);
        // Outside all (the end of one is not in it).
        assert_eq!(reservation_of(&list, 0x1_4000_0000), 0);
        assert_eq!(reservation_of(&list, 0x10), 0);
        assert_eq!(reservation_of(&[], 0x1_0000_0000), 0);
        // The latest that holds it stands.
        let again = [(0x1_0000_0000u64, 0x1000u64, 0x801u32), (0x1_0000_0000, 0x2000, 0x4)];
        assert_eq!(reservation_of(&again, 0x1_0000_0100), 1);
        // Graphics bits with no CPU access are the GPU's alone; with CPU
        // access, the CPU's.
        let graphics = [
            (0x1_0000_0000u64, 0x1000u64, 0x2001u32),
            (0x2_0000_0000, 0x1000, 0x804),
            (0x3_0000_0000, 0x1000, 0x2004),
            (0x4_0000_0000, 0x1000, 0x22004),
            (0x5_0000_0000, 0x1000, 0x2404),
        ];
        assert_eq!(reservation_of(&graphics, 0x1_0000_0000), 2);
        for base in [0x2_0000_0000u64, 0x3_0000_0000, 0x4_0000_0000, 0x5_0000_0000] {
            assert_eq!(reservation_of(&graphics, base), 1);
        }
    }

    const WINDOW: u64 = 0x12_3456_0000;

    /// The offset a directory entry holds for the page at `page_start` on a copy
    /// that begins at `first`: below zero when the copy begins inside the page
    /// (the entry keeps its low 32 bits; a shader adds the page's offset of the
    /// address, and the sum wraps to the right byte of the copy).
    fn page_offset(page_start: u64, first: u64) -> u64 {
        page_start.wrapping_sub(first)
    }

    #[test]
    fn a_size_slot_is_read_where_the_builder_stores() {
        // A window of a page, entry open, offset 0: the slot's own offset.
        assert_eq!(slot_source(5, WINDOW + 0x2a8, 8, (WINDOW, PAGE), 0), Some(0x2a8));
        assert_eq!(slot_source(5, WINDOW, 8, (WINDOW, PAGE), 0), Some(0));
        // The last 8 bytes of the page.
        assert_eq!(slot_source(5, WINDOW + PAGE - 8, 8, (WINDOW, PAGE), 0), Some(PAGE - 8));
    }

    #[test]
    fn a_copy_over_two_pages_is_not_taken() {
        assert_eq!(slot_source(5, WINDOW + PAGE - 4, 8, (WINDOW, 2 * PAGE), 0), None);
        assert_eq!(slot_source(5, WINDOW + PAGE - 8, 9, (WINDOW, 2 * PAGE), 0), None);
        // Nor one of no bytes, nor out of the copy.
        assert_eq!(slot_source(5, WINDOW, 0, (WINDOW, PAGE), 0), None);
        assert_eq!(slot_source(5, WINDOW + PAGE, 8, (WINDOW, PAGE), 0), None);
        assert_eq!(slot_source(5, WINDOW - 8, 8, (WINDOW, PAGE), 0), None);
    }

    #[test]
    fn a_closed_or_empty_entry_is_not_taken() {
        assert_eq!(slot_source(0, WINDOW + 8, 8, (WINDOW, PAGE), 0), None);
        assert_eq!(slot_source(5 | MEMORY_READ_ONLY, WINDOW + 8, 8, (WINDOW, PAGE), 0), None);
    }

    #[test]
    fn an_entry_that_disagrees_with_the_copy_is_not_taken() {
        // The entry would make a shader read 0x100 bytes further.
        assert_eq!(slot_source(5, WINDOW + 8, 8, (WINDOW, PAGE), 0x100), None);
        // Or the copy begins elsewhere than the entry says.
        assert_eq!(slot_source(5, WINDOW + 0x188, 8, (WINDOW + 0x100, PAGE), 0), None);
    }

    #[test]
    fn a_copy_that_begins_inside_the_page_is_read_at_its_wrapped_offset() {
        // The copy begins 0x100 into the page: the entry's offset wraps.
        let first = WINDOW + 0x100;
        let offset = page_offset(WINDOW, first) as u32;
        assert_eq!(offset, 0xFFFF_FF00);
        assert_eq!(slot_source(5, WINDOW + 0x180, 8, (first, PAGE), offset), Some(0x80));
        // The page's first bytes are before the copy.
        assert_eq!(slot_source(5, WINDOW + 0x80, 8, (first, PAGE), offset), None);
    }
}
