//! Live bytes of the PC memory Victory asks the driver for, by the place that
//! asked (measurement only).
//!
//! The memory map names the process's blocks of 32 and 64 MB by kind, and not
//! who made them. Each buffer of upload, write-back custom, read-back or
//! card-mapped memory that the host makes ([`crate::host::Host::upload_buffer`]
//! and the others) is entered here with the file and line of its caller
//! (`#[track_caller]`), and leaves when the driver destroys it: a COM object
//! given to the resource as private data is released with it, wherever the
//! owner drops it. The map minus this book is the driver's share and the
//! title's own. `VICTORY_LEDGER=0`: nothing is kept.

use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::Location;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Object;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// File, line and kind of what was made.
type Site = (&'static str, u32, &'static str);

/// Per site: live bytes and live objects.
type Book = HashMap<Site, [u64; 2]>;

static BOOK: Mutex<Option<Book>> = Mutex::new(None);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Only the memory line of diagnostics builds reads the book.
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_LEDGER").is_none_or(|v| v != "0"))
}

fn with<T>(f: impl FnOnce(&mut Book) -> T) -> T {
    f(BOOK.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Book::new))
}

/// `bytes` made (`more`) or gone at `site`.
fn apply(book: &mut Book, site: Site, bytes: u64, more: bool) {
    let entry = book.entry(site).or_default();
    if more {
        entry[0] += bytes;
        entry[1] += 1;
    } else {
        entry[0] = entry[0].saturating_sub(bytes);
        entry[1] = entry[1].saturating_sub(1);
    }
}

#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    site: Site,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            with(|b| apply(b, gone.site, gone.bytes, false));
        }
        left
    }
}

/// `object`, `bytes` of PC memory of `kind`, made by the caller: counted
/// until the object is destroyed.
#[track_caller]
pub(crate) fn watch(object: &impl Interface, bytes: u64, kind: &'static str) {
    if !on() {
        return;
    }
    let at = Location::caller();
    let site = (at.file(), at.line(), kind);
    let Ok(object) = object.cast::<ID3D12Object>() else { return };
    const KEY: GUID = GUID::from_u128(0x6b1f_4c0e_8a37_4d52_9e6c_3f0a_71b5_d284);
    let notice = Box::into_raw(Box::new(Notice { methods: &NOTICE.0, references: AtomicU32::new(1), site, bytes }));
    with(|b| apply(b, site, bytes, true));
    // SAFETY: a COM object of ours with one reference, which this drops (the
    // last release takes the bytes out again if the object did not keep it);
    // the object takes its own.
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        let _ = object.SetPrivateDataInterface(&KEY, &notice);
    }
}

/// `bytes` of PC memory of `kind` that the caller took and keeps for the
/// run (nothing frees it).
#[track_caller]
pub(crate) fn kept(bytes: u64, kind: &'static str) {
    if on() {
        let at = Location::caller();
        with(|b| apply(b, (at.file(), at.line(), kind), bytes, true));
    }
}

/// The book as text: the total and the sites that hold most, largest first.
fn text(book: &Book, most: usize) -> String {
    let mut sites: Vec<(&Site, &[u64; 2])> = book.iter().filter(|(_, v)| v[1] > 0).collect();
    sites.sort_by(|a, b| b.1[0].cmp(&a.1[0]).then(a.0.cmp(b.0)));
    let total: u64 = sites.iter().map(|(_, v)| v[0]).sum();
    // Per kind, so only the write-combined part can be taken off the map's groups.
    let mut kinds: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
    for ((_, _, kind), v) in &sites {
        *kinds.entry(*kind).or_default() += v[0];
    }
    let kinds: Vec<String> = kinds.iter().map(|(k, b)| format!("{k} {:.0} MB", *b as f64 / (1 << 20) as f64)).collect();
    let mut out = format!("{:.0} MB in {} sites ({})", total as f64 / (1 << 20) as f64, sites.len(), kinds.join(", "));
    for ((file, line, kind), [bytes, count]) in sites.into_iter().take(most) {
        let file = file.rsplit_once("src").map_or(*file, |(_, rest)| rest.trim_start_matches(['\\', '/']));
        out += &format!("; {:.1} MB in {count} at {file}:{line} ({kind})", *bytes as f64 / (1 << 20) as f64);
    }
    out
}

/// For the memory line: what is alive now, by site (the 16 largest).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn report() -> String {
    if !on() {
        return "off (VICTORY_LEDGER=0)".to_owned();
    }
    with(|b| text(b, 16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_are_added_and_taken_out_by_site() {
        let mut book = Book::new();
        let a = ("src/a.rs", 10, "upload");
        let b = ("src/b.rs", 20, "custom");
        apply(&mut book, a, 100 << 20, true);
        apply(&mut book, a, 28 << 20, true);
        apply(&mut book, b, 300 << 20, true);
        assert_eq!(book[&a], [128 << 20, 2]);
        apply(&mut book, a, 100 << 20, false);
        assert_eq!(book[&a], [28 << 20, 1]);
        // More than was there never underflows.
        apply(&mut book, a, 1 << 30, false);
        assert_eq!(book[&a], [0, 0]);
        let said = text(&book, 4);
        // Sites with nothing alive are left out, the rest largest first.
        assert_eq!(said, "300 MB in 1 sites (custom 300 MB); 300.0 MB in 1 at b.rs:20 (custom)");
    }

    #[test]
    fn the_largest_come_first_and_the_list_is_cut() {
        let mut book = Book::new();
        for (i, mb) in [5u64, 50, 20].into_iter().enumerate() {
            apply(&mut book, ("src\\x.rs", i as u32, "upload"), mb << 20, true);
        }
        let said = text(&book, 2);
        assert!(said.starts_with("75 MB in 3 sites (upload 75 MB); 50.0 MB in 1 at x.rs:1"), "{said}");
        assert!(said.contains("20.0 MB in 1 at x.rs:2") && !said.contains("x.rs:0"), "{said}");
    }
}
