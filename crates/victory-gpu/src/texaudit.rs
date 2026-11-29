//! An audit of the textures the title fills, to tell whether levels of a
//! host copy are left with bad contents (zeros, or old ones) while the title
//! memory they were detiled from has changed since
//! (`VICTORY_TEXTURE_AUDIT=<seconds>`; off).
//!
//! When a staging buffer is detiled with the audit on, the digest of each
//! level's bytes of title memory is kept with the texture's host copy (a
//! [`Record`]). A thread of its own looks, every `<seconds>`, at the host
//! copies in use and reads the same bytes again: a level whose digest
//! differs from the record's, in two passes running with the same record
//! (one at least [`MIN_AGE`] old), is stale, a change the write watch, the
//! guards and the hashes never took to an upload.
//! `VICTORY_TEXTURE_AUDIT_MB=<n>`: megabytes of title memory read a pass
//! (1024). `VICTORY_TEXTURE_AUDIT_FIX=1`: stale levels are made due again,
//! at most 64 textures a pass.
//!
//! shortcut: arrays and 3D textures, textures with levels on demand and
//! what the host itself wrote are not looked at.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::This;

/// What one range of a texture's title memory held when it was detiled.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LevelPrint {
    /// The title's level (the tail's levels are one entry, the first of them).
    pub(crate) level: u32,
    /// Whether this is the tail's block, which holds the smallest levels.
    pub(crate) tail: bool,
    /// Where its bytes are, from the texture's memory, and how many.
    pub(crate) start: u64,
    pub(crate) len: u64,
    /// [`crate::texture::digest`] of them.
    pub(crate) digest: u128,
    /// Whether they were all zero.
    pub(crate) zero: bool,
    /// When it was detiled (`crate::host::moment`).
    pub(crate) moment: u64,
}

/// What a texture's title memory held when it was last detiled.
pub(crate) type Record = Arc<[LevelPrint]>;

/// Tenths of a second a record must be old before its levels are compared:
/// the checks of a texture's memory come at 4, 12, 40, 120 and 400 frames,
/// and a level that differs before they have run is not stale yet.
const MIN_AGE: u64 = 200;

/// Seconds between passes (`VICTORY_TEXTURE_AUDIT`); 0: off.
fn period() -> u64 {
    static PERIOD: OnceLock<u64> = OnceLock::new();
    *PERIOD.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_AUDIT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Whether the audit is on.
pub(crate) fn on() -> bool {
    period() > 0
}

/// Megabytes of title memory read a pass (`VICTORY_TEXTURE_AUDIT_MB`).
fn megabytes() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_AUDIT_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1024)
            .max(1)
    })
}

/// Whether stale levels are made due again (`VICTORY_TEXTURE_AUDIT_FIX=1`).
fn fixing() -> bool {
    static FIX: OnceLock<bool> = OnceLock::new();
    *FIX.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_AUDIT_FIX").is_some_and(|v| v == "1"))
}

/// Whether host copies are looked at whether or not a list used them within
/// the last second (`VICTORY_TEXTURE_AUDIT_ALL=1`): the time of use is kept
/// only where a copy is asked for, and a texture sampled by index from a
/// slot already made is not asked again (a first run left out 30 000 of
/// 33 000 copies with a record that way).
pub(crate) fn all() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_AUDIT_ALL").is_some_and(|v| v == "1"))
}

/// The ranges of a texture's memory, as (level, start, bytes, tail), the way
/// `Staging::held_levels` tells levels apart: from the tail's block, which
/// holds the smallest levels together, up to level `first`, at most `read`
/// bytes in. Empty for a texture it cannot tell the levels of.
fn level_ranges(layout: &victory_formats::texture::Layout, first: u32, read: u64) -> Vec<(u32, u64, u64, bool)> {
    let mips = &layout.mips;
    if layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
        return Vec::new();
    }
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let mut ranges = Vec::new();
    if tail < mips.len() && (first as usize) < mips.len() {
        let len = layout.alignment.min(layout.slice_size).min(read);
        if len > 0 {
            ranges.push((tail as u32, 0, len, true));
        }
    }
    for level in (first as usize..tail).rev() {
        let start = mips[level].offset;
        let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
        let end = end.min(read);
        if end > start {
            ranges.push((level as u32, start, end - start, false));
        }
    }
    ranges
}

/// What `tiled` (a texture's title memory, from its start) holds of the
/// levels from `first` on.
pub(crate) fn record(layout: &victory_formats::texture::Layout, first: u32, tiled: &[u8]) -> Option<Record> {
    let ranges = level_ranges(layout, first, tiled.len() as u64);
    if ranges.is_empty() {
        return None;
    }
    let moment = crate::host::moment();
    Some(
        ranges
            .into_iter()
            .map(|(level, start, len, tail)| {
                let bytes = &tiled[start as usize..(start + len) as usize];
                LevelPrint {
                    level,
                    tail,
                    start,
                    len,
                    digest: crate::texture::digest(bytes).0,
                    zero: bytes.iter().all(|&b| b == 0),
                    moment,
                }
            })
            .collect::<Vec<_>>()
            .into(),
    )
}

/// The largest level a record holds (not the tail's block).
fn largest(record: &Record) -> Option<&LevelPrint> {
    record.iter().filter(|p| !p.tail).min_by_key(|p| p.level)
}

/// The longer side of a texture of `width` x `height` at `level`.
fn side(width: u32, height: u32, level: u32) -> u32 {
    let level = level.min(31);
    (width >> level).max(height >> level)
}

/// Tenths of a second since `moment` (`crate::host::moment`).
fn tenths_since(moment: u64) -> u64 {
    (crate::host::moment() & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff)
}

/// What the last pass found of a host copy: the record it compared with and
/// the entries of it that differed.
struct Seen {
    record: Record,
    stale: Vec<usize>,
}

/// The entries of `now` that differ for the second pass running against the
/// same record (`prev`: what the pass before found of this host copy).
fn persistent(prev: Option<&Seen>, record: &Record, now: &[usize]) -> Vec<usize> {
    match prev {
        Some(p) if Arc::ptr_eq(&p.record, record) => now.iter().copied().filter(|i| p.stale.contains(i)).collect(),
        _ => Vec::new(),
    }
}

/// The line the last pass made, for [`tick`] to say.
static LAST: Mutex<Option<String>> = Mutex::new(None);

/// Called with the periodic report: starts the audit's thread the first
/// time, and says what its last pass found.
pub(crate) fn tick() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let seconds = period();
        let spawned = std::thread::Builder::new().name("texture audit".into()).spawn(move || {
            let mut seen = HashMap::new();
            let mut cursor = (0u8, 0usize);
            loop {
                std::thread::sleep(std::time::Duration::from_secs(seconds));
                let line = pass(&mut seen, &mut cursor);
                *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(line);
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(?e, "texture audit thread not started");
        }
    });
    let line = LAST.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(line) = line {
        tracing::info!("{line}");
    }
}

/// One pass over the host copies in use, after the one the last pass ended
/// at (`cursor`: its group and address; textures whose largest level is over
/// 1024 a side first), until `VICTORY_TEXTURE_AUDIT_MB` megabytes have been
/// read.
fn pass(seen: &mut HashMap<(usize, u64), Seen>, cursor: &mut (u8, usize)) -> String {
    let (mut items, [idle, busy]) = crate::resource::audit_candidates();
    let group = |i: &crate::resource::AuditItem| {
        let big = largest(&i.record).is_some_and(|p| side(i.width, i.height, p.level) > 1024);
        (u8::from(!big), i.this)
    };
    items.sort_by_key(group);
    let budget = megabytes() << 20;
    let fix = fixing();
    let count = items.len();
    seen.retain({
        let keys: HashSet<(usize, u64)> = items.iter().map(|i| (i.this, i.serial)).collect();
        move |k, _| keys.contains(k)
    });
    let began = items.partition_point(|i| group(i) <= *cursor) % count.max(1);
    let (mut looked, mut spent) = (0usize, 0u64);
    let (mut young, mut unreadable) = (0usize, 0usize);
    let (mut textures, mut warned) = (0u64, 0u32);
    let (mut asked_placed, mut asked_object) = (0u64, 0u64);
    // Stale levels: the largest one held, of those on textures over 1024,
    // zeros when uploaded and not now, the smaller ones; those that now read
    // all zeros, those that held bytes and now hold others; through tables,
    // by index.
    let (mut main, mut big, mut zeros, mut smaller) = (0u64, 0u64, 0u64, 0u64);
    let (mut zeros_now, mut rewritten) = (0u64, 0u64);
    let (mut by_table, mut by_index) = (0u64, 0u64);
    // Of the textures stale twice: held by others or not, landed lately,
    // aliased, placed or object, and the state of their slots.
    let (mut held_n, mut not_held, mut landed_n, mut aliased_n) = (0u64, 0u64, 0u64, 0u64);
    let (mut placed_n, mut object_n) = (0u64, 0u64);
    let (mut slots_done, mut slots_recheck, mut slots_waiting, mut slots_none) = (0u64, 0u64, 0u64, 0u64);
    let mut buffer: Vec<u8> = Vec::new();
    while looked < count && spent < budget {
        let item = &items[(began + looked) % count];
        looked += 1;
        *cursor = group(item);
        if tenths_since(item.record[0].moment) < MIN_AGE {
            young += 1;
            continue;
        }
        let key = (item.this, item.serial);
        let mut now: Vec<(usize, bool)> = Vec::new();
        let mut readable = true;
        for (i, level) in item.record.iter().enumerate() {
            buffer.clear();
            buffer.resize(level.len as usize, 0);
            // Through the kernel: a page that is not there fails the read.
            let from = (item.memory + level.start as usize) as *const u8;
            if !crate::host::read(from, buffer.as_mut_ptr(), buffer.len()) {
                readable = false;
                break;
            }
            spent += level.len;
            if crate::texture::digest(&buffer).0 != level.digest {
                now.push((i, buffer.iter().all(|&b| b == 0)));
            }
        }
        if !readable {
            unreadable += 1;
            continue;
        }
        let differing: Vec<usize> = now.iter().map(|&(i, _)| i).collect();
        let both = persistent(seen.get(&key), &item.record, &differing);
        if differing.is_empty() {
            seen.remove(&key);
        } else {
            seen.insert(key, Seen { record: item.record.clone(), stale: differing });
        }
        if both.is_empty() {
            continue;
        }
        textures += 1;
        let staged = crate::texture::is_staged(item.this as This);
        let main_level = largest(&item.record).map(|p| p.level);
        // Measured now, during the pass. The audit's clone counts one: two is
        // what a copy nobody else holds shows.
        let held = Arc::strong_count(&item.copy) > 2 || crate::host::references(&item.copy.texture) > 1;
        let len = item.record.iter().map(|l| (l.start + l.len) as usize).max().unwrap_or(0);
        let landed = crate::watch::landed_lately(item.memory, len, 600);
        let aliases = crate::inplace::shown_elsewhere(item.memory & !0xffff, item.memory + len).len();
        let slots = crate::descriptor::with_view_heap(|h| h.texture_slots_state(item.memory as u64, (item.memory + len) as u64))
            .filter(|&(d, r, w)| d + r + w > 0);
        let slot_state = match slots {
            None => "none",
            Some((_, r, _)) if r > 0 => "recheck",
            Some((_, _, w)) if w > 0 => "waiting",
            Some(_) => "done",
        };
        if held {
            held_n += 1;
        } else {
            not_held += 1;
        }
        landed_n += u64::from(landed);
        aliased_n += u64::from(aliases > 0);
        if item.placed {
            placed_n += 1;
        } else {
            object_n += 1;
        }
        match slot_state {
            "recheck" => slots_recheck += 1,
            "waiting" => slots_waiting += 1,
            "done" => slots_done += 1,
            _ => slots_none += 1,
        }
        let mut fixable = Vec::new();
        for &i in &both {
            let level = &item.record[i];
            let zero_now = now.iter().any(|&(j, z)| j == i && z);
            let over = !level.tail && side(item.width, item.height, level.level) > 1024;
            if !level.tail && Some(level.level) == main_level {
                main += 1;
                if over {
                    big += 1;
                }
            } else {
                smaller += 1;
            }
            if zero_now {
                zeros_now += 1;
            } else {
                fixable.push(i);
                if level.zero {
                    zeros += 1;
                } else {
                    rewritten += 1;
                }
            }
            if staged {
                by_table += 1;
            } else {
                by_index += 1;
            }
            if warned < 20 {
                warned += 1;
                tracing::warn!(
                    "texture audit: texture {:#x}, {}x{} format {} {} levels, host copy from title level {}: level {}{} stale twice \
                     running ({} bytes at +{:#x}; zeros when detiled: {}, zeros now: {}), {:.1} s since detiled, {}; memory {:#x}, {}, {}, \
                     GPU copy lately: {}, aliases: {}, staged: {}, slots: {}",
                    item.this,
                    item.width,
                    item.height,
                    item.format,
                    item.mips,
                    item.copy.base,
                    level.level,
                    if level.tail { " (the tail's block)" } else { "" },
                    level.len,
                    level.start,
                    level.zero,
                    zero_now,
                    tenths_since(level.moment) as f64 / 10.0,
                    if staged { "read through a table" } else { "read by index" },
                    item.memory,
                    if item.placed { "placed view" } else { "object" },
                    if held { "held by others" } else { "not held" },
                    landed,
                    aliases,
                    staged,
                    slot_state
                );
            }
        }
        // (Levels that now read all zeros are not made due: that memory is
        // given up or another texture's.)
        if fix && !fixable.is_empty() && asked_placed + asked_object < 64 && crate::resource::audit_refill(item.this, item.serial)
        {
            if item.placed {
                asked_placed += 1;
                for &i in &fixable {
                    let level = &item.record[i];
                    crate::descriptor::host::remapped(item.memory + level.start as usize, level.len as usize);
                }
            } else {
                // The slots of an object view are not found by memory: only
                // the staging state went, and the next upload from a table
                // detiles anew.
                asked_object += 1;
            }
        }
    }
    format!(
        "texture audit: {} copies in use looked at ({} MB; {young} younger than {} s, {unreadable} not readable; {idle} with a record \
         left out as not used within a second, {busy} as locked), {} levels stale twice running in {textures} textures: largest \
         held level {main} (of them on textures over 1024: {big}), smaller levels {smaller}; zeros when detiled and not now: {zeros} \
         (the clean sign of H1), zeros now: {zeros_now}, bytes when detiled and other bytes now: {rewritten}; through tables \
         {by_table}, by index {by_index}; refill asked (VICTORY_TEXTURE_AUDIT_FIX) of placed views {asked_placed} (their slots made \
         due, not uploads done), of object views {asked_object} (nothing marks their slots); not covered: arrays and 3D textures, \
         levels on demand, what the host wrote; of those textures: held {held_n} / not held {not_held}; landed lately {landed_n}; \
         aliased {aliased_n}; placed {placed_n} / object {object_n}; slots done {slots_done} / recheck {slots_recheck} / none \
         {slots_none} (waiting {slots_waiting})",
        looked - young - unreadable,
        spent >> 20,
        MIN_AGE / 10,
        main + smaller
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 256x256 BC7, nine levels, 4 KiB blocks (as `resource`'s tests).
    fn layout() -> victory_formats::texture::Layout {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 9,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap()
    }

    #[test]
    fn level_ranges_are_in_order_and_cover_the_memory_read() {
        let layout = layout();
        for first in [0, 2] {
            let read = layout.bytes_from(first);
            let ranges = level_ranges(&layout, first, read);
            assert!(!ranges.is_empty());
            assert_eq!(ranges[0].1, 0);
            for pair in ranges.windows(2) {
                assert_eq!(pair[0].1 + pair[0].2, pair[1].1, "first {first}: {ranges:?}");
            }
            let last = ranges[ranges.len() - 1];
            assert_eq!(last.1 + last.2, read, "first {first}: {ranges:?}");
        }
    }

    #[test]
    fn a_record_tells_zeros_and_which_level_changed() {
        let layout = layout();
        let first = 2;
        let len = layout.bytes_from(first) as usize;
        let mut memory = vec![0u8; len];
        let before = record(&layout, first, &memory).unwrap();
        assert!(before.iter().all(|p| p.zero));
        let ranges = level_ranges(&layout, first, len as u64);
        let (_, start, _, _) = ranges[ranges.len() - 1];
        memory[start as usize] = 1;
        let after = record(&layout, first, &memory).unwrap();
        assert_eq!(before.len(), after.len());
        for (a, b) in before.iter().zip(after.iter()) {
            if a.start == start {
                assert!(a.digest != b.digest && !b.zero);
            } else {
                assert!(a.digest == b.digest && b.zero);
            }
        }
    }

    #[test]
    fn a_difference_counts_only_if_it_lasts_two_passes_with_one_record() {
        let print = |level| LevelPrint { level, tail: false, start: 0, len: 1, digest: 0, zero: false, moment: 0 };
        let record: Record = Arc::from(vec![print(0), print(1)]);
        assert!(persistent(None, &record, &[0]).is_empty());
        let seen = Seen { record: record.clone(), stale: vec![0] };
        assert_eq!(persistent(Some(&seen), &record, &[0, 1]), vec![0]);
        assert!(persistent(Some(&seen), &record, &[1]).is_empty());
        let another: Record = Arc::from(vec![print(0), print(1)]);
        assert!(persistent(Some(&seen), &another, &[0]).is_empty());
    }

    #[test]
    fn the_largest_level_is_not_the_tail_and_sides_are_of_the_level() {
        let print = |level, tail| LevelPrint { level, tail, start: 0, len: 1, digest: 0, zero: false, moment: 0 };
        let record: Record = Arc::from(vec![print(5, true), print(4, false), print(2, false)]);
        assert_eq!(largest(&record).map(|p| p.level), Some(2));
        assert_eq!(side(4096, 2048, 2), 1024);
        assert_eq!(side(4096, 2048, 1), 2048);
    }
}
