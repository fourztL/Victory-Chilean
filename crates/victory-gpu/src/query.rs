//! Query heaps. A heap remembers its description and, for occlusion queries
//! (`VICTORY_OCCLUSION_QUERIES`, `crate::list::occlusion_on`), a host heap of
//! the same size and the state of each index ([`Slots`]): which queries ran
//! and were sent, so that a resolve answers only with results that exist.
//! Every other query is answered by the list that resolves it.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUERY_HEAP, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

/// Numbers for the Begin of a query, never repeated (0: none).
static GEN: AtomicU64 = AtomicU64::new(1);

/// What one index of a heap went through, by Begin number.
#[derive(Default, Clone, Copy)]
struct Slot {
    /// The last Begin.
    begun: u64,
    /// The Begin whose list was submitted after its End.
    ok: u64,
    /// The Begin that was cut short (no result to give).
    lost: u64,
}

/// What a resolve may give for one index.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Answer {
    Real,
    /// Never begun.
    Never,
    /// Begun, but ended in a way that gives no result.
    Lost,
    /// Begun (or begun again) and not sent yet.
    NotSent,
}

/// The state of a heap's indexes, shared by the heap and the lists that
/// record into it.
pub(crate) struct Slots(Mutex<Vec<Slot>>);

impl Slots {
    pub(crate) fn new(count: u32) -> Self {
        Self(Mutex::new(vec![Slot::default(); count as usize]))
    }

    fn with<R>(&self, f: impl FnOnce(&mut [Slot]) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A Begin of `i`: its number (0 for an index out of range).
    pub(crate) fn begin(&self, i: u32) -> u64 {
        self.with(|v| match v.get_mut(i as usize) {
            Some(slot) => {
                slot.begun = GEN.fetch_add(1, Ordering::Relaxed);
                slot.begun
            }
            None => 0,
        })
    }

    /// The Begin `g` of `i` ended in a way that gives no result.
    pub(crate) fn lose(&self, i: u32, g: u64) {
        self.with(|v| {
            if let Some(slot) = v.get_mut(i as usize) {
                slot.lost = g;
            }
        });
    }

    /// The list that ended Begin `g` of `i` was submitted.
    pub(crate) fn sent(&self, i: u32, g: u64) {
        self.with(|v| {
            if let Some(slot) = v.get_mut(i as usize).filter(|s| s.begun == g) {
                slot.ok = g;
            }
        });
    }

    pub(crate) fn answer(&self, i: u32) -> Answer {
        self.with(|v| answer_of(v, i as usize))
    }

    /// The stretches of `first..first + count` that are [`Answer::Real`],
    /// as (offset from `first`, length).
    pub(crate) fn real_runs(&self, first: u32, count: u32) -> Vec<(u32, u32)> {
        self.with(|v| {
            let mut runs: Vec<(u32, u32)> = Vec::new();
            // (Past the heap's end nothing is real: no need to look.)
            for k in 0..count.min(v.len() as u32) {
                let real = (first as usize)
                    .checked_add(k as usize)
                    .is_some_and(|i| answer_of(v, i) == Answer::Real);
                if !real {
                    continue;
                }
                match runs.last_mut() {
                    Some((at, len)) if *at + *len == k => *len += 1,
                    _ => runs.push((k, 1)),
                }
            }
            runs
        })
    }
}

fn answer_of(v: &[Slot], i: usize) -> Answer {
    match v.get(i) {
        Some(s) if s.begun != 0 && s.ok == s.begun => Answer::Real,
        Some(s) if s.begun != 0 && s.lost == s.begun => Answer::Lost,
        Some(s) if s.begun != 0 => Answer::NotSent,
        _ => Answer::Never,
    }
}

/// The occlusion query a title list has open on the host list: only one at a
/// time (`crate::list`), and what it needs to be ended wherever the list is.
#[cfg(windows)]
pub(crate) struct Open {
    /// The title's heap (identity), the index and the Begin's number.
    pub(crate) heap: usize,
    pub(crate) index: u32,
    pub(crate) g: u64,
    /// The list's dropped draws when it began ([`crate::draw::State`]).
    pub(crate) dropped: u64,
    pub(crate) host: windows::Win32::Graphics::Direct3D12::ID3D12QueryHeap,
    pub(crate) slots: Arc<Slots>,
}

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x0d9658ae,
        0xed45,
        0x469e,
        [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Desc {
    kind: u32,
    count: u32,
    nodes: u32,
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: Desc,
    /// Only for occlusion heaps.
    slots: Option<Arc<Slots>>,
    /// The host heap of an occlusion heap, made when first needed (None:
    /// the host has none).
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<windows::Win32::Graphics::Direct3D12::ID3D12QueryHeap>>,
}

/// The host heap, size and slots behind title heap `this`, if it is an
/// occlusion heap and the host has one.
#[cfg(windows)]
pub(crate) fn occlusion<'a>(
    this: This,
) -> Option<(&'a windows::Win32::Graphics::Direct3D12::ID3D12QueryHeap, u32, &'a Arc<Slots>)> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our query heaps, alive for its call.
    let heap = unsafe { &*this.cast::<Heap>() };
    if heap.desc.kind != 0 {
        return None;
    }
    let slots = heap.slots.as_ref()?;
    let host = heap
        .host
        .get_or_init(|| crate::host::host()?.occlusion_heap(heap.desc.count))
        .as_ref()?;
    Some((host, heap.desc.count, slots))
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    desc: *const Desc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "query heap");
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        slots: (desc.kind == 0).then(|| Arc::new(Slots::new(desc.count))),
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
    });
    object::hand_out(QUERY_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUERY_HEAP,
        iid,
        object::is(iid, &HEAP_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<QUERY_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK, slot};

    #[test]
    fn a_begun_and_sent_query_is_real() {
        let slots = Slots::new(4);
        let g = slots.begin(1);
        assert_eq!(slots.answer(1), Answer::NotSent);
        slots.sent(1, g);
        assert_eq!(slots.answer(1), Answer::Real);
    }

    #[test]
    fn a_begun_query_not_sent_is_not_real() {
        let slots = Slots::new(4);
        slots.begin(0);
        assert_eq!(slots.answer(0), Answer::NotSent);
        assert_eq!(slots.answer(2), Answer::Never);
    }

    #[test]
    fn a_reopened_query_waits_for_its_own_send() {
        let slots = Slots::new(4);
        let first = slots.begin(3);
        slots.sent(3, first);
        let second = slots.begin(3);
        assert_ne!(first, second);
        assert_eq!(slots.answer(3), Answer::NotSent);
        // The old Begin's list being sent now changes nothing.
        slots.sent(3, first);
        assert_eq!(slots.answer(3), Answer::NotSent);
        slots.sent(3, second);
        assert_eq!(slots.answer(3), Answer::Real);
    }

    #[test]
    fn a_lost_query_says_so() {
        let slots = Slots::new(4);
        let g = slots.begin(2);
        slots.lose(2, g);
        assert_eq!(slots.answer(2), Answer::Lost);
        // Begun again, the loss is of the old one.
        slots.begin(2);
        assert_eq!(slots.answer(2), Answer::NotSent);
    }

    #[test]
    fn real_runs_join_neighbours() {
        let slots = Slots::new(5);
        for i in [0, 1, 4] {
            let g = slots.begin(i);
            slots.sent(i, g);
        }
        let g = slots.begin(2);
        slots.lose(2, g);
        slots.begin(3);
        assert_eq!(slots.real_runs(0, 5), vec![(0, 2), (4, 1)]);
        assert_eq!(slots.real_runs(1, 4), vec![(0, 1), (3, 1)]);
        assert!(slots.real_runs(2, 2).is_empty());
    }

    #[test]
    fn indexes_out_of_range_do_nothing() {
        let slots = Slots::new(2);
        assert_eq!(slots.begin(2), 0);
        slots.lose(9, 1);
        slots.sent(u32::MAX, 1);
        assert_eq!(slots.answer(2), Answer::Never);
        assert_eq!(slots.answer(u32::MAX), Answer::Never);
        assert!(slots.real_runs(u32::MAX, 3).is_empty());
        assert!(slots.real_runs(1, u32::MAX).is_empty());
    }

    #[test]
    fn null_descriptions_are_rejected() {
        let mut heap = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), std::ptr::null(), &HEAP_IIDS[0], &mut heap),
            E_INVALIDARG
        );
        assert!(heap.is_null());
        // The description is checked first: a probe with no room for the
        // heap fails on it rather than answering S_FALSE.
        assert_eq!(
            create(
                std::ptr::null(),
                std::ptr::null(),
                &HEAP_IIDS[0],
                std::ptr::null_mut()
            ),
            E_INVALIDARG
        );
    }

    #[test]
    fn creation_without_an_out_pointer_only_probes() {
        let desc = Desc {
            kind: 1, // timestamps
            count: 64,
            nodes: 0,
        };
        // A known interface with no out pointer asks whether creation would
        // succeed; the heap is dropped instead of handed out.
        assert_eq!(
            create(std::ptr::null(), &desc, &HEAP_IIDS[0], std::ptr::null_mut()),
            S_FALSE
        );
        // A null interface id is tolerated: no interface, no heap.
        let mut heap = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), &desc, std::ptr::null(), &mut heap),
            E_NOINTERFACE
        );
        assert!(heap.is_null());
    }

    #[test]
    fn heaps_answer_their_interfaces_and_count_references() {
        let desc = Desc {
            kind: 0, // occlusion
            count: 8,
            nodes: 0,
        };
        let null = std::ptr::null();
        let mut heap = null;
        assert_eq!(create(null, &desc, &HEAP_IIDS[0], &mut heap), S_OK);
        assert!(!heap.is_null());
        let query = slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(heap, 0x0);
        // Every interface the heap answers to hands out the same object.
        for iid in &HEAP_IIDS {
            let mut out = null;
            assert_eq!(query(heap, iid, &mut out), S_OK);
            assert_eq!(out as usize, heap as usize);
        }
        // An unknown interface writes null behind and reports it missing.
        let unknown = [0u8; 16];
        let mut out = heap;
        assert_eq!(query(heap, &unknown, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // A null interface id is tolerated rather than matched.
        let mut out = heap;
        assert_eq!(query(heap, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // No room for the answer is a pointer error.
        assert_eq!(query(heap, &unknown, std::ptr::null_mut()), E_POINTER);
        // References: one from creation, four from the queries, one added;
        // each release hands back what is left, the last frees the heap.
        assert_eq!(slot::<extern "system" fn(This) -> u32>(heap, 0x8)(heap), 6);
        let release = slot::<extern "system" fn(This) -> u32>(heap, 0x10);
        for left in [5, 4, 3, 2, 1, 0] {
            assert_eq!(release(heap), left);
        }
    }
}
