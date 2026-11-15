// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Host memory a device shows the guest while it runs: a virtio shared memory
//! region (VIRTIO 1.3, section 2.10), such as a GPU's host-visible one.
//!
//! A window is a range of guest physical addresses outside RAM. A device maps
//! pieces of host memory into it at offsets the driver chooses, and unmaps
//! them again. Only the guest's CPUs reach a window; devices' DMA does not
//! (`GuestMemory::host_range` never resolves into one), so host memory shown
//! here is never in a device's hands when it goes.
//!
//! The CPU backend makes the mappings real (`WindowBackend`): the translator
//! looks a window page up when its TLB misses and drops its TLBs when a
//! mapping goes; a hypervisor maps each piece into the VM. Unmapping is not
//! over when `unmap` returns, since a CPU may still hold the old translation
//! until it next leaves guest code. `Unmapped::settled` says when none can,
//! and only then may the host memory be freed. Nothing here waits for the
//! CPUs, so a device thread that a CPU waits on (during a reset, say) cannot
//! deadlock with them.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::{Error, Result};

/// The unit of a window: offsets and mappings start on it. The guest's
/// smallest page, so a 4 KiB guest can map at any of its pages.
pub const PAGE: u64 = 4096;

/// What a CPU backend does to make a window's mappings visible to the guest.
pub trait WindowBackend: Send + Sync {
    /// `len` bytes at `host` now appear at guest physical `gpa`, which is
    /// page-aligned; `len` need not be a whole number of pages.
    ///
    /// The caller keeps the memory valid until an `unmap` of it and a `fence`
    /// after that have settled.
    fn map(&self, gpa: u64, host: *mut u8, len: u64) -> Result<()>;
    /// What `map` put at `gpa` goes.
    fn unmap(&self, gpa: u64, len: u64);
    /// Asks every CPU to drop the translations of what was unmapped so far.
    /// Returns a ticket for `settled`.
    fn fence(&self) -> u64;
    /// No CPU can still reach anything unmapped before the `fence` that
    /// returned `ticket`.
    fn settled(&self, ticket: u64) -> bool;
}

#[derive(Clone, Copy)]
struct Map {
    host: *mut u8,
    len: u64,
}

#[derive(Default)]
struct State {
    /// By offset into the window.
    maps: BTreeMap<u64, Map>,
    backend: Option<Arc<dyn WindowBackend>>,
}

impl State {
    /// The mapping that holds `offset`, and its own offset.
    fn find(&self, offset: u64) -> Option<(u64, Map)> {
        let (&at, &map) = self.maps.range(..=offset).next_back()?;
        (offset - at < map.len).then_some((at, map))
    }
}

pub struct HostWindow {
    base: u64,
    len: u64,
    state: Mutex<State>,
}

// SAFETY: the host pointers are only handed out, never dereferenced here, and
// the table is behind the lock.
unsafe impl Send for HostWindow {}
// SAFETY: as for Send.
unsafe impl Sync for HostWindow {}

/// An unmapping in progress: the host memory it showed may be freed once it
/// has settled.
pub struct Unmapped {
    backend: Option<Arc<dyn WindowBackend>>,
    ticket: u64,
}

impl Unmapped {
    /// No CPU can still reach the memory.
    pub fn settled(&self) -> bool {
        self.backend.as_ref().is_none_or(|b| b.settled(self.ticket))
    }

    /// Already settled: nothing was mapped, or no backend ran.
    pub fn done() -> Self {
        Unmapped {
            backend: None,
            ticket: 0,
        }
    }
}

impl HostWindow {
    /// A window of `len` bytes at guest physical `base`, both page-aligned.
    pub fn new(base: u64, len: u64) -> Result<Arc<Self>> {
        if base % PAGE != 0 || len % PAGE != 0 || len == 0 || base.checked_add(len).is_none() {
            return Err(Error::InvalidArgument(format!(
                "a window of {len:#x} bytes at {base:#x}"
            )));
        }
        Ok(Arc::new(HostWindow {
            base,
            len,
            state: Mutex::new(State::default()),
        }))
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether guest physical `addr` lies in the window.
    pub fn contains(&self, addr: u64) -> bool {
        addr.wrapping_sub(self.base) < self.len
    }

    /// Shows `len` bytes at `host` at `offset` into the window. The offset is
    /// page-aligned and the pages it covers must be free.
    ///
    /// # Safety
    ///
    /// The memory stays valid for reads and writes until the `Unmapped` that
    /// unmapping it returns has settled, or until the window is dropped with
    /// no CPU running.
    pub unsafe fn map(&self, offset: u64, host: *mut u8, len: u64) -> Result<()> {
        let pages = len.div_ceil(PAGE) * PAGE;
        if offset % PAGE != 0
            || len == 0
            || host.is_null()
            || offset.checked_add(pages).is_none_or(|end| end > self.len)
        {
            return Err(Error::InvalidArgument(format!(
                "{len:#x} bytes at {offset:#x} in a window of {:#x}",
                self.len
            )));
        }
        let mut state = self.state.lock().unwrap();
        let before = state.maps.range(..offset).next_back();
        let overlaps_before =
            before.is_some_and(|(&at, m)| at + m.len.div_ceil(PAGE) * PAGE > offset);
        let overlaps_after = state.maps.range(offset..offset + pages).next().is_some();
        if overlaps_before || overlaps_after {
            return Err(Error::InvalidArgument(format!(
                "{len:#x} bytes at {offset:#x} overlap a mapping"
            )));
        }
        if let Some(backend) = &state.backend {
            backend.map(self.base + offset, host, len)?;
        }
        state.maps.insert(offset, Map { host, len });
        Ok(())
    }

    /// Unmaps what `map` put at `offset`.
    pub fn unmap(&self, offset: u64) -> Result<Unmapped> {
        let mut state = self.state.lock().unwrap();
        let map = state
            .maps
            .remove(&offset)
            .ok_or_else(|| Error::InvalidArgument(format!("nothing is mapped at {offset:#x}")))?;
        Ok(match &state.backend {
            Some(backend) => {
                backend.unmap(self.base + offset, map.len);
                Unmapped {
                    ticket: backend.fence(),
                    backend: Some(backend.clone()),
                }
            }
            None => Unmapped::done(),
        })
    }

    /// Unmaps everything.
    pub fn clear(&self) -> Unmapped {
        let mut state = self.state.lock().unwrap();
        let maps = std::mem::take(&mut state.maps);
        match &state.backend {
            Some(backend) if !maps.is_empty() => {
                for (offset, map) in maps {
                    backend.unmap(self.base + offset, map.len);
                }
                Unmapped {
                    ticket: backend.fence(),
                    backend: Some(backend.clone()),
                }
            }
            _ => Unmapped::done(),
        }
    }

    /// How many mappings there are.
    pub fn mappings(&self) -> usize {
        self.state.lock().unwrap().maps.len()
    }

    /// The host address of `len` bytes at guest physical `addr`, if they lie
    /// in one mapping. For the CPUs: valid until an unmap of it has settled.
    pub fn host(&self, addr: u64, len: u64) -> Option<*mut u8> {
        if !self.contains(addr) {
            return None;
        }
        let offset = addr - self.base;
        let state = self.state.lock().unwrap();
        let (at, map) = state.find(offset)?;
        let inner = offset - at;
        if inner.checked_add(len)? > map.len {
            return None;
        }
        // SAFETY: inside the mapping, which `map`'s caller keeps valid.
        Some(unsafe { map.host.add(inner as usize) })
    }

    /// The CPU backend that makes the mappings visible, from when its CPUs
    /// start; it gets every mapping there is.
    pub fn attach(&self, backend: Arc<dyn WindowBackend>) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        for (&offset, map) in &state.maps {
            backend.map(self.base + offset, map.host, map.len)?;
        }
        state.backend = Some(backend);
        Ok(())
    }

    /// Takes the backend away once its CPUs have stopped, undoing its
    /// mappings; the window's own stay, for the next backend.
    pub fn detach(&self) {
        let mut state = self.state.lock().unwrap();
        if let Some(backend) = state.backend.take() {
            for (&offset, map) in &state.maps {
                backend.unmap(self.base + offset, map.len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A backend that records what it is told, and settles when told to.
    #[derive(Default)]
    struct Recorder {
        log: Mutex<Vec<String>>,
        fences: AtomicU64,
        settled_up_to: AtomicU64,
    }

    impl WindowBackend for Recorder {
        fn map(&self, gpa: u64, _host: *mut u8, len: u64) -> Result<()> {
            self.log
                .lock()
                .unwrap()
                .push(format!("map {gpa:#x} {len:#x}"));
            Ok(())
        }
        fn unmap(&self, gpa: u64, len: u64) {
            self.log
                .lock()
                .unwrap()
                .push(format!("unmap {gpa:#x} {len:#x}"));
        }
        fn fence(&self) -> u64 {
            self.fences.fetch_add(1, Ordering::SeqCst) + 1
        }
        fn settled(&self, ticket: u64) -> bool {
            self.settled_up_to.load(Ordering::SeqCst) >= ticket
        }
    }

    const BASE: u64 = 0xe_0000_0000;

    #[test]
    fn maps_and_looks_up() {
        let w = HostWindow::new(BASE, 1 << 20).unwrap();
        let mut a = vec![0u8; 0x2000];
        let mut b = vec![0u8; 0x1800];
        // SAFETY: the vectors outlive the window.
        unsafe {
            w.map(0x1000, a.as_mut_ptr(), 0x2000).unwrap();
            w.map(0x3000, b.as_mut_ptr(), 0x1800).unwrap();
        }
        assert_eq!(w.host(BASE + 0x1000, 8), Some(a.as_mut_ptr()));
        assert_eq!(w.host(BASE + 0x2ff8, 8), Some(a[0x1ff8..].as_mut_ptr()));
        assert_eq!(w.host(BASE + 0x2ffc, 8), None, "crosses out of a mapping");
        assert_eq!(w.host(BASE + 0x47fc, 4), Some(b[0x17fc..].as_mut_ptr()));
        assert_eq!(w.host(BASE + 0x4800, 1), None, "past a partial page");
        assert_eq!(w.host(BASE, 1), None, "unmapped");
        assert_eq!(w.host(BASE - 1, 1), None, "outside");
        assert_eq!(w.mappings(), 2);
    }

    #[test]
    fn refuses_bad_mappings() {
        let w = HostWindow::new(BASE, 0x10000).unwrap();
        let mut a = vec![0u8; 0x10000];
        let p = a.as_mut_ptr();
        // SAFETY: the vector outlives the window.
        unsafe {
            assert!(w.map(0x800, p, 0x1000).is_err(), "unaligned");
            assert!(w.map(0, p, 0).is_err(), "empty");
            assert!(w.map(0xf000, p, 0x2000).is_err(), "past the end");
            assert!(w.map(!0xfff, p, 0x1000).is_err(), "wraps");
            assert!(w.map(0, std::ptr::null_mut(), 0x1000).is_err(), "null");
            w.map(0x2000, p, 0x1001).unwrap();
            assert!(
                w.map(0x3000, p, 0x1000).is_err(),
                "the partial page is taken"
            );
            assert!(w.map(0x1000, p, 0x2000).is_err(), "overlaps from below");
            assert!(w.map(0x2000, p, 0x1000).is_err(), "the same place");
            w.map(0x1000, p, 0x1000).unwrap();
            w.map(0x4000, p, 0x1000).unwrap();
        }
        assert!(w.unmap(0x5000).is_err(), "never mapped");
        assert!(w.unmap(0x2000).unwrap().settled(), "no backend: at once");
        assert!(w.unmap(0x2000).is_err(), "already unmapped");
        assert!(HostWindow::new(0x800, 0x1000).is_err());
        assert!(HostWindow::new(0x1000, 0).is_err());
    }

    #[test]
    fn a_backend_sees_every_mapping_and_unmapping_settles_when_it_says() {
        let w = HostWindow::new(BASE, 0x10000).unwrap();
        let mut a = vec![0u8; 0x4000];
        // SAFETY: the vector outlives the window.
        unsafe { w.map(0x1000, a.as_mut_ptr(), 0x1000).unwrap() };
        let backend = Arc::new(Recorder::default());
        w.attach(backend.clone()).unwrap();
        // SAFETY: as above.
        unsafe { w.map(0x2000, a.as_mut_ptr(), 0x2000).unwrap() };
        let gone = w.unmap(0x1000).unwrap();
        assert!(!gone.settled(), "the CPUs have not caught up");
        assert_eq!(
            w.host(BASE + 0x1000, 1),
            None,
            "gone from the table at once"
        );
        backend.settled_up_to.store(1, Ordering::SeqCst);
        assert!(gone.settled());
        let all = w.clear();
        assert!(!all.settled());
        backend.settled_up_to.store(2, Ordering::SeqCst);
        assert!(all.settled());
        assert_eq!(
            *backend.log.lock().unwrap(),
            [
                format!("map {:#x} 0x1000", BASE + 0x1000),
                format!("map {:#x} 0x2000", BASE + 0x2000),
                format!("unmap {:#x} 0x1000", BASE + 0x1000),
                format!("unmap {:#x} 0x2000", BASE + 0x2000),
            ]
        );
        assert!(w.clear().settled(), "nothing left to unmap");
    }

    #[test]
    fn detaching_undoes_the_backends_mappings_but_keeps_the_windows() {
        let w = HostWindow::new(BASE, 0x10000).unwrap();
        let mut a = vec![0u8; 0x1000];
        let backend = Arc::new(Recorder::default());
        w.attach(backend.clone()).unwrap();
        // SAFETY: the vector outlives the window.
        unsafe { w.map(0, a.as_mut_ptr(), 0x1000).unwrap() };
        w.detach();
        assert_eq!(w.mappings(), 1);
        assert_eq!(
            backend.log.lock().unwrap().last().unwrap(),
            &format!("unmap {BASE:#x} 0x1000")
        );
        assert!(w.unmap(0).unwrap().settled(), "no backend now");
    }
}
