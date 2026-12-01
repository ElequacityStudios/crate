// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The host's 3D renderer behind a virtio-gpu: what the device's 3D commands
//! need, in the shape virglrenderer gives them (contexts that run the guest's
//! command streams, resources the guest names by number, fences that retire
//! in the order they were made on their timeline).
//!
//! Venus (Vulkan) needs more than virgl does: contexts of a named capability
//! set, blob resources sized in bytes, host memory the device shows the guest
//! through its host-visible window, and a fence timeline per context ring.
//! A renderer without them keeps the defaults, which refuse.
//!
//! A renderer belongs to one thread, the GPU's: a GL context is current on one
//! thread at a time, so the device makes the renderer there (`RendererFactory`)
//! and calls it from nowhere else.

use crate::display::Rect;

/// A span of host memory the renderer may read and write: a piece of guest
/// RAM, for a resource's backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSlice {
    pub ptr: *mut u8,
    pub len: usize,
}

/// One of the renderer's capability sets, which the guest's driver reads to
/// learn what the host GPU can do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capset {
    pub id: u32,
    pub max_version: u32,
    pub max_size: u32,
}

/// RESOURCE_CREATE_3D's arguments, as the guest gave them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resource3d {
    pub id: u32,
    pub target: u32,
    pub format: u32,
    pub bind: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_size: u32,
    pub last_level: u32,
    pub nr_samples: u32,
    pub flags: u32,
}

/// A box in a resource, in texels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Box3d {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub w: u32,
    pub h: u32,
    pub d: u32,
}

/// A copy between a resource and its backing in guest memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transfer {
    pub resource: u32,
    pub context: u32,
    pub level: u32,
    pub stride: u32,
    pub layer_stride: u32,
    pub region: Box3d,
    /// Where in the backing the box starts.
    pub offset: u64,
}

/// A failure, as the negative errno the renderer gave or a description.
pub type RendererResult<T> = std::result::Result<T, String>;

/// Capability set ids (VIRTIO 1.3, 5.7.6.8, and virglrenderer's).
pub const CAPSET_VIRGL: u32 = 1;
pub const CAPSET_VIRGL2: u32 = 2;
pub const CAPSET_VENUS: u32 = 4;

/// Where a blob's memory lives (`VIRTIO_GPU_BLOB_MEM_*`).
pub const BLOB_MEM_GUEST: u32 = 1;
pub const BLOB_MEM_HOST3D: u32 = 2;
pub const BLOB_MEM_HOST3D_GUEST: u32 = 3;

/// What a blob is for (`VIRTIO_GPU_BLOB_FLAG_*`).
pub const BLOB_FLAG_MAPPABLE: u32 = 1;
pub const BLOB_FLAG_SHAREABLE: u32 = 2;
pub const BLOB_FLAG_CROSS_DEVICE: u32 = 4;

/// RESOURCE_CREATE_BLOB's arguments, as the guest gave them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blob {
    pub id: u32,
    pub context: u32,
    /// `BLOB_MEM_*`.
    pub mem: u32,
    /// `BLOB_FLAG_*`.
    pub flags: u32,
    /// The context's own name for what to make the blob from.
    pub blob_id: u64,
    pub size: u64,
}

/// How the guest should cache a mapped blob (`VIRTIO_GPU_MAP_CACHE_*`).
pub const MAP_CACHE_NONE: u32 = 0;
pub const MAP_CACHE_CACHED: u32 = 1;
pub const MAP_CACHE_UNCACHED: u32 = 2;
pub const MAP_CACHE_WC: u32 = 3;

/// A blob's host memory, mapped for the guest's CPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobMap {
    pub ptr: *mut u8,
    pub len: u64,
    /// `MAP_CACHE_*`.
    pub caching: u32,
}

/// A fence's timeline: the device's own, or a ring of one context. A fence
/// retires every earlier one on its timeline, and timelines do not wait on
/// each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Timeline {
    Device,
    Ring { context: u32, ring: u8 },
}

pub trait Renderer {
    /// For log messages: the renderer and what it runs on.
    fn description(&self) -> String;

    fn capsets(&self) -> Vec<Capset>;
    /// Fills `out` with capability set `id` at `version`; `out` is the set's
    /// `max_size`.
    fn fill_capset(&mut self, id: u32, version: u32, out: &mut [u8]);

    fn create_context(&mut self, context: u32, name: &[u8]) -> RendererResult<()>;
    /// A context that runs capability set `capset`'s command stream.
    fn create_context_of(&mut self, context: u32, capset: u32, name: &[u8]) -> RendererResult<()> {
        let _ = (context, name);
        Err(format!("no contexts of capability set {capset}"))
    }
    fn destroy_context(&mut self, context: u32);
    fn attach_resource(&mut self, context: u32, resource: u32);
    fn detach_resource(&mut self, context: u32, resource: u32);

    fn create_resource(&mut self, resource: &Resource3d) -> RendererResult<()>;
    /// Frees the resource, and its backing if it still has one.
    fn destroy_resource(&mut self, resource: u32);
    /// Gives the resource its backing, the pieces in order.
    ///
    /// # Safety
    ///
    /// Every slice stays valid for reads and writes until the backing is
    /// detached or the resource destroyed.
    unsafe fn attach_backing(
        &mut self,
        resource: u32,
        backing: Vec<HostSlice>,
    ) -> RendererResult<()>;
    fn detach_backing(&mut self, resource: u32);

    /// A blob resource, with its guest memory in order (empty for a host
    /// blob).
    ///
    /// # Safety
    ///
    /// As for `attach_backing`: every slice stays valid until the resource is
    /// destroyed or its backing detached.
    unsafe fn create_blob(&mut self, blob: &Blob, backing: Vec<HostSlice>) -> RendererResult<()> {
        let _ = backing;
        Err(format!("no blob resources ({})", blob.id))
    }
    /// Maps a blob's host memory for the guest. The span stays valid until
    /// `unmap_blob`.
    fn map_blob(&mut self, resource: u32) -> RendererResult<BlobMap> {
        Err(format!("resource {resource} cannot be mapped"))
    }
    fn unmap_blob(&mut self, resource: u32) {
        let _ = resource;
    }

    /// Backing to resource.
    fn transfer_to_host(&mut self, transfer: &Transfer) -> RendererResult<()>;
    /// Resource to backing.
    fn transfer_from_host(&mut self, transfer: &Transfer) -> RendererResult<()>;
    /// Runs a context's command stream.
    fn submit(&mut self, context: u32, commands: &mut [u32]) -> RendererResult<()>;

    /// A fence after everything submitted so far on `timeline`, for
    /// `context` (the device's own timeline also takes one).
    fn create_fence(&mut self, fence: u64, context: u32, timeline: Timeline) -> RendererResult<()>;
    /// Looks for finished work, and returns the fences retired since the last
    /// call, each timeline's oldest first. A fence retires every earlier one
    /// on its timeline, whether reported or not.
    fn poll(&mut self) -> Vec<(Timeline, u64)>;

    /// Copies `rect` of a 2D resource into `out`, `stride` bytes a row, as
    /// R, G, B, A.
    fn read(
        &mut self,
        resource: u32,
        rect: Rect,
        out: &mut [u8],
        stride: u32,
    ) -> RendererResult<()>;
    /// A cursor resource's image: its width, height and pixels (B, G, R, A).
    fn cursor_image(&mut self, resource: u32) -> Option<(u32, u32, Vec<u8>)>;

    /// Forgets every context and resource, as when the guest resets the device.
    fn reset(&mut self);
}

/// Makes a renderer on the thread that will use it.
pub type RendererFactory = Box<dyn FnOnce() -> crate::Result<Box<dyn Renderer>> + Send>;
