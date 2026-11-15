# Venus: guest Vulkan on the host's GPU

In progress, split between two sessions (see [Who does what](#who-does-what)).
All of it stays on local `venus` branches. Nothing is pushed to origin or
merged to main without the owner's explicit go-ahead.

## Paused (2026-11-15)

The owner paused Venus here. The roadmap of what is left lives in the app's
`venus` branch, docs/VENUS.md (crate-ios a86945e). This branch ends at this
commit. Both are local only, and both `main` branches were checked clean of
Venus. The engine's share of what is left:

- **A code review by several reviewers** of this branch's changes against
  main (28 files, about 4,300 lines added). Each reviewer gets one dimension:
  - correctness against the VIRTIO 1.3 spec;
  - concurrency and memory safety: blob mapping, the host window, and
    unmapping while CPUs still hold translations;
  - error paths, a lost GPU among them;
  - the clean-room record.
  Findings are checked before anything is fixed.
- **An engine efficiency review.** Measure first, then look at:
  - the GPU thread's fence poll (`FENCE_POLL`, 500 µs, in
    virtio/gpu/mod.rs);
  - blob map and unmap cost on hvf and jit;
  - the fixed ~3-4 ms per frame vkmark shows whatever the scene;
  - guest `vn_relax` sleeps against host wakeups.
- **A CI workflow that builds Venus from the upstream pins**, in the app's
  repository: it checks out the pinned virglrenderer and MoltenVK commits,
  applies the patches, builds the libraries, and fails when a patch stops
  applying. The engine's part would be a job that runs the ignored GPU tests
  in crates/crate-host/src/virgl.rs against those libraries.
- Carried over from below: part 4's import of Venus images (an engine device
  feature only if that design needs one), and zero-copy scanout if a frame
  cost from the Duo calls for it.

## Goal

Vulkan programs in a Linux guest run on the device's GPU through Venus, the
virtio-gpu protocol that carries Vulkan commands from a guest to the host's
Vulkan driver. On an iPhone, an iPad or a Mac that driver is MoltenVK, on
Metal. Today's OpenGL path, virgl through ANGLE, stays as it is and runs beside
Venus. A program's choice of API decides which path it takes.

The work is done when every test under [Tests](#tests) passes. The tests are
written before the work.

## Today and with Venus

    today, an OpenGL program               with Venus, a Vulkan program
    guest program (OpenGL)                 guest program (Vulkan)
    Mesa's virgl driver                    Mesa's Venus driver
    virtio-gpu (crate)                     virtio-gpu (crate), with shared memory
    virglrenderer, replayed as GLES        virglrenderer, replayed as Vulkan
    ANGLE, GLES to Vulkan                  (no ANGLE)
    MoltenVK, Vulkan to Metal              MoltenVK, Vulkan to Metal
    Metal                                  Metal
    frame read back and copied             frame shared, no copy (see part 4)

What Venus brings:

- **Vulkan in the guest on the GPU.** Today the guest's only Vulkan is
  lavapipe, on the CPU.
- **One translation instead of four.** A shader arrives as SPIR-V and
  MoltenVK translates it once.
- **Shared memory.** The guest writes straight into memory the GPU uses.

What stays:

- **MoltenVK's feature set.** There are no geometry shaders and no transform
  feedback, so OpenGL keeps the virgl path. Zink on Venus would stop at about
  OpenGL 2.1.
- **Commands still cross into the host.** Each one is replayed there, and the
  guest's own CPU work still runs through the translator.

## What exists and what is ours

| Piece | Exists | Ours |
|---|---|---|
| Guest driver (Mesa's Venus, `libvulkan_virtio`) | Since Mesa 21.1; Debian 13's `mesa-vulkan-drivers` ships it for arm64 | Install it in locally built test images (part 3). Check that it accepts a MoltenVK host unpatched |
| Guest kernel | 5.16 or newer has every parameter Venus needs | Nothing |
| crate's virtio-gpu | virgl and 2D; no blob resources, no shared memory region, one fence timeline | Part 1 |
| virglrenderer's Venus renderer | On upstream main, not yet released: Mac hosts (build, MoltenVK through the loader, Metal memory sharing) and an in-process "thread" render-server mode | Build a pinned main commit with Venus on (part 2) |
| Memory sharing on iOS | Not upstream | Part 2: ours to design |
| MoltenVK | 1.4.2, built today. Upstream's Mac memory sharing needs MoltenVK's pull request 2834, merged 2026-09-24, after 1.4.2 | Build a pinned MoltenVK main commit |
| A Vulkan program's window on the desktop | No | Part 4 |

## Work

### Part 1: the engine (crate)

From the VIRTIO 1.3 specification's GPU device and MMIO transport sections,
and virglrenderer's public API, which `crate-host` already uses.

- **A shared memory region on virtio-mmio.** The transport's shared memory
  registers report "none" today. The GPU gets one region, the host-visible
  one: a window in guest physical address space. The window costs guest
  physical space, not host address space, so on `jit` it does not eat into an
  iPhone's 7.5 GiB.
- **Features.** Offer `VIRTIO_GPU_F_RESOURCE_BLOB` and
  `VIRTIO_GPU_F_CONTEXT_INIT` when the renderer offers the Venus capability
  set, and the region with them.
- **Commands.**
  - Context creation that names a capability set.
  - `RESOURCE_CREATE_BLOB`, guest-memory blobs and host blobs.
  - `RESOURCE_MAP_BLOB` and `RESOURCE_UNMAP_BLOB` into the window.
  - `SET_SCANOUT_BLOB`, for part 4.
  - Fences per context ring (`VIRTIO_GPU_FLAG_INFO_RING_IDX`). Each ring
    retires in order, and rings do not wait on each other.
- **The renderer interface** (`crate-core::gpu::Renderer`). Context creation
  with a capability set, blob creation, map and unmap returning a host span
  and its caching, fences on rings, and exporting a resource for display.
  `crate-host`'s virglrenderer loader gains the matching calls and starts
  virglrenderer with Venus.
- **Guest accesses to the window.**
  - On `jit`, a guest page in the window resolves to whatever host span the
    renderer mapped there. The TLB already holds a host address per guest
    page, so the host's 16 KiB pages and the guest's 4 KiB ones meet only in
    the bookkeeping.
  - On `hvf` (Mac), each mapping becomes a hypervisor mapping, which needs
    16 KiB alignment of the host memory.
  - Unmap must drop every CPU's TLB entries for the range.
- **The C API.** A way to ask for Venus, for example a new `crate_gpu`
  value. Fine under the 0.x draft.

This is the hardest part of the engine work, and Mesa's documentation warns
that Venus leans on behaviour the Vulkan specification leaves to the
implementation to map memory.

### Part 2: host libraries (the iOS app's frameworks, and the Mac harness)

- **virglrenderer** from a pinned upstream main commit, with Venus on and the
  thread render-server mode, since iOS apps cannot start helper processes.
  The same build serves the Mac harness.
- **Memory sharing on iOS.**
  - For each Vulkan allocation the guest maps, the renderer must hand the
    engine a host span it can map.
  - Upstream does this one way on Linux (file descriptors) and another way on
    Mac (Metal). iOS needs its own, which we design ourselves.
- **Memory budget.**
  - Measure the app's footprint with Venus loaded.
  - Leave Venus off on devices that cannot afford it. This ties in with the
    old-phone work.

### Part 3: guest images, built locally

- **First levels.** Installing Mesa's Venus driver and `vulkan-tools`
  (`vulkaninfo`, `vkcube`) into a test guest is enough.
- **Then local images.** Build images with them locally, and test them on the
  Mac harness and the devices. Check Ubuntu's and Arch's packages as well as
  Debian's.
- **The images repository last.** Change it only to publish, once everything
  else passes, and only with the owner's go-ahead.
- **Open question.** Does the Venus driver need anything for a MoltenVK host?
  An earlier Mac setup by others used a patched Mesa.

### Part 4: a Vulkan program's window on the desktop

Desktops draw with OpenGL through virgl. A Vulkan program's swapchain images
are blob resources made by Venus, which the compositor imports to draw the
window. The host must let virgl's GL context read an image that Venus
created.

ANGLE and Venus both run on MoltenVK here, so the two can meet at Metal
objects. The design is open. Display without the readback (scanout from a
blob) belongs here too, and helps OpenGL desktops as well.

**What stands in the way, found on the Mac harness (2026-11-15):**

- **Debian 13's Mesa (25.0.7) has no swapchain on Venus here.**
  - With Venus on, KDE's Plasma desktop still draws on virgl.
  - But `vkcube` stops at "failed to find the VK_KHR_swapchain extension".
  - That Mesa offers swapchains only when the host's Vulkan driver has
    `VK_EXT_external_memory_dma_buf`, drm format modifiers, foreign queues
    and sync-fd semaphore import. MoltenVK has none of these.
- **Mesa 25.2 drops the dma-buf condition**: "venus: expose WSI on
  renderer without dma-buf support", 06f5d1a1.
- **Mesa 26.2 drops the semaphore one**: "venus: relax SYNC_FD semaphore
  import requirement for WSI", d11d7e2c.
- **So level 3 needs a guest with Mesa 26.2 or later.** That is part 3's.
- **Then the compositor's virgl context must import the images.** It has to
  read swapchain images that a Venus context made, which is the host
  libraries' interop.
- **The readback, measured (Mac harness, `hvf`, Xfce, `glxgears -fullscreen`
  over virgl):** reading the scanout back with `glReadPixels` takes 1.0 ms a
  frame at 1280x800, and 2.7 ms (9.7 ms at worst) at 2560x1600. Both hold 60
  frames a second. Zero-copy display is not needed on the M3. Whether it is
  needed on the devices waits for the same number from the Duo.
- **On GNOME's Wayland every Vulkan frame is copied by the guest's CPU**
  (part 2, Ubuntu with Mesa 26.2.4):
  - `vkcube --wsi wayland` and all 13 `vkmark` scenes run through Venus.
    But `vkmark` scores 32 (25 to 40 ms a frame), against about 250 in an
    X11 window on Arch's Xfce.
  - The presents go through `wl_shm`: Mesa's Wayland WSI doesn't use the
    compositor's dma-buf interface, though mutter offers it.
  - So the work here is mutter's virgl context importing Venus images,
    which is guest Mesa's and the host libraries'. Scanout without the
    readback only removes the last copy, after the guest's.
- **X11 copies too, so no desktop imports Venus images yet** (part 2,
  traced on Xfce). `vkcube` exports no dma-buf and uses no shared memory.
  Each present is a plain `xcb_put_image` over the X socket. That's fast
  enough on an uncomposited Xfce (about 250 in `vkmark`), but it's a CPU
  copy on every desktop.
  - The cause comes before any compositor: guest Venus offers neither
    `VK_EXT_external_memory_dma_buf` nor `VK_EXT_image_drm_format_modifier`,
    since MoltenVK has no dma-buf. So Mesa's X11 and Wayland WSI both take
    the software path.
  - The likely host route is IOSurface. MoltenVK can back images with one
    and export it (`VK_EXT_metal_objects`), and ANGLE can import one
    (`EGL_ANGLE_iosurface_client_buffer`).
  - The guest side is open: Venus would have to offer dma-buf for
    blob-backed memory, and vrend would have to import a Venus blob that
    isn't a dma-buf. Part 2 scopes it from merged upstream code first.
  - The engine already passes the attaches and blobs this needs. A new
    device feature would be the engine's only part, if the design needs
    one.
- **The engine already does what this needs:**
  - It hands blobs to any context that attaches them.
  - It shows guest blobs on the scanout.
  - It reads a host blob's pixels through the window while the guest has it
    mapped.

## Clean-room rules for this work

- **Engine:** the VIRTIO specification, virglrenderer's public API and Mesa's
  Venus documentation, as [PROVENANCE.md](PROVENANCE.md) requires. No
  hypervisor's or other VM's code.
- **virglrenderer:** merged upstream code may be read and used. Open merge
  requests are neither read nor used until they merge: !1617 (iOS), !1618
  (Metal textures), !1586 (extension emulation), !1696 (shared-memory
  external memory). Nothing comes from other apps' repositories or patches.
- **Mesa, MoltenVK and ANGLE:** upstream code that is merged, as today. A pull
  request still open upstream is treated like an open merge request above.
- **Both sessions follow these rules.** Anything found to come from an
  off-limits source is removed.
- **Nothing leaves this Mac.** Nothing is pushed to origin, nothing is merged
  to main, and no images are published without the owner's explicit
  go-ahead.

## Who does what

| Work | Session | Where |
|---|---|---|
| Part 1, the engine, and this file | The session that wrote the engine ("crate library") | `~/Repos/crate-wt/venus`, crate's local `venus` branch |
| Part 2: virglrenderer and MoltenVK from pinned main commits, for the Mac harness and the iOS app; iOS memory sharing | The crate-ios session | `~/Repos/crate-ios-wt/venus`, crate-ios's local `venus` branch |
| Part 3 (local images) and the level 2 baseline (the CTS natively on MoltenVK) | The crate-ios session | Local builds only |
| Part 4 | Both: the engine's blob scanout and display export; the host libraries' interop | Both branches |

Neither session edits the other's worktree. Status and hand-offs go in
`venus-status.md` in the sessions' shared notes folder.

## Tests

Written first. Venus is done when every level passes on the Mac harness (on
`hvf` and on `jit`), on the iPhone Duo and on the iPad Pro (M4).

### Level 0: the engine, in unit tests

These run in `crate-devices`' virtio-gpu tests, with a fake renderer.

- Blob, context-init and the shared memory region are offered only when the
  renderer offers Venus. With virgl or 2D alone, nothing changes from today.
- The transport reports the region's base and length.
- Context creation picks the named capability set and refuses an unknown one.
- Blob creation, map and unmap succeed for valid requests and fail cleanly
  for invalid ones: a mapping outside the window, a double map, a map of a
  resource that does not exist, an unmap of one that was never mapped.
- Fences on two rings retire independently, each in order.
- A device reset frees every context, resource and mapping.
- Malformed commands get error responses, never a panic. These cases are
  fuzzed.

### Level 1: a guest smoke test (Mac harness)

- The guest kernel reports blob resources, host-visible memory and context
  init.
- `vulkaninfo --summary` lists the Venus device with the host GPU's name.
- A compute shader writes a 64 MiB buffer the guest maps and reads back. The
  checksum matches on `hvf` and on `jit`.

### Level 2: conformance against the host driver

- Build the Khronos Vulkan CTS (`deqp-vk`) for macOS and for arm64 Linux, and
  run it with `deqp-runner`.
- Choose a subset that runs in reasonable time, starting from `api`,
  `memory`, `compute`, `synchronization` and `draw`.
- Run the subset natively on MoltenVK on the Mac. That is the baseline.
- **Pass:** every test that passes natively passes in the guest, on `hvf` and
  on `jit`. Tests that fail natively are listed and excluded.
- Then a smaller subset on the Duo and the iPad. Pass: no failures beyond the
  Mac guest's.

### Level 3: windows

- `vkcube`, on Wayland and on X11, shows in a window on Xfce (labwc) and on
  GNOME. It draws the right frames, compared by screenshot.
- It runs at 60 frames a second on the Duo and the iPad.
- Resize, minimize and close it 20 times without a crash or a leak.

### Level 4: programs

- Blender 5 on its Vulkan backend opens, orbits the default scene and opens a
  demo file, with the EEVEE viewport.
- Godot 4 opens its project manager and runs a 3D demo.
- A `vkmark` score is recorded on the Mac harness and on the Duo.

### Level 5: regression and robustness

- The OpenGL path is unchanged: Xfce, GNOME and Hyprland desktops draw, and
  Chrome's WebGL runs at 60 frames a second.
- Ten stops and starts with a Vulkan program running cause no crash, and the
  app's footprint does not grow.
- Killing a Vulkan program mid-frame leaves the desktop running, and so does
  resetting the guest's GPU.
- Without Venus (a device it is turned off on, or MoltenVK missing), the guest
  sees no Venus capability and virgl works as before.
- The app's footprint with Venus is measured on the Duo and an iPhone 16 and
  stays within a budget set in V2.

## Order

| # | Step | Passes |
|---|---|---|
| V1 | Engine (part 1) on the Mac harness, with upstream's Mac host support | Levels 0-2 on `hvf` and `jit` |
| V2 | iOS memory sharing (part 2) and locally built images (part 3) | Levels 1-2 on the Duo and the iPad |
| V3 | Windows on the desktop (part 4) | Level 3, Mac then the devices |
| V4 | Programs and robustness | Levels 4-5 |
| V5 | Publishing: the images repository, merges and releases | Only with the owner's go-ahead |

## Results so far

On the Mac harness (an M3, macOS 26.5), with virglrenderer main 01637fc,
ANGLE and MoltenVK main 5189f8d from part 2, and a Debian 13 guest with
Mesa 25.0.7:

| Level | `hvf` | `jit` |
|---|---|---|
| 0: crate-devices' virtio-gpu tests, fuzzing included | pass | pass |
| 1: the kernel sees blobs, host-visible memory and context init | pass | pass |
| 1: `vulkaninfo` lists "Virtio-GPU Venus (Apple M3)" | pass | pass |
| 1: `tools/venus-check`, 64 MiB written by a compute shader and checked through the mapping | pass, 0.8 s | pass, 1.4 s, ten times over |
| 2: the 25,559-case CTS subset against MoltenVK natively (10,556 pass there) | pass: 0 broken, 2,664 hidden | pass: 0 broken, 2,664 hidden |
| 3: `vkcube` in an Xfce window (Arch guest, Mesa 26.2.7) | 88 fps | 2000 frames in 8.4 s; 80 rounds of resize, minimize, restore and close; no footprint growth over 60 runs and 15 killed mid-frame |

The compute check's checksum is ab28c3e20353c800 on both.

**Level 2's guest results (Debian 13 guest, Mesa 25.0.7):**

- **Both backends:** Pass 7914, Fail 15, Crash 167, NotSupported 17463, in
  about 1,050 s. The native run took 602 s.
- **Fails and crashes:** every Fail and Crash is a case that fails or isn't
  supported natively.
  - 140 crashes fail natively, MoltenVK's own: buffer-layout cases.
  - 27 crashes are natively NotSupported: integer builtins in tessellation
    evaluation shaders with isolines. Part 2 found why (crate-ios `venus`
    336b655):
    - MoltenVK's portability subset says `tessellationIsolines` is false.
      Venus's protocol (1.1.3) has no portability subset, so the guest
      can't be told, and MoltenVK fails the pipeline.
    - Guest Venus creates pipelines without waiting for the result. Its next
      bind names an object the host never made, so the render server ends
      the context. Any pipeline MoltenVK can't build does the same.
    - On Apple hosts the guest then hung on a later Mesa. virglrenderer's
      proxy never saw the dead context's socket close: it polls with no
      events asked for, and macOS reports POLLHUP only with POLLIN. Part 2
      patches that. Debian's Mesa gave up after about 3.5 s, hence Crash.
    - Nothing in the engine changes. Its fence polling is what lets the
      proxy retire a dead context's fences.
- **Hidden by Venus:** 2,664 cases pass natively but are NotSupported in
  the guest, because this Mesa's Venus offers less than MoltenVK does.
- **On a newer Mesa (Arch, Mesa 26.2.7, `hvf`, run by part 2):** 0 broken,
  and only 341 hidden. Pass 10245, Fail 15, Crash 98, Timeout 82.
  - Every Fail, Crash and Timeout fails or is NotSupported natively too.
  - All 82 timeouts came before part 2's fix for dead contexts (above).
  - The hidden cases are VK_KHR_maintenance8 and 9, which this Mesa's Venus
    doesn't offer yet, though the protocol and MoltenVK have them. Plus 4
    external_memory_host cases, which the renderer keeps for itself. None is
    a gap in the host.
- **A flaky first run:** the first `hvf` run had 9 failures, all image
  clears over layers.
  - None came back: not in reruns of those 9 alone, nor in the 913-case
    image_clearing group, nor in a second full run.
  - Every blob in those runs was mapped cached, so the guest and host
    agree on the memory type.

**Level 4, started by part 2 (Ubuntu guest, Mesa 26.2.4):**

- **Blender 5.0.1 runs only on llvmpipe.** The default EEVEE render took 3
  minutes.
  - Its Vulkan backend refuses Venus: it needs geometry shaders, logic ops
    and `VK_EXT_provoking_vertex`, all missing from MoltenVK.
  - Its OpenGL backend wants 4.3 core. The guest's virgl on ANGLE gives 2.1
    compatibility and ES 3.1.
- **`vkmark` on GNOME's Wayland scores 32**: see part 4.

**Level 5, started on the Mac harness (Arch guest, Mesa 26.2.7):**

- **Ten stops and starts in one process**, through the C API (`crate-boot
  --display venus --runs 10`), each with `vkcube` on the desktop and the
  compute check in a loop. Odd runs power off inside the guest; even runs
  are killed, as an app's stop button does.
  - `hvf`: all ten pass, with no failed check. After each machine is freed
    the footprint is 247, 249, then 252 to 254 MiB to the end: no growth.
  - `jit`: the first try lost the host's GPU in run 3 (below). A second
    try, with the fix, passed all ten.
- **It found a bug in crate, not in Venus.** A freed machine's VNC server
  kept listening and kept hold of parts of the machine. So the second
  machine in a process could not listen on the same address, and
  `crate_machine_create` failed. Fixed in 64c9479, on main's code too.
- **A lost GPU crashed the app (fixed in 342a323).** On `jit`, a Metal
  command buffer timed out and MoltenVK lost ANGLE's device, so every GL
  context was lost. The next reset left virglrenderer's host context NULL,
  and the following machine's first reset crashed in
  `vrend_destroy_context`.
  - The engine now notices the loss and says so once. It then stops
    asking for OpenGL: no reset, no new GL context or resource. The
    device's fences retire at once. Venus contexts go on, and later
    machines in the process get 2D.
  - virglrenderer can't be started again in a process, so OpenGL stays off
    until the app restarts. An ignored crate-host test checks all of this
    with ANGLE's `GL_CHROMIUM_lose_context`.
  - **The trigger is open (part 2).** Busy GPU work doesn't time out: a
    guest GL compute shader ran 21 s, and another about 100 s, with no
    error. So the command buffer that timed out was probably waiting for
    something submitted late or never. It happened once in 17 `jit` runs
    and in none of 10 on `hvf`.
- **The trigger is still open after an A/B.** Two 30-minute `jit` soaks ran
  side by side with `vkcube` and the compute loop: one as it is, one with
  ANGLE's VkEvent barriers off. Neither timed out, so the A/B decides
  nothing. The timeout is rarer than one per ten minutes under load; the
  one seen came early in a machine's life.
- **A lost GPU then crashed at the guest's power-off (fixed in 3f959f0).**
  A two-machine `jit` soak lost the GPU again at minute 2. OpenGL turned off
  as above, but the power-off destroyed Xorg's virgl context, and that
  crashed in OpenGL.framework's `glDeleteBuffers`.
  - Why: after a loss every context switch fails, and ANGLE's display
    answers no query. libepoxy then finds no EGL context and looks up any
    GL function it hasn't used before in the system's OpenGL, which has no
    context either.
  - Functions it had already looked up kept going to ANGLE and only failed.
    That's why 45 minutes of GL errors never crashed.
  - Now, once the GPU is lost, nothing reaches virglrenderer's GL code:
    - virgl contexts, and resources OpenGL may hold, are kept and never
      destroyed.
    - Submissions, host blobs, maps and capability sets of virgl are
      refused.
    - virgl ring fences retire at once.
    - A reset destroys only the Venus contexts.
  - The ignored test now leaves no context current after the loss, as a
    real loss does. Without the fix it crashes the same way.
  - Part 2 also points the Mac harness's libepoxy at ANGLE instead of the
    system's OpenGL, as the iOS build already does (crate-ios `venus`
    7767ef5).
- **Part 2 found what makes the desktop lose OpenGL** (crate-ios `venus`
  c6ec02a). A GPU timeout anywhere, such as a guest's Vulkan job running
  past iOS's watchdog (about 20 s on the Duo), makes Metal discard other
  work in flight too, ANGLE's included. MoltenVK then marks that device
  lost as well.
  - With `MVK_CONFIG_RESUME_LOST_DEVICE=1`, the desktop loses those frames
    and keeps going. The app sets it, and crate-boot does too unless told
    otherwise (bb8af74).
  - The cost: a guest Vulkan program whose work was killed gets wrong
    results instead of `VK_ERROR_DEVICE_LOST`.
  - What triggers the Mac's timeouts is still open.
- **A guest's vkCreateInstance failed now and then (fixed in part 2,
  crate-ios `venus` 63d6c0b).** The render server's `sendmsg`, passing the
  new context's ring memory, returned EINVAL.
  - It happened 15 times in about 10,360 runs of the compute check with two
    machines running at once, and none in about 3,800 with one. crate's
    descriptors stayed at 61 to 70 through a 6-minute soak.
  - The cause was a race in macOS's kernel. The render server sent each new
    context's socket to the proxy and closed its own copy at once, so for a
    moment the message in flight was the only reference. The kernel's
    collection of passed sockets, which runs whenever a Unix socket closes,
    could then flush the socket while the proxy was receiving it.
  - The fix keeps the server's copy until the context goes. On two `jit`
    machines it took failures from 67 in 1,499 to 0 in 3,407 (part 2's A/B,
    with tracing). Here, two 45-minute soaks had 0 failures in 29,936
    checks.
- **The `jit` keeps freed memory.** After a machine is freed, `jit`
  leaves 236 to 378 MB of large allocations in the footprint. They're
  freed, but the allocator keeps them dirty, and it stops growing at about
  630 MiB. It happens with plain virgl and no Vulkan too: it's the
  translator's per-machine memory, not Venus. It's crate main's to fix, by
  giving such memory back when a machine is freed.
- **Five GPU resets under load:** the guest unbinds virtio-gpu with
  `vkcube` and the compute loop running, then binds it again. Passes on
  both backends: the compute check passes on the new device and the
  greeter comes back. On `jit` the GPU's memory stays at 150 MB plus 18 to
  20 MB throughout.
- **The power-off kills the compute check in the guest.** Linux unplugs the
  GPU device as it powers off, so a program still using it takes a fault.
  That's the guest's doing, and the engine sees nothing wrong.

- **The engine's part:** the commands, the window, and the translator's
  posted TLB flushes are in `be3b471`.
- **A real virglrenderer:** `cargo test -p crate-host -- --ignored venus`
  checks Venus against one.
- **The desktop:** its OpenGL context reports "Illegal resource 2" now and
  then, with the same counts with Venus off. It comes with the new
  libraries or the image, not with Venus, and the screen still draws.
  Level 5 looks into it.

## Open questions

- Which virglrenderer main commit to pin, and whether 1.4 is released first.
- **Answered:** Mesa's Venus driver accepts a MoltenVK host unpatched.
  Debian's 25.0.7 package works.
- **Answered:** under `hvf`, mappings work with the 4 KiB IPA granule that
  macOS 26 offers. crate turns it on for a VM with a window, and level 1's
  allocations mapped. On older macOS a mapping needs 16 KiB alignment.
- The memory budget, and which devices Venus is on for by default.
- Whether the guest images turn Venus on by themselves or the app's settings
  do.
