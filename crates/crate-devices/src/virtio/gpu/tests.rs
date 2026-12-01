// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::super::queue::QueueConfig;
use super::super::queue::testing::*;
use super::*;
use crate_core::gpu::RendererResult;
use crate_core::irq::{IrqLine, LevelRecorder};

const CURSOR_RINGS: u64 = RAM_BASE + 0x4000;
const REQUEST: u64 = DATA;
const ANSWER: u64 = DATA + 0x1000;

/// A frame as the sink saw it: width, height, what changed, the pixels.
type Seen = (u32, u32, Rect, Vec<u8>);

#[derive(Default)]
struct Screen {
    active: AtomicBool,
    frames: Mutex<Vec<Seen>>,
}

impl DisplaySink for Screen {
    fn active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }
    fn frame(&self, frame: &Frame) {
        self.frames.lock().unwrap().push((
            frame.width,
            frame.height,
            frame.dirty,
            frame.pixels.to_vec(),
        ));
    }
}

struct Machine {
    gpu: Gpu,
    memory: Arc<GuestMemory>,
    control: Driver,
    cursor: Driver,
    screen: Arc<Screen>,
}

fn cursor_config() -> QueueConfig {
    QueueConfig {
        size: 16,
        ready: true,
        desc: CURSOR_RINGS,
        driver: CURSOR_RINGS + 0x1000,
        device: CURSOR_RINGS + 0x2000,
    }
}

fn machine(renderer: Option<RendererFactory>) -> Machine {
    let memory = memory();
    let screen = Arc::new(Screen::default());
    screen.active.store(true, Ordering::Relaxed);
    let mut gpu = Gpu::new(GpuConfig {
        modes: vec![Mode::new(800, 600), Mode::new(640, 480)],
        sink: screen.clone(),
        renderer,
        window: None,
    })
    .unwrap();
    gpu.activate(Activation {
        memory: memory.clone(),
        queues: vec![
            Queue::new(memory.clone(), config(16)),
            Queue::new(memory.clone(), cursor_config()),
        ],
        interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
        features: F_VERSION_1,
    });
    Machine {
        gpu,
        control: Driver::new(memory.clone(), 16),
        cursor: Driver::at(memory.clone(), cursor_config()),
        memory,
        screen,
    }
}

fn header(kind: u32, flags: u32, fence: u64) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(&kind.to_le_bytes());
    h.extend_from_slice(&flags.to_le_bytes());
    h.extend_from_slice(&fence.to_le_bytes());
    h.extend_from_slice(&[0; 8]);
    h
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn wait_used(driver: &mut Driver) -> Option<(u16, u32)> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if let Some(used) = driver.take_used() {
            return Some(used);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    None
}

impl Machine {
    /// Sends a command and returns the answer, once there is one.
    fn send(&mut self, request: &[u8]) -> Vec<u8> {
        self.send_at(request, 0);
        let (_, len) = wait_used(&mut self.control).expect("an answer");
        let mut answer = vec![0u8; len as usize];
        self.memory.read(ANSWER, &mut answer).unwrap();
        answer
    }

    /// Offers a command without waiting for it; `slot` keeps buffers of
    /// commands in flight apart.
    fn send_at(&mut self, request: &[u8], slot: u64) {
        let at = REQUEST + 0x100 * slot;
        self.memory.write(at, request).unwrap();
        self.control.offer(&[
            (at, request.len() as u32, false),
            (ANSWER + 0x2000 * slot, 0x1000, true),
        ]);
        self.gpu.notify(0);
    }

    fn send_ok(&mut self, kind: u32, body: &[u32]) {
        let mut r = header(kind, 0, 0);
        r.extend(words(body));
        let answer = self.send(&r);
        assert_eq!(
            u32::from_le_bytes(answer[0..4].try_into().unwrap()),
            RESP_OK_NODATA,
            "command {kind:#x}"
        );
    }

    fn cursor(&mut self, kind: u32, x: u32, y: u32, resource: u32) {
        let mut r = header(kind, 0, 0);
        r.extend(words(&[0, x, y, 0, resource, 0, 0, 0]));
        let at = DATA + 0x8000;
        self.memory.write(at, &r).unwrap();
        self.cursor.offer(&[(at, r.len() as u32, false)]);
        self.gpu.notify(1);
        wait_used(&mut self.cursor).expect("the cursor command back");
    }

    /// Waits for the frame count to reach `n`, and returns the last frame.
    fn frame(&self, n: usize) -> Seen {
        let start = Instant::now();
        loop {
            let frames = self.screen.frames.lock().unwrap();
            if frames.len() >= n {
                return frames[n - 1].clone();
            }
            drop(frames);
            assert!(start.elapsed() < Duration::from_secs(5), "no frame {n}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A 2D resource of `pixels` (B, G, R, A), its backing in two pieces.
    fn resource(&mut self, id: u32, width: u32, height: u32, pixels: &[u8], at: u64) {
        self.send_ok(
            CMD_RESOURCE_CREATE_2D,
            &[id, format::B8G8R8A8, width, height],
        );
        let split = 12u64;
        self.memory.write(at, &pixels[..split as usize]).unwrap();
        self.memory
            .write(at + 0x800, &pixels[split as usize..])
            .unwrap();
        let len = pixels.len() as u32;
        let (lo, hi) = (at as u32, (at >> 32) as u32);
        let (lo2, hi2) = ((at + 0x800) as u32, ((at + 0x800) >> 32) as u32);
        self.send_ok(
            CMD_RESOURCE_ATTACH_BACKING,
            &[
                id,
                2,
                lo,
                hi,
                split as u32,
                0,
                lo2,
                hi2,
                len - split as u32,
                0,
            ],
        );
        self.send_ok(CMD_TRANSFER_TO_HOST_2D, &[0, 0, width, height, 0, 0, id, 0]);
    }
}

#[test]
fn offers_its_modes() {
    let mut m = machine(None);
    assert_eq!(
        m.gpu.features(),
        F_VERSION_1 | F_EDID,
        "no virgl without a renderer"
    );
    let answer = m.send(&header(CMD_GET_DISPLAY_INFO, 0, 0));
    assert_eq!(answer.len(), HEADER + 24 * MAX_SCANOUTS);
    assert_eq!(&answer[0..4], &RESP_OK_DISPLAY_INFO.to_le_bytes());
    assert_eq!(&answer[HEADER + 8..HEADER + 20], &words(&[800, 600, 1])[..]);

    let mut r = header(CMD_GET_EDID, 0, 0);
    r.extend(words(&[0, 0]));
    let answer = m.send(&r);
    assert_eq!(&answer[0..4], &RESP_OK_EDID.to_le_bytes());
    assert_eq!(&answer[HEADER..HEADER + 4], &128u32.to_le_bytes());
    assert_eq!(
        &answer[HEADER + 8..HEADER + 16],
        &[0, 255, 255, 255, 255, 255, 255, 0]
    );
}

impl Machine {
    fn events(&self) -> u32 {
        let mut events = [0u8; 4];
        self.gpu.read_config(0, &mut events);
        u32::from_le_bytes(events)
    }

    /// The first scanout's width, height and enabled flag.
    fn display(&mut self) -> [u32; 3] {
        let answer = self.send(&header(CMD_GET_DISPLAY_INFO, 0, 0));
        let at = |i: usize| u32::from_le_bytes(answer[i..i + 4].try_into().unwrap());
        [at(HEADER + 8), at(HEADER + 12), at(HEADER + 16)]
    }

    fn edid_size(&mut self) -> u32 {
        let mut r = header(CMD_GET_EDID, 0, 0);
        r.extend(words(&[0, 0]));
        let answer = self.send(&r);
        u32::from_le_bytes(answer[HEADER..HEADER + 4].try_into().unwrap())
    }
}

#[test]
fn new_modes_unplug_the_display_and_plug_it_back_in() {
    let mut m = machine(None);
    m.gpu.control().set_modes(vec![Mode::new(1024, 768)]);
    assert_eq!(m.events(), EVENT_DISPLAY, "a display event");
    assert_eq!(m.display(), [0, 0, 0], "unplugged");
    assert_eq!(m.edid_size(), 0, "no EDID while unplugged");
    m.gpu.write_config(4, &[1, 0, 0, 0]);
    assert_eq!(m.events(), 0);
    // The compositor lets go of the display it lost.
    m.send_ok(CMD_SET_SCANOUT, &[0, 0, 0, 0, 0, 0]);
    assert_eq!(m.events(), EVENT_DISPLAY, "plugged back in");
    assert_eq!(m.display(), [1024, 768, 1]);
    assert_eq!(m.edid_size(), 128);
}

#[test]
fn a_replug_before_the_guest_clears_the_unplug_is_raised_after() {
    let mut m = machine(None);
    m.gpu.control().set_modes(vec![Mode::new(1024, 768)]);
    assert_eq!(m.display(), [0, 0, 0]);
    m.send_ok(CMD_SET_SCANOUT, &[0, 0, 0, 0, 0, 0]);
    assert_eq!(m.events(), EVENT_DISPLAY);
    // Clearing the unplug's event must not lose the replug's.
    m.gpu.write_config(4, &[1, 0, 0, 0]);
    assert_eq!(m.events(), EVENT_DISPLAY, "raised again");
    m.gpu.write_config(4, &[1, 0, 0, 0]);
    assert_eq!(m.events(), 0);
    assert_eq!(m.display(), [1024, 768, 1]);
}

#[test]
fn a_display_turned_off_before_the_guest_saw_it_unplugged_stays_out() {
    let mut m = machine(None);
    m.gpu.control().set_modes(vec![Mode::new(1024, 768)]);
    m.send_ok(CMD_SET_SCANOUT, &[0, 0, 0, 0, 0, 0]);
    m.gpu.write_config(4, &[1, 0, 0, 0]);
    assert_eq!(m.events(), 0, "no replug yet");
    assert_eq!(m.display(), [0, 0, 0]);
}

#[test]
fn modes_that_arrive_while_unplugged_are_what_comes_back() {
    let mut m = machine(None);
    let control = m.gpu.control();
    control.set_modes(vec![Mode::new(800, 600), Mode::new(640, 480)]);
    assert_eq!(m.events(), 0, "the same modes change nothing");
    control.set_modes(vec![Mode::new(1024, 768)]);
    m.gpu.write_config(4, &[1, 0, 0, 0]);
    control.set_modes(vec![Mode::new(600, 800)]);
    control.set_modes(vec![Mode::new(768, 1024)]);
    assert_eq!(m.events(), 0, "one unplug");
    assert_eq!(m.display(), [0, 0, 0]);
    m.send_ok(CMD_SET_SCANOUT, &[0, 0, 0, 0, 0, 0]);
    assert_eq!(m.display(), [768, 1024, 1]);
}

#[test]
fn a_display_the_guest_keeps_comes_back_on_its_own() {
    let mut m = machine(None);
    m.gpu.control().set_modes(vec![Mode::new(1024, 768)]);
    assert_eq!(m.display(), [0, 0, 0]);
    m.gpu.write_config(4, &[1, 0, 0, 0]);
    let start = Instant::now();
    while m.events() == 0 {
        assert!(start.elapsed() < REPLUG_AFTER * 3, "never plugged back in");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(start.elapsed() >= REPLUG_AFTER / 2);
    assert_eq!(m.display(), [1024, 768, 1]);
}

#[test]
fn modes_before_the_driver_starts_need_no_unplug() {
    let memory = memory();
    let mut gpu = Gpu::new(GpuConfig {
        modes: vec![Mode::new(800, 600)],
        sink: Arc::new(Screen::default()),
        renderer: None,
        window: None,
    })
    .unwrap();
    gpu.control().set_modes(vec![Mode::new(1024, 768)]);
    let mut events = [0u8; 4];
    gpu.read_config(0, &mut events);
    assert_eq!(events, [0; 4]);
    gpu.activate(Activation {
        memory: memory.clone(),
        queues: vec![
            Queue::new(memory.clone(), config(16)),
            Queue::new(memory.clone(), cursor_config()),
        ],
        interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
        features: F_VERSION_1,
    });
    let mut m = Machine {
        gpu,
        control: Driver::new(memory.clone(), 16),
        cursor: Driver::at(memory.clone(), cursor_config()),
        memory,
        screen: Arc::new(Screen::default()),
    };
    assert_eq!(m.display(), [1024, 768, 1]);
}

#[test]
fn shows_a_2d_resource_with_its_cursor() {
    let mut m = machine(None);
    // 4x2, B, G, R, A: pixel n is red n, green 10 + n, blue 20 + n.
    let pixels: Vec<u8> = (0..8u8).flat_map(|n| [20 + n, 10 + n, n, 255]).collect();
    m.resource(1, 4, 2, &pixels, DATA + 0x10000);
    m.send_ok(CMD_SET_SCANOUT, &[0, 0, 4, 2, 0, 1]);
    m.send_ok(CMD_RESOURCE_FLUSH, &[0, 0, 4, 2, 1, 0]);
    let (w, h, dirty, frame) = m.frame(1);
    assert_eq!((w, h, dirty), (4, 2, Rect::new(0, 0, 4, 2)));
    let rgba: Vec<u8> = (0..8u8).flat_map(|n| [n, 10 + n, 20 + n, 255]).collect();
    assert_eq!(frame, rgba);

    // A 2x2 cursor: an opaque white pixel, then three transparent ones.
    let mut cursor = vec![0u8; 16];
    cursor[0..4].copy_from_slice(&[255, 255, 255, 255]);
    m.resource(2, 2, 2, &cursor, DATA + 0x20000);
    m.cursor(CMD_UPDATE_CURSOR, 1, 1, 2);
    let (_, _, dirty, frame) = m.frame(2);
    assert_eq!(dirty, Rect::new(1, 1, 2, 1), "clipped to the screen");
    assert_eq!(&frame[20..24], &[255, 255, 255, 255], "pixel (1, 1)");
    assert_eq!(&frame[24..28], &rgba[24..28], "under a transparent pixel");

    m.cursor(CMD_MOVE_CURSOR, 0, 0, 0);
    let (_, _, dirty, frame) = m.frame(3);
    assert_eq!(dirty, Rect::new(0, 0, 3, 2), "where it was and where it is");
    assert_eq!(&frame[0..4], &[255, 255, 255, 255]);
    assert_eq!(&frame[20..24], &rgba[20..24], "the old place put back");

    // Nobody watching: a flush makes no frame, and the screen is caught up
    // on the next refresh.
    m.screen.active.store(false, Ordering::Relaxed);
    m.send_ok(CMD_RESOURCE_FLUSH, &[0, 0, 4, 2, 1, 0]);
    assert_eq!(m.screen.frames.lock().unwrap().len(), 3);
    m.screen.active.store(true, Ordering::Relaxed);
    m.gpu.control().refresh();
    assert_eq!(m.frame(4).2, Rect::new(0, 0, 4, 2));
}

#[test]
fn refuses_bad_commands() {
    let mut m = machine(None);
    let status = |answer: Vec<u8>| u32::from_le_bytes(answer[0..4].try_into().unwrap());
    let mut r = header(CMD_RESOURCE_CREATE_2D, 0, 0);
    r.extend(words(&[1, 999, 4, 4]));
    assert_eq!(
        status(m.send(&r)),
        RESP_ERR_INVALID_PARAMETER,
        "unknown format"
    );
    let mut r = header(CMD_SET_SCANOUT, 0, 0);
    r.extend(words(&[0, 0, 4, 2, 0, 7]));
    assert_eq!(status(m.send(&r)), RESP_ERR_INVALID_RESOURCE_ID);
    let mut r = header(CMD_RESOURCE_ATTACH_BACKING, 0, 0);
    m.send_ok(CMD_RESOURCE_CREATE_2D, &[1, format::B8G8R8X8, 4, 4]);
    r.extend(words(&[1, 1, 0x10, 0, 64, 0]));
    assert_eq!(
        status(m.send(&r)),
        RESP_ERR_INVALID_PARAMETER,
        "not guest RAM"
    );
    let mut r = header(CMD_TRANSFER_TO_HOST_2D, 0, 0);
    r.extend(words(&[0, 0, 4, 4, 0, 0, 1, 0]));
    assert_eq!(status(m.send(&r)), RESP_ERR_INVALID_PARAMETER, "no backing");
    let mut r = header(CMD_SUBMIT_3D, 0, 0);
    r.extend(words(&[0, 0]));
    assert_eq!(status(m.send(&r)), RESP_ERR_UNSPEC, "no 3D");
    // A fence without a renderer answers at once, echoing it.
    let answer = m.send(&header(CMD_GET_DISPLAY_INFO, FLAG_FENCE, 77));
    assert_eq!(&answer[4..16], &[1, 0, 0, 0, 77, 0, 0, 0, 0, 0, 0, 0]);
}

/// A renderer whose fences retire when the test says.
#[derive(Default)]
struct FakeState {
    fences: Vec<u64>,
    retire: usize,
    submitted: Vec<u32>,
}

struct Fake(Arc<Mutex<FakeState>>);

impl Renderer for Fake {
    fn description(&self) -> String {
        "fake".into()
    }
    fn capsets(&self) -> Vec<Capset> {
        vec![Capset {
            id: 1,
            max_version: 1,
            max_size: 8,
        }]
    }
    fn fill_capset(&mut self, _id: u32, _version: u32, out: &mut [u8]) {
        out.fill(0xcc);
    }
    fn create_context(&mut self, _context: u32, _name: &[u8]) -> RendererResult<()> {
        Ok(())
    }
    fn destroy_context(&mut self, _context: u32) {}
    fn attach_resource(&mut self, _context: u32, _resource: u32) {}
    fn detach_resource(&mut self, _context: u32, _resource: u32) {}
    fn create_resource(&mut self, _resource: &Resource3d) -> RendererResult<()> {
        Ok(())
    }
    fn destroy_resource(&mut self, _resource: u32) {}
    unsafe fn attach_backing(&mut self, _r: u32, _b: Vec<HostSlice>) -> RendererResult<()> {
        Ok(())
    }
    fn detach_backing(&mut self, _resource: u32) {}
    fn transfer_to_host(&mut self, _t: &Transfer) -> RendererResult<()> {
        Ok(())
    }
    fn transfer_from_host(&mut self, _t: &Transfer) -> RendererResult<()> {
        Ok(())
    }
    fn submit(&mut self, _context: u32, commands: &mut [u32]) -> RendererResult<()> {
        self.0.lock().unwrap().submitted.extend_from_slice(commands);
        Ok(())
    }
    fn create_fence(&mut self, fence: u64, _context: u32, _t: Timeline) -> RendererResult<()> {
        self.0.lock().unwrap().fences.push(fence);
        Ok(())
    }
    fn poll(&mut self) -> Vec<(Timeline, u64)> {
        let mut s = self.0.lock().unwrap();
        let retire = s.retire.min(s.fences.len());
        s.retire = 0;
        s.fences
            .drain(..retire)
            .map(|f| (Timeline::Device, f))
            .collect()
    }
    fn read(&mut self, _: u32, _: Rect, out: &mut [u8], _: u32) -> RendererResult<()> {
        out.fill(7);
        Ok(())
    }
    fn cursor_image(&mut self, _resource: u32) -> Option<(u32, u32, Vec<u8>)> {
        None
    }
    fn reset(&mut self) {}
}

#[test]
fn answers_fences_once_the_renderer_retires_them() {
    let state = Arc::new(Mutex::new(FakeState::default()));
    let fake = state.clone();
    let mut m = machine(Some(Box::new(move || {
        Ok(Box::new(Fake(fake)) as Box<dyn Renderer>)
    })));
    assert!(m.gpu.has_3d());
    let mut capsets = [0u8; 4];
    m.gpu.read_config(12, &mut capsets);
    assert_eq!(u32::from_le_bytes(capsets), 1);

    let mut r = header(CMD_GET_CAPSET, 0, 0);
    r.extend(words(&[1, 1]));
    let answer = m.send(&r);
    assert_eq!(&answer[0..4], &RESP_OK_CAPSET.to_le_bytes());
    assert_eq!(&answer[HEADER..], &[0xcc; 8]);

    let mut submit = header(CMD_SUBMIT_3D, FLAG_FENCE, 5);
    submit.extend(words(&[8, 0, 0xdead, 0xbeef]));
    m.send_at(&submit, 1);
    let mut second = header(CMD_SUBMIT_3D, FLAG_FENCE, 6);
    second.extend(words(&[4, 0, 0xf00d]));
    m.send_at(&second, 2);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(m.control.take_used(), None, "held until the fence retires");
    assert_eq!(state.lock().unwrap().submitted, [0xdead, 0xbeef, 0xf00d]);
    assert_eq!(state.lock().unwrap().fences, [5, 6]);

    state.lock().unwrap().retire = 1;
    assert!(wait_used(&mut m.control).is_some());
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(m.control.take_used(), None, "the second still waits");
    state.lock().unwrap().retire = 1;
    assert!(wait_used(&mut m.control).is_some());

    // A 3D scanout is read back through the renderer.
    m.send_ok(
        CMD_RESOURCE_CREATE_3D,
        &[9, 2, format::R8G8B8A8, 0, 2, 2, 1, 1, 0, 0, 0, 0],
    );
    m.send_ok(CMD_SET_SCANOUT, &[0, 0, 2, 2, 0, 9]);
    m.send_ok(CMD_RESOURCE_FLUSH, &[0, 0, 2, 2, 9, 0]);
    assert_eq!(m.frame(1).3, vec![7; 16]);
}

#[test]
fn a_reset_forgets_everything() {
    let mut m = machine(None);
    m.send_ok(CMD_RESOURCE_CREATE_2D, &[1, format::B8G8R8X8, 4, 4]);
    m.gpu.reset();
    // A fresh start: the same id is free again.
    m.gpu.activate(Activation {
        memory: m.memory.clone(),
        queues: vec![
            Queue::new(m.memory.clone(), config(16)),
            Queue::new(m.memory.clone(), cursor_config()),
        ],
        interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
        features: F_VERSION_1,
    });
    m.control = Driver::new(m.memory.clone(), 16);
    m.memory.fill(RAM_BASE, 0x3000, 0).unwrap();
    m.send_ok(CMD_RESOURCE_CREATE_2D, &[1, format::B8G8R8X8, 4, 4]);
}

// ---- Venus: blobs, the host-visible window, context init, rings ----------

use crate_core::gpu::{
    BLOB_FLAG_MAPPABLE, BLOB_MEM_GUEST, BLOB_MEM_HOST3D, BLOB_MEM_HOST3D_GUEST, Blob, BlobMap,
    CAPSET_VENUS, CAPSET_VIRGL, MAP_CACHE_CACHED,
};
use crate_core::window::WindowBackend;
use std::collections::HashSet;
use std::sync::atomic::AtomicU64;

const WINDOW_BASE: u64 = 0xe_0000_0000;
const WINDOW_LEN: u64 = 1 << 20;
const VENUS: u64 = F_VERSION_1 | F_VIRGL | F_RESOURCE_BLOB | F_CONTEXT_INIT;

/// A renderer with virgl and Venus capability sets, whose blobs are host
/// memory it owns.
#[derive(Default)]
struct VenusState {
    contexts: HashMap<u32, u32>,
    blobs: HashMap<u32, Box<[u8]>>,
    mapped: HashSet<u32>,
    calls: Vec<String>,
    fences: Vec<(Timeline, u64)>,
    /// What the next poll reports.
    retire: Vec<(Timeline, u64)>,
    /// Every fence retires at the next poll.
    auto_retire: bool,
    resets: usize,
    /// How much of a blob the next map shows, when less than its size: a
    /// virgl blob's size is the guest's word, its mapping the buffer's.
    map_len: Option<u64>,
}

struct VenusFake(Arc<Mutex<VenusState>>);

impl Renderer for VenusFake {
    fn description(&self) -> String {
        "venus fake".into()
    }
    fn capsets(&self) -> Vec<Capset> {
        vec![
            Capset {
                id: CAPSET_VIRGL,
                max_version: 1,
                max_size: 8,
            },
            Capset {
                id: CAPSET_VENUS,
                max_version: 0,
                max_size: 16,
            },
        ]
    }
    fn fill_capset(&mut self, _id: u32, _version: u32, out: &mut [u8]) {
        out.fill(0xcc);
    }
    fn create_context(&mut self, context: u32, _name: &[u8]) -> RendererResult<()> {
        self.0.lock().unwrap().contexts.insert(context, 0);
        Ok(())
    }
    fn create_context_of(&mut self, context: u32, capset: u32, _name: &[u8]) -> RendererResult<()> {
        self.0.lock().unwrap().contexts.insert(context, capset);
        Ok(())
    }
    fn destroy_context(&mut self, context: u32) {
        self.0.lock().unwrap().contexts.remove(&context);
    }
    fn attach_resource(&mut self, _context: u32, _resource: u32) {}
    fn detach_resource(&mut self, _context: u32, _resource: u32) {}
    fn create_resource(&mut self, _resource: &Resource3d) -> RendererResult<()> {
        Ok(())
    }
    fn destroy_resource(&mut self, resource: u32) {
        let mut s = self.0.lock().unwrap();
        if s.mapped.contains(&resource) {
            s.calls.push(format!("destroyed {resource} while mapped"));
        }
        s.blobs.remove(&resource);
        s.calls.push(format!("destroy {resource}"));
    }
    unsafe fn attach_backing(&mut self, _r: u32, _b: Vec<HostSlice>) -> RendererResult<()> {
        Ok(())
    }
    fn detach_backing(&mut self, _resource: u32) {}
    unsafe fn create_blob(&mut self, blob: &Blob, backing: Vec<HostSlice>) -> RendererResult<()> {
        let mut s = self.0.lock().unwrap();
        if blob.mem != BLOB_MEM_GUEST && !s.contexts.contains_key(&blob.context) {
            return Err(format!("no context {}", blob.context));
        }
        if blob.size > 1 << 20 {
            return Err("too big for a fake".into());
        }
        let mut memory = vec![0u8; blob.size as usize].into_boxed_slice();
        memory[0] = blob.id as u8;
        s.blobs.insert(blob.id, memory);
        s.calls
            .push(format!("blob {} with {} pieces", blob.id, backing.len()));
        Ok(())
    }
    fn map_blob(&mut self, resource: u32) -> RendererResult<BlobMap> {
        let mut s = self.0.lock().unwrap();
        if s.mapped.contains(&resource) {
            return Err("mapped twice".into());
        }
        let shown = s.map_len.unwrap_or(u64::MAX);
        let memory = s.blobs.get_mut(&resource).ok_or("no blob")?;
        let len = (memory.len() as u64).min(shown);
        let map = BlobMap {
            ptr: memory.as_mut_ptr(),
            len,
            caching: MAP_CACHE_CACHED,
        };
        s.mapped.insert(resource);
        s.calls.push(format!("map {resource}"));
        Ok(map)
    }
    fn unmap_blob(&mut self, resource: u32) {
        let mut s = self.0.lock().unwrap();
        s.mapped.remove(&resource);
        s.calls.push(format!("unmap {resource}"));
    }
    fn transfer_to_host(&mut self, _t: &Transfer) -> RendererResult<()> {
        Ok(())
    }
    fn transfer_from_host(&mut self, _t: &Transfer) -> RendererResult<()> {
        Ok(())
    }
    fn submit(&mut self, _context: u32, _commands: &mut [u32]) -> RendererResult<()> {
        Ok(())
    }
    fn create_fence(
        &mut self,
        fence: u64,
        _context: u32,
        timeline: Timeline,
    ) -> RendererResult<()> {
        self.0.lock().unwrap().fences.push((timeline, fence));
        Ok(())
    }
    fn poll(&mut self) -> Vec<(Timeline, u64)> {
        let mut s = self.0.lock().unwrap();
        if s.auto_retire {
            return std::mem::take(&mut s.fences);
        }
        std::mem::take(&mut s.retire)
    }
    fn read(&mut self, _: u32, _: Rect, out: &mut [u8], _: u32) -> RendererResult<()> {
        out.fill(7);
        Ok(())
    }
    fn cursor_image(&mut self, _resource: u32) -> Option<(u32, u32, Vec<u8>)> {
        None
    }
    fn reset(&mut self) {
        let mut s = self.0.lock().unwrap();
        s.resets += 1;
        s.contexts.clear();
        s.calls.push("reset".into());
    }
}

/// A CPU backend whose unmappings settle when the test says.
#[derive(Default)]
struct SlowCpus {
    fences: AtomicU64,
    settled: AtomicU64,
}

impl WindowBackend for SlowCpus {
    fn map(&self, _gpa: u64, _host: *mut u8, _len: u64) -> crate_core::Result<()> {
        Ok(())
    }
    fn unmap(&self, _gpa: u64, _len: u64) {}
    fn fence(&self) -> u64 {
        self.fences.fetch_add(1, Ordering::SeqCst) + 1
    }
    fn settled(&self, ticket: u64) -> bool {
        self.settled.load(Ordering::SeqCst) >= ticket
    }
}

struct Venus {
    m: Machine,
    state: Arc<Mutex<VenusState>>,
    window: Arc<HostWindow>,
}

/// A GPU with the Venus fake and a window, the driver having accepted
/// `features`.
fn venus(features: u64) -> Venus {
    venus_with(features, true)
}

fn venus_with(features: u64, venus_renderer: bool) -> Venus {
    let memory = memory();
    let screen = Arc::new(Screen::default());
    screen.active.store(true, Ordering::Relaxed);
    let state = Arc::new(Mutex::new(VenusState::default()));
    let fake = state.clone();
    let renderer: RendererFactory = if venus_renderer {
        Box::new(move || Ok(Box::new(VenusFake(fake)) as Box<dyn Renderer>))
    } else {
        Box::new(move || {
            Ok(Box::new(Fake(Arc::new(Mutex::new(FakeState::default())))) as Box<dyn Renderer>)
        })
    };
    let window = HostWindow::new(WINDOW_BASE, WINDOW_LEN).unwrap();
    let mut gpu = Gpu::new(GpuConfig {
        modes: vec![Mode::new(800, 600)],
        sink: screen.clone(),
        renderer: Some(renderer),
        window: Some(window.clone()),
    })
    .unwrap();
    gpu.activate(Activation {
        memory: memory.clone(),
        queues: vec![
            Queue::new(memory.clone(), config(16)),
            Queue::new(memory.clone(), cursor_config()),
        ],
        interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
        features,
    });
    Venus {
        m: Machine {
            gpu,
            control: Driver::new(memory.clone(), 16),
            cursor: Driver::at(memory.clone(), cursor_config()),
            memory,
            screen,
        },
        state,
        window,
    }
}

/// A request header naming a context and a ring.
fn header_on(kind: u32, flags: u32, fence: u64, context: u32, ring: u8) -> Vec<u8> {
    let mut h = header(kind, flags, fence);
    h[16..20].copy_from_slice(&context.to_le_bytes());
    h[20] = ring;
    h
}

fn status(answer: &[u8]) -> u32 {
    u32::from_le_bytes(answer[0..4].try_into().unwrap())
}

impl Venus {
    fn ask(&mut self, r: &[u8]) -> u32 {
        status(&self.m.send(r))
    }

    fn context(&mut self, id: u32, capset: u32) -> u32 {
        let mut r = header_on(CMD_CTX_CREATE, 0, 0, id, 0);
        r.extend(words(&[4, capset]));
        r.extend(b"test");
        r.resize(r.len() + 60, 0);
        self.ask(&r)
    }

    fn blob(&mut self, id: u32, context: u32, mem: u32, flags: u32, size: u64) -> u32 {
        let mut r = header_on(CMD_RESOURCE_CREATE_BLOB, 0, 0, context, 0);
        r.extend(words(&[id, mem, flags, 0]));
        r.extend(7u64.to_le_bytes());
        r.extend(size.to_le_bytes());
        self.ask(&r)
    }

    fn map(&mut self, id: u32, offset: u64) -> Vec<u8> {
        let mut r = header(CMD_RESOURCE_MAP_BLOB, 0, 0);
        r.extend(words(&[id, 0]));
        r.extend(offset.to_le_bytes());
        self.m.send(&r)
    }

    fn unmap(&mut self, id: u32) -> u32 {
        let mut r = header(CMD_RESOURCE_UNMAP_BLOB, 0, 0);
        r.extend(words(&[id, 0]));
        self.ask(&r)
    }

    fn calls(&self) -> Vec<String> {
        self.state.lock().unwrap().calls.clone()
    }
}

#[test]
fn blobs_context_init_and_the_window_come_only_with_venus() {
    let v = venus_with(F_VERSION_1, false);
    assert!(v.m.gpu.has_3d());
    assert!(!v.m.gpu.has_blobs(), "virgl alone: no blobs");
    assert_eq!(v.m.gpu.features() & (F_RESOURCE_BLOB | F_CONTEXT_INIT), 0);
    assert_eq!(v.m.gpu.shared_memory(SHM_HOST_VISIBLE), None);

    let no_window = Gpu::new(GpuConfig {
        modes: vec![Mode::new(800, 600)],
        sink: Arc::new(Screen::default()),
        renderer: Some(Box::new(|| {
            Ok(Box::new(VenusFake(Default::default())) as Box<dyn Renderer>)
        })),
        window: None,
    })
    .unwrap();
    assert!(!no_window.has_blobs(), "Venus without a window: no blobs");

    let v = venus(VENUS);
    assert!(v.m.gpu.has_blobs());
    let f = v.m.gpu.features();
    assert_eq!(
        f & (F_RESOURCE_BLOB | F_CONTEXT_INIT | F_VIRGL),
        F_RESOURCE_BLOB | F_CONTEXT_INIT | F_VIRGL
    );
    assert_eq!(
        v.m.gpu.shared_memory(SHM_HOST_VISIBLE),
        Some((WINDOW_BASE, WINDOW_LEN))
    );
    assert_eq!(v.m.gpu.shared_memory(0), None);
    assert_eq!(v.m.gpu.shared_memory(2), None);
}

#[test]
fn contexts_take_the_capability_set_they_name() {
    let mut v = venus(VENUS);
    assert_eq!(v.context(1, CAPSET_VENUS), RESP_OK_NODATA);
    assert_eq!(v.context(2, 0), RESP_OK_NODATA);
    assert_eq!(
        v.context(3, 9),
        RESP_ERR_INVALID_PARAMETER,
        "no capability set 9"
    );
    assert_eq!(
        v.context(4, CAPSET_VENUS | 0x100),
        RESP_OK_NODATA,
        "only the low 8 bits count"
    );
    let contexts = v.state.lock().unwrap().contexts.clone();
    assert_eq!(contexts.get(&1), Some(&CAPSET_VENUS));
    assert_eq!(contexts.get(&2), Some(&0), "zero: the device's choice");
    assert_eq!(contexts.get(&3), None);
    assert_eq!(contexts.get(&4), Some(&CAPSET_VENUS));

    // A driver that did not accept context init gets the plain context.
    let mut old = venus(F_VERSION_1 | F_VIRGL);
    assert_eq!(old.context(1, CAPSET_VENUS), RESP_OK_NODATA);
    assert_eq!(old.state.lock().unwrap().contexts.get(&1), Some(&0));
}

#[test]
fn blobs_map_into_the_window_and_unmap() {
    let mut v = venus(VENUS);
    v.context(1, CAPSET_VENUS);
    assert_eq!(
        v.blob(10, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x3000),
        RESP_OK_NODATA
    );
    let answer = v.map(10, 0x2000);
    assert_eq!(status(&answer), RESP_OK_MAP_INFO);
    assert_eq!(
        &answer[HEADER..HEADER + 8],
        &[MAP_CACHE_CACHED as u8, 0, 0, 0, 0, 0, 0, 0]
    );

    // The guest's CPUs reach the blob's memory there, and only they do.
    let memory = GuestMemory::with_windows(Vec::new(), vec![v.window.clone()]).unwrap();
    let host = memory.cpu_range(WINDOW_BASE + 0x2000, 8).unwrap();
    // SAFETY: the fake's blob memory, mapped.
    assert_eq!(unsafe { *host }, 10, "the blob's first byte");
    assert!(
        memory.cpu_range(WINDOW_BASE + 0x5000, 1).is_err(),
        "past the blob"
    );
    assert!(v.m.memory.host_range(WINDOW_BASE + 0x2000, 8).is_err());

    assert_eq!(
        status(&v.map(10, 0x8000)),
        RESP_ERR_INVALID_PARAMETER,
        "mapped twice"
    );
    assert_eq!(
        status(&v.map(99, 0x8000)),
        RESP_ERR_INVALID_RESOURCE_ID,
        "no such resource"
    );
    assert_eq!(
        v.blob(11, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x2000),
        RESP_OK_NODATA
    );
    assert_eq!(
        status(&v.map(11, WINDOW_LEN)),
        RESP_ERR_INVALID_PARAMETER,
        "outside"
    );
    assert_eq!(
        status(&v.map(11, WINDOW_LEN - 0x1000)),
        RESP_ERR_INVALID_PARAMETER,
        "runs past the end"
    );
    assert_eq!(
        status(&v.map(11, 0x8800)),
        RESP_ERR_INVALID_PARAMETER,
        "unaligned"
    );
    assert_eq!(
        status(&v.map(11, 0x3000)),
        RESP_ERR_INVALID_PARAMETER,
        "overlaps blob 10"
    );
    assert!(
        !v.state.lock().unwrap().mapped.contains(&11),
        "a refused mapping is undone"
    );
    assert_eq!(status(&v.map(11, 0x8000)), RESP_OK_MAP_INFO);

    assert_eq!(v.blob(12, 1, BLOB_MEM_HOST3D, 0, 0x1000), RESP_OK_NODATA);
    assert_eq!(
        status(&v.map(12, 0x20000)),
        RESP_ERR_INVALID_PARAMETER,
        "not mappable"
    );

    assert_eq!(v.unmap(10), RESP_OK_NODATA);
    assert!(
        memory.cpu_range(WINDOW_BASE + 0x2000, 8).is_err(),
        "gone from the window"
    );
    assert_eq!(
        v.unmap(10),
        RESP_ERR_INVALID_PARAMETER,
        "not mapped any more"
    );
    assert_eq!(v.unmap(12), RESP_ERR_INVALID_PARAMETER, "never mapped");
    assert_eq!(v.unmap(99), RESP_ERR_INVALID_RESOURCE_ID);
    // Unmapped, it maps again, here or elsewhere.
    assert_eq!(status(&v.map(10, 0x40000)), RESP_OK_MAP_INFO);
    let calls = v.calls();
    assert!(calls.contains(&"unmap 10".to_string()));
    assert!(
        !calls.iter().any(|c| c.contains("while mapped")),
        "{calls:?}"
    );
}

#[test]
fn bad_blobs_are_refused() {
    let mut v = venus(VENUS);
    v.context(1, CAPSET_VENUS);
    let bad = |v: &mut Venus, id, mem, flags, size| v.blob(id, 1, mem, flags, size);
    assert_eq!(
        bad(&mut v, 0, BLOB_MEM_HOST3D, 1, 0x1000),
        RESP_ERR_INVALID_RESOURCE_ID,
        "id 0"
    );
    assert_eq!(
        bad(&mut v, 5, 0, 1, 0x1000),
        RESP_ERR_INVALID_PARAMETER,
        "no memory kind"
    );
    assert_eq!(
        bad(&mut v, 5, 9, 1, 0x1000),
        RESP_ERR_INVALID_PARAMETER,
        "unknown memory kind"
    );
    assert_eq!(
        bad(&mut v, 5, BLOB_MEM_HOST3D, 1, 0),
        RESP_ERR_INVALID_PARAMETER,
        "empty"
    );
    assert_eq!(
        bad(&mut v, 5, BLOB_MEM_HOST3D, 1, 1 << 40),
        RESP_ERR_INVALID_PARAMETER,
        "huge"
    );
    assert_eq!(
        bad(&mut v, 5, BLOB_MEM_HOST3D, 0x80, 0x1000),
        RESP_ERR_INVALID_PARAMETER,
        "unknown flag"
    );
    assert_eq!(
        v.blob(5, 2, BLOB_MEM_HOST3D, 1, 0x1000),
        RESP_ERR_INVALID_PARAMETER,
        "no such context"
    );
    assert_eq!(bad(&mut v, 5, BLOB_MEM_HOST3D, 1, 0x1000), RESP_OK_NODATA);
    assert_eq!(
        bad(&mut v, 5, BLOB_MEM_HOST3D, 1, 0x1000),
        RESP_ERR_INVALID_RESOURCE_ID,
        "taken"
    );

    // A host blob takes no guest memory; a guest blob's must be RAM.
    let mut r = header_on(CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
    r.extend(words(&[6, BLOB_MEM_HOST3D, 1, 1]));
    r.extend(0u64.to_le_bytes());
    r.extend(0x1000u64.to_le_bytes());
    r.extend((DATA + 0x8000).to_le_bytes());
    r.extend(words(&[0x1000, 0]));
    assert_eq!(
        v.ask(&r),
        RESP_ERR_INVALID_PARAMETER,
        "a host blob with guest memory"
    );
    r[24 + 4..24 + 8].copy_from_slice(&BLOB_MEM_GUEST.to_le_bytes());
    assert_eq!(v.ask(&r), RESP_OK_NODATA, "a guest blob");
    assert_eq!(
        status(&v.map(6, 0)),
        RESP_ERR_INVALID_PARAMETER,
        "guest blobs are not mapped"
    );
    let mut r = header_on(CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
    r.extend(words(&[7, BLOB_MEM_HOST3D_GUEST, 1, 1]));
    r.extend(0u64.to_le_bytes());
    r.extend(0x1000u64.to_le_bytes());
    r.extend(0x10u64.to_le_bytes());
    r.extend(words(&[0x1000, 0]));
    assert_eq!(
        v.ask(&r),
        RESP_ERR_INVALID_PARAMETER,
        "backing that is not RAM"
    );
    let mut r = header_on(CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
    r.extend(words(&[7, BLOB_MEM_HOST3D_GUEST, 1, 3]));
    r.extend(0u64.to_le_bytes());
    r.extend(0x1000u64.to_le_bytes());
    assert_eq!(
        v.ask(&r),
        RESP_ERR_INVALID_PARAMETER,
        "fewer entries than it says"
    );

    // Without RESOURCE_BLOB accepted, none of it is there.
    let mut old = venus(F_VERSION_1 | F_VIRGL);
    old.context(1, 0);
    assert_eq!(old.blob(5, 1, BLOB_MEM_HOST3D, 1, 0x1000), RESP_ERR_UNSPEC);
    assert_eq!(status(&old.map(5, 0)), RESP_ERR_UNSPEC);
    assert_eq!(old.unmap(5), RESP_ERR_UNSPEC);
}

#[test]
fn an_unmapped_blob_lives_until_the_cpus_let_go_and_the_queue_waits_meanwhile() {
    let mut v = venus(VENUS);
    let cpus = Arc::new(SlowCpus::default());
    v.window.attach(cpus.clone()).unwrap();
    v.context(1, CAPSET_VENUS);
    v.blob(10, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x1000);
    assert_eq!(status(&v.map(10, 0)), RESP_OK_MAP_INFO);
    assert_eq!(v.unmap(10), RESP_OK_NODATA);
    assert_eq!(v.window.mappings(), 0, "out of the window at once");
    assert!(
        !v.calls().contains(&"unmap 10".to_string()),
        "but its memory stays"
    );

    // Meanwhile the next command waits: it might free the blob.
    let mut unref = header(CMD_RESOURCE_UNREF, 0, 0);
    unref.extend(words(&[10, 0]));
    v.m.send_at(&unref, 1);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        v.m.control.take_used(),
        None,
        "held while the CPUs catch up"
    );
    assert!(!v.calls().contains(&"destroy 10".to_string()));

    cpus.settled.store(1, Ordering::SeqCst);
    assert!(
        wait_used(&mut v.m.control).is_some(),
        "answered once they have"
    );
    let calls = v.calls();
    let unmapped = calls.iter().position(|c| c == "unmap 10").unwrap();
    let destroyed = calls.iter().position(|c| c == "destroy 10").unwrap();
    assert!(unmapped < destroyed, "{calls:?}");
}

#[test]
fn freeing_a_mapped_blob_waits_for_the_cpus_too() {
    let mut v = venus(VENUS);
    let cpus = Arc::new(SlowCpus::default());
    v.window.attach(cpus.clone()).unwrap();
    v.context(1, CAPSET_VENUS);
    v.blob(10, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x1000);
    assert_eq!(status(&v.map(10, 0)), RESP_OK_MAP_INFO);
    let mut unref = header(CMD_RESOURCE_UNREF, 0, 0);
    unref.extend(words(&[10, 0]));
    assert_eq!(v.ask(&unref), RESP_OK_NODATA);
    assert_eq!(v.window.mappings(), 0);
    std::thread::sleep(Duration::from_millis(20));
    assert!(!v.calls().contains(&"destroy 10".to_string()));
    cpus.settled.store(1, Ordering::SeqCst);
    v.m.send(&header(CMD_GET_DISPLAY_INFO, 0, 0));
    let calls = v.calls();
    assert!(
        calls.ends_with(&["unmap 10".into(), "destroy 10".into()]),
        "{calls:?}"
    );
}

#[test]
fn fences_on_two_rings_retire_on_their_own_each_in_order() {
    let mut v = venus(VENUS);
    v.context(1, CAPSET_VENUS);
    let ring = |r| Timeline::Ring {
        context: 1,
        ring: r,
    };
    let flags = FLAG_FENCE | FLAG_INFO_RING_IDX;
    for (slot, (fence, r)) in [(1u64, 0u8), (2, 1), (3, 0), (4, 1)]
        .into_iter()
        .enumerate()
    {
        let mut submit = header_on(CMD_SUBMIT_3D, flags, fence, 1, r);
        submit.extend(words(&[4, 0, 0xabcd]));
        v.m.send_at(&submit, slot as u64 + 1);
    }
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        v.state.lock().unwrap().fences,
        [(ring(0), 1), (ring(1), 2), (ring(0), 3), (ring(1), 4)]
    );
    let answered = |v: &mut Venus| {
        let mut fences = Vec::new();
        while wait_short(&mut v.m.control).is_some() {}
        for slot in 1..=4u64 {
            let mut a = [0u8; HEADER];
            v.m.memory.read(ANSWER + 0x2000 * slot, &mut a).unwrap();
            if status(&a) == RESP_OK_NODATA {
                fences.push(u64::from_le_bytes(a[8..16].try_into().unwrap()));
            }
        }
        fences
    };
    assert!(answered(&mut v).is_empty(), "nothing retired yet");
    // Ring 1's second fence retires its first; ring 0 keeps waiting.
    v.state.lock().unwrap().retire = vec![(ring(1), 4)];
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(answered(&mut v), [2, 4]);
    v.state.lock().unwrap().retire = vec![(ring(0), 1)];
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(answered(&mut v), [1, 2, 4]);
    v.state.lock().unwrap().retire = vec![(ring(0), 3)];
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(answered(&mut v), [1, 2, 3, 4]);

    // Without context init accepted, a ring index means the device's
    // timeline.
    let mut old = venus(F_VERSION_1 | F_VIRGL);
    let mut submit = header_on(CMD_SUBMIT_3D, flags, 9, 1, 3);
    submit.extend(words(&[4, 0, 1]));
    old.m.send_at(&submit, 1);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(old.state.lock().unwrap().fences, [(Timeline::Device, 9)]);
}

/// Takes what the device returned, waiting a little.
fn wait_short(driver: &mut Driver) -> Option<(u16, u32)> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(5) {
        if let Some(used) = driver.take_used() {
            return Some(used);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    None
}

#[test]
fn a_reset_frees_every_context_resource_and_mapping() {
    let mut v = venus(VENUS);
    v.context(1, CAPSET_VENUS);
    v.context(2, CAPSET_VIRGL);
    v.blob(10, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x1000);
    v.blob(11, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x1000);
    assert_eq!(status(&v.map(10, 0)), RESP_OK_MAP_INFO);
    assert_eq!(v.window.mappings(), 1);
    v.m.gpu.reset();
    assert_eq!(v.window.mappings(), 0);
    let s = v.state.lock().unwrap();
    assert_eq!(s.resets, 1);
    assert!(s.mapped.is_empty(), "{:?}", s.calls);
    assert!(s.blobs.is_empty(), "{:?}", s.calls);
    assert!(s.contexts.is_empty());
    assert!(
        !s.calls.iter().any(|c| c.contains("while mapped")),
        "{:?}",
        s.calls
    );
}

#[test]
fn a_reset_with_cpus_behind_returns_at_once_and_frees_later() {
    let mut v = venus(VENUS);
    let cpus = Arc::new(SlowCpus::default());
    v.window.attach(cpus.clone()).unwrap();
    v.context(1, CAPSET_VENUS);
    v.blob(10, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x1000);
    assert_eq!(status(&v.map(10, 0)), RESP_OK_MAP_INFO);
    // A CPU resets the device, and must not wait for the CPUs.
    v.m.gpu.reset();
    assert_eq!(v.window.mappings(), 0);
    assert_eq!(
        v.state.lock().unwrap().resets,
        0,
        "the renderer waits for the CPUs"
    );
    cpus.settled.store(1, Ordering::SeqCst);
    let start = Instant::now();
    while v.state.lock().unwrap().resets == 0 && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let s = v.state.lock().unwrap();
    assert_eq!(s.resets, 1);
    assert!(s.mapped.is_empty() && s.blobs.is_empty(), "{:?}", s.calls);
}

#[test]
fn a_blob_on_the_scanout_shows_its_guest_memory() {
    let mut v = venus(VENUS);
    v.context(1, CAPSET_VENUS);
    // A 2x2 guest blob, stride 16, one row of padding before it.
    let at = DATA + 0x8000;
    v.m.memory
        .write(
            at,
            &[0u8; 16]
                .iter()
                .copied()
                .chain([
                    1, 2, 3, 0, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 8, 9, 0, 10, 11, 12, 0,
                ])
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let mut r = header_on(CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
    r.extend(words(&[20, BLOB_MEM_GUEST, 0, 1]));
    r.extend(0u64.to_le_bytes());
    r.extend(48u64.to_le_bytes());
    r.extend(at.to_le_bytes());
    r.extend(words(&[48, 0]));
    assert_eq!(v.ask(&r), RESP_OK_NODATA);
    let scanout = |format: u32, stride: u32, offset: u32| {
        let mut r = header(CMD_SET_SCANOUT_BLOB, 0, 0);
        r.extend(words(&[0, 0, 2, 2, 0, 20, 2, 2, format, 0]));
        r.extend(words(&[stride, 0, 0, 0, offset, 0, 0, 0]));
        r
    };
    assert_eq!(v.ask(&scanout(format::B8G8R8X8, 16, 16)), RESP_OK_NODATA);
    v.m.send_ok(CMD_RESOURCE_FLUSH, &[0, 0, 2, 2, 20, 0]);
    let (w, h, _, pixels) = v.m.frame(1);
    assert_eq!((w, h), (2, 2));
    // B, G, R, X in memory; R, G, B, A on screen.
    assert_eq!(
        pixels,
        [3, 2, 1, 255, 6, 5, 4, 255, 9, 8, 7, 255, 12, 11, 10, 255]
    );

    assert_eq!(
        v.ask(&scanout(format::B8G8R8X8, 4, 16)),
        RESP_ERR_INVALID_PARAMETER,
        "stride too small"
    );
    assert_eq!(
        v.ask(&scanout(format::B8G8R8X8, 16, 32)),
        RESP_ERR_INVALID_PARAMETER,
        "past its end"
    );
    assert_eq!(
        v.ask(&scanout(999, 16, 16)),
        RESP_ERR_INVALID_PARAMETER,
        "format"
    );
    let mut r = scanout(format::B8G8R8X8, 16, 16);
    r[HEADER + 20..HEADER + 24].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(v.ask(&r), RESP_ERR_INVALID_RESOURCE_ID);
    let mut off = scanout(format::B8G8R8X8, 16, 16);
    off[HEADER + 20..HEADER + 24].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(v.ask(&off), RESP_OK_NODATA, "resource 0 turns it off");
}

#[test]
fn a_blob_scanout_shows_only_its_own_mapping() {
    let mut v = venus(VENUS);
    v.context(1, CAPSET_VENUS);
    // Blob 30 claims two pages and maps one; blob 31 is mapped right after.
    v.state.lock().unwrap().map_len = Some(0x1000);
    assert_eq!(
        v.blob(30, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x2000),
        RESP_OK_NODATA
    );
    assert_eq!(status(&v.map(30, 0)), RESP_OK_MAP_INFO);
    v.state.lock().unwrap().map_len = None;
    assert_eq!(
        v.blob(31, 1, BLOB_MEM_HOST3D, BLOB_FLAG_MAPPABLE, 0x1000),
        RESP_OK_NODATA
    );
    v.state
        .lock()
        .unwrap()
        .blobs
        .get_mut(&31)
        .unwrap()
        .fill(0xab);
    assert_eq!(status(&v.map(31, 0x1000)), RESP_OK_MAP_INFO);

    // 2x2 from blob 30's second page: inside what it claims, past its mapping.
    let mut r = header(CMD_SET_SCANOUT_BLOB, 0, 0);
    r.extend(words(&[0, 0, 2, 2, 0, 30, 2, 2, format::B8G8R8X8, 0]));
    r.extend(words(&[16, 0, 0, 0, 0x1000, 0, 0, 0]));
    assert_eq!(v.ask(&r), RESP_OK_NODATA);
    v.m.send_ok(CMD_RESOURCE_FLUSH, &[0, 0, 2, 2, 30, 0]);
    let (_, _, _, pixels) = v.m.frame(1);
    assert!(
        pixels.chunks(4).all(|p| p[..3] == [0, 0, 0]),
        "none of blob 31's memory: {pixels:?}"
    );
}

/// A small, repeatable source of noise.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn malformed_commands_get_answers_never_panics() {
    let mut v = venus(VENUS);
    v.state.lock().unwrap().auto_retire = true;
    v.context(1, CAPSET_VENUS);
    let kinds = [
        CMD_GET_DISPLAY_INFO,
        CMD_RESOURCE_CREATE_2D,
        CMD_RESOURCE_UNREF,
        CMD_SET_SCANOUT,
        CMD_RESOURCE_FLUSH,
        CMD_TRANSFER_TO_HOST_2D,
        CMD_RESOURCE_ATTACH_BACKING,
        CMD_RESOURCE_DETACH_BACKING,
        CMD_GET_CAPSET_INFO,
        CMD_GET_CAPSET,
        CMD_GET_EDID,
        CMD_RESOURCE_CREATE_BLOB,
        CMD_SET_SCANOUT_BLOB,
        CMD_CTX_CREATE,
        CMD_CTX_DESTROY,
        CMD_CTX_ATTACH_RESOURCE,
        CMD_CTX_DETACH_RESOURCE,
        CMD_RESOURCE_CREATE_3D,
        CMD_TRANSFER_TO_HOST_3D,
        CMD_TRANSFER_FROM_HOST_3D,
        CMD_SUBMIT_3D,
        CMD_RESOURCE_MAP_BLOB,
        CMD_RESOURCE_UNMAP_BLOB,
        0x0123,
        0xffff_ffff,
    ];
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    for round in 0..3000 {
        let kind = kinds[noise.next() as usize % kinds.len()];
        let flags = (noise.next() & 3) as u32;
        let mut r = header_on(
            kind,
            flags,
            round,
            (noise.next() % 4) as u32,
            noise.next() as u8,
        );
        let len = noise.next() as usize % 0xe0;
        for _ in 0..len {
            // Small numbers, so ids and sizes are sometimes right.
            let byte = match noise.next() % 4 {
                0 => noise.next() as u8,
                _ => (noise.next() % 4) as u8,
            };
            r.push(byte);
        }
        // Answer buffers are 0x1000 apart, and capability sets fit.
        let answer = v.m.send(&r);
        assert!(answer.len() >= HEADER, "round {round}: {kind:#x}");
        let s = status(&answer);
        assert!(
            (0x1100..=0x1106).contains(&s) || (0x1200..=0x1205).contains(&s),
            "round {round}: {kind:#x} answered {s:#x}"
        );
    }
    // And it still works.
    assert_eq!(v.context(9, CAPSET_VENUS), RESP_OK_NODATA);
}
