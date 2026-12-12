#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod engine;
mod install;
mod tokenizer;
use engine::{Engine, Frame, IMG_BYTES, IMG_SIZE, IMG_STRIDE, STEPS};
use std::cell::Cell;
use std::ffi::{OsString, c_void};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::mem::{size_of, zeroed};
use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};
use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, S_OK, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BeginPaint, CreateFontIndirectW, CreateSolidBrush,
    DIB_RGB_COLORS, DeleteObject, EndPaint, FillRect, HALFTONE, HDC, HFONT, InvalidateRect,
    PAINTSTRUCT, RGBQUAD, SRCCOPY, SetBkColor, SetBrushOrgEx, SetStretchBltMode, SetTextColor,
    StretchDIBits,
};
use windows_sys::Win32::Security::Cryptography::{
    BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
};
use windows_sys::Win32::System::Com::CoTaskMemFree;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Controls::{EM_SETCUEBANNER, EM_SETREADONLY};
use windows_sys::Win32::UI::HiDpi::{
    AdjustWindowRectExForDpi, GetDpiForSystem, GetDpiForWindow, GetSystemMetricsForDpi,
    SystemParametersInfoForDpi,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, SetFocus, VK_CONTROL, VK_ESCAPE, VK_MENU, VK_RETURN, VK_SHIFT,
};
use windows_sys::Win32::UI::Shell::{
    FOLDERID_LocalAppData, FOLDERID_Pictures, SHGetKnownFolderPath,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, ES_AUTOHSCROLL, GWLP_USERDATA, GetClientRect, GetMessageW, GetWindowLongPtrW,
    GetWindowTextLengthW, GetWindowTextW, IDC_ARROW, IMAGE_ICON, LR_SHARED, LoadCursorW,
    LoadImageW, MINMAXINFO, MSG, MoveWindow, NONCLIENTMETRICSW, PostMessageW, PostQuitMessage,
    RegisterClassExW, SM_CXICON, SM_CXSMICON, SM_CYICON, SM_CYSMICON, SPI_GETNONCLIENTMETRICS,
    SW_SHOW, SWP_NOACTIVATE, SWP_NOZORDER, SendMessageW, SetWindowLongPtrW, SetWindowPos,
    SetWindowTextW, ShowWindow, TranslateMessage, UnregisterClassW, WM_APP, WM_CLOSE,
    WM_CTLCOLOREDIT, WM_CTLCOLORSTATIC, WM_DESTROY, WM_DPICHANGED, WM_ERASEBKGND, WM_GETMINMAXINFO,
    WM_KEYDOWN, WM_LBUTTONDOWN, WM_NCDESTROY, WM_PAINT, WM_SETFOCUS, WM_SETFONT, WM_SIZE,
    WNDCLASSEXW, WS_CHILD, WS_CLIPCHILDREN, WS_CLIPSIBLINGS, WS_OVERLAPPEDWINDOW, WS_TABSTOP,
    WS_VISIBLE,
};
use windows_sys::core::GUID;
const APP_NAME: &str = env!("CARGO_PKG_NAME");
const APP_ICON_ID: u16 = 1;
const ID_EDIT: usize = 101;
const WM_APP_EVT: u32 = WM_APP + 1;
const WM_APP_EXIT: u32 = WM_APP + 2;
const BG_COLOR: u32 = 0x0011_1111;
const CTRL_BG: u32 = 0x001E_1E1E;
const CTRL_FG: u32 = 0x00F0_F0F0;
const BASE_CLIENT_SIDE: i32 = 768;
const BASE_BAR_H: i32 = 30;
const MIN_TRACK_W: i32 = 320;
const MIN_TRACK_H: i32 = 350;
const WND_STYLE: u32 = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
const IMG_DIM: i32 = IMG_SIZE as i32;
const STEP_STRIDE: usize = 32;
const fn make_int_resource(id: u16) -> *const u16 {
    id as usize as *const u16
}
const fn wide_ascii<const N: usize>(s: &str) -> [u16; N] {
    let b = s.as_bytes();
    let mut out = [0u16; N];
    let mut i = 0;
    while i < b.len() {
        out[i] = b[i] as u16;
        i += 1;
    }
    out
}
macro_rules! w {
    ($s:expr) => {{
        const S: &str = $s;
        static BUF: [u16; S.len() + 1] = wide_ascii::<{ S.len() + 1 }>(S);
        BUF.as_ptr()
    }};
}
static STEP_TITLES: [u16; (STEPS + 1) * STEP_STRIDE] = {
    let mut arr = [0u16; (STEPS + 1) * STEP_STRIDE];
    let p = concat!(env!("CARGO_PKG_NAME"), ": ").as_bytes();
    let mut step = 0;
    while step <= STEPS {
        let base = step * STEP_STRIDE;
        let mut i = 0;
        while i < p.len() {
            arr[base + i] = p[i] as u16;
            i += 1;
        }
        arr[base + i] = (b'0' + step as u8) as u16;
        arr[base + i + 1] = b'/' as u16;
        arr[base + i + 2] = (b'0' + STEPS as u8) as u16;
        step += 1;
    }
    arr
};
static BMI: BITMAPINFO = BITMAPINFO {
    bmiHeader: BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: IMG_DIM,
        biHeight: -IMG_DIM,
        biPlanes: 1,
        biBitCount: 24,
        biCompression: BI_RGB,
        biSizeImage: 0,
        biXPelsPerMeter: 0,
        biYPelsPerMeter: 0,
        biClrUsed: 0,
        biClrImportant: 0,
    },
    bmiColors: [RGBQUAD {
        rgbBlue: 0,
        rgbGreen: 0,
        rgbRed: 0,
        rgbReserved: 0,
    }],
};
const BMP_HEADER: [u8; 54] = {
    let fsz = (54 + IMG_BYTES) as u32;
    let isz = IMG_BYTES as u32;
    let mut h = [0u8; 54];
    h[0] = b'B';
    h[1] = b'M';
    let b = fsz.to_le_bytes();
    h[2] = b[0];
    h[3] = b[1];
    h[4] = b[2];
    h[5] = b[3];
    h[10] = 54;
    h[14] = 40;
    let d = IMG_DIM.to_le_bytes();
    h[18] = d[0];
    h[19] = d[1];
    h[20] = d[2];
    h[21] = d[3];
    h[22] = d[0];
    h[23] = d[1];
    h[24] = d[2];
    h[25] = d[3];
    h[26] = 1;
    h[28] = 24;
    let i = isz.to_le_bytes();
    h[34] = i[0];
    h[35] = i[1];
    h[36] = i[2];
    h[37] = i[3];
    h
};
const fn scaled_px(px: i32, dpi: u32) -> i32 {
    let d = if dpi < 96 { 96 } else { dpi } as i32;
    (px * d) / 96
}
struct GdiObj(*mut c_void);
impl Drop for GdiObj {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { DeleteObject(self.0) };
        }
    }
}
struct ClassReg {
    atom: u16,
    hinst: HINSTANCE,
}
impl Drop for ClassReg {
    fn drop(&mut self) {
        if self.atom != 0 {
            unsafe { UnregisterClassW(make_int_resource(self.atom), self.hinst) };
        }
    }
}
struct ExitGuard(usize);
impl Drop for ExitGuard {
    fn drop(&mut self) {
        unsafe { PostMessageW(self.0 as HWND, WM_APP_EXIT, 0, 0) };
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Initializing,
    Idle,
    Generating,
    Cancelling,
    Closing,
}
enum CmdKind {
    Initialize,
    Generate { prompt: String, seed: u64 },
}
struct Cmd {
    seq: u64,
    cancel: Arc<AtomicBool>,
    kind: CmdKind,
}
enum Evt {
    Status {
        seq: u64,
        title: Vec<u16>,
    },
    Step {
        seq: u64,
        step: u8,
        preview: Option<Frame>,
    },
    Ready {
        seq: u64,
        ok: bool,
    },
    Done {
        seq: u64,
        frame: Option<Frame>,
        cancelled: bool,
    },
}
struct App {
    hwnd: HWND,
    edit: HWND,
    bg_brush: GdiObj,
    ctrl_brush: GdiObj,
    font: Cell<HFONT>,
    evt_rx: Receiver<Evt>,
    cmd_tx: Cell<Option<Sender<Cmd>>>,
    worker: Cell<Option<JoinHandle<()>>>,
    ready: Cell<bool>,
    phase: Cell<Phase>,
    step: Cell<u8>,
    status_w: Cell<Option<Vec<u16>>>,
    displayed: Cell<Option<Frame>>,
    last_frame: Cell<Option<Frame>>,
    op_seq: Cell<u64>,
    cancel: Cell<Option<Arc<AtomicBool>>>,
}
fn clone_cell<T: Clone>(cell: &Cell<Option<T>>) -> Option<T> {
    let v = cell.take();
    let c = v.clone();
    cell.set(v);
    c
}
impl App {
    fn dpi(&self) -> u32 {
        unsafe { GetDpiForWindow(self.hwnd) }.max(96)
    }
    fn bar_height(&self) -> i32 {
        scaled_px(BASE_BAR_H, self.dpi())
    }
    fn update_font(&self, dpi: u32) {
        let new_font = create_ui_font(dpi);
        if new_font.is_null() {
            return;
        }
        unsafe { SendMessageW(self.edit, WM_SETFONT, new_font as usize, 1) };
        let old = self.font.replace(new_font);
        if !old.is_null() {
            unsafe { DeleteObject(old) };
        }
    }
    fn layout(&self) {
        let mut rc: RECT = unsafe { zeroed() };
        unsafe { GetClientRect(self.hwnd, &raw mut rc) };
        let w = (rc.right - rc.left).max(0);
        let h = (rc.bottom - rc.top).max(0);
        let bar_h = self.bar_height();
        unsafe { MoveWindow(self.edit, 0, (h - bar_h).max(0), w, bar_h, 1) };
    }
    fn apply_ui(&self) {
        let phase = self.phase.get();
        let ready = self.ready.get();
        let read_only = phase != Phase::Idle || !ready;
        if phase == Phase::Initializing {
            let dyn_title = self.status_w.take();
            let ptr = dyn_title.as_ref().map_or_else(
                || w!(concat!(env!("CARGO_PKG_NAME"), ": Initializing...")),
                |v| v.as_ptr(),
            );
            unsafe { SetWindowTextW(self.hwnd, ptr) };
            let cur = self.status_w.take();
            self.status_w.set(cur.or(dyn_title));
        } else {
            let title_ptr = match phase {
                Phase::Generating => {
                    STEP_TITLES[(self.step.get() as usize).min(STEPS) * STEP_STRIDE..].as_ptr()
                }
                Phase::Cancelling => w!(concat!(env!("CARGO_PKG_NAME"), ": Cancelling...")),
                Phase::Closing => w!(concat!(env!("CARGO_PKG_NAME"), ": Closing...")),
                Phase::Idle if ready => w!(env!("CARGO_PKG_NAME")),
                _ => w!(concat!(env!("CARGO_PKG_NAME"), ": Initialization failed")),
            };
            unsafe { SetWindowTextW(self.hwnd, title_ptr) };
        }
        unsafe {
            SendMessageW(self.edit, EM_SETREADONLY, usize::from(read_only), 0);
            InvalidateRect(self.edit, null(), 0);
        }
    }
    fn invalidate_image(&self) {
        let mut rc: RECT = unsafe { zeroed() };
        unsafe { GetClientRect(self.hwnd, &raw mut rc) };
        rc.bottom = (rc.bottom - self.bar_height()).max(0);
        unsafe { InvalidateRect(self.hwnd, &raw const rc, 0) };
    }
    fn signal_cancel(&self) {
        if let Some(c) = self.cancel.take() {
            c.store(true, Ordering::Release);
            self.cancel.set(Some(c));
        }
    }
    fn start_op(&self, phase: Phase, kind: CmdKind) {
        let seq = self.op_seq.get().wrapping_add(1);
        self.op_seq.set(seq);
        let cancel = Arc::new(AtomicBool::new(false));
        self.phase.set(phase);
        self.step.set(0);
        self.status_w.set(None);
        self.cancel.set(Some(Arc::clone(&cancel)));
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(Cmd { seq, cancel, kind });
            self.cmd_tx.set(Some(tx));
        }
        self.apply_ui();
    }
    fn cancel_op(&self) -> bool {
        if !matches!(self.phase.get(), Phase::Initializing | Phase::Generating) {
            return false;
        }
        self.phase.set(Phase::Cancelling);
        self.signal_cancel();
        self.apply_ui();
        true
    }
    fn on_enter(&self) {
        if self.phase.get() != Phase::Idle || !self.ready.get() {
            return;
        }
        let len = unsafe { GetWindowTextLengthW(self.edit) };
        if len <= 0 {
            return;
        }
        let mut buf = vec![0u16; len as usize + 1];
        let read = unsafe { GetWindowTextW(self.edit, buf.as_mut_ptr(), buf.len() as i32) };
        let prompt = String::from_utf16_lossy(&buf[..read.max(0) as usize])
            .trim()
            .to_owned();
        if !prompt.is_empty() {
            self.start_op(
                Phase::Generating,
                CmdKind::Generate {
                    prompt,
                    seed: random_seed(),
                },
            );
        }
    }
    fn drain_events(&self) {
        if self.phase.get() == Phase::Closing {
            while self.evt_rx.try_recv().is_ok() {}
            return;
        }
        let mut ui_dirty = false;
        let mut img_dirty = false;
        let mut focus_edit = false;
        while let Ok(evt) = self.evt_rx.try_recv() {
            let cur_seq = self.op_seq.get();
            match evt {
                Evt::Status { seq, title }
                    if seq == cur_seq && self.phase.get() == Phase::Initializing =>
                {
                    self.status_w.set(Some(title));
                    ui_dirty = true;
                }
                Evt::Step { seq, step, preview }
                    if seq == cur_seq && self.phase.get() == Phase::Generating =>
                {
                    self.step.set(step);
                    ui_dirty = true;
                    if let Some(f) = preview.filter(|f| f.len() == IMG_BYTES) {
                        self.displayed.set(Some(f));
                        img_dirty = true;
                    }
                }
                Evt::Ready { seq, ok } if seq == cur_seq => {
                    self.ready.set(ok);
                    self.phase.set(Phase::Idle);
                    self.status_w.set(None);
                    self.cancel.set(None);
                    focus_edit = ok;
                    ui_dirty = true;
                }
                Evt::Done {
                    seq,
                    frame,
                    cancelled,
                } if seq == cur_seq => {
                    if !cancelled && let Some(f) = frame.filter(|f| f.len() == IMG_BYTES) {
                        self.last_frame.set(Some(Arc::clone(&f)));
                        self.displayed.set(Some(f));
                    } else {
                        self.displayed.set(clone_cell(&self.last_frame));
                    }
                    self.phase.set(Phase::Idle);
                    self.cancel.set(None);
                    ui_dirty = true;
                    img_dirty = true;
                }
                _ => {}
            }
        }
        if ui_dirty {
            self.apply_ui();
        }
        if img_dirty {
            self.invalidate_image();
        }
        if focus_edit {
            unsafe { SetFocus(self.edit) };
        }
    }
    fn paint(&self) {
        let mut ps: PAINTSTRUCT = unsafe { zeroed() };
        let hdc = unsafe { BeginPaint(self.hwnd, &raw mut ps) };
        let mut rc: RECT = unsafe { zeroed() };
        unsafe { GetClientRect(self.hwnd, &raw mut rc) };
        let area_w = (rc.right - rc.left).max(0);
        let area_h = (rc.bottom - rc.top - self.bar_height()).max(0);
        let frame = clone_cell(&self.displayed);
        if let Some(f) = frame.filter(|_| area_w > 0 && area_h > 0) {
            let side = area_w.min(area_h);
            let dx = (area_w - side) / 2;
            let dy = (area_h - side) / 2;
            unsafe {
                if dx > 0 {
                    let left = RECT {
                        left: 0,
                        top: 0,
                        right: dx,
                        bottom: area_h,
                    };
                    let right = RECT {
                        left: dx + side,
                        top: 0,
                        right: area_w,
                        bottom: area_h,
                    };
                    FillRect(hdc, &raw const left, self.bg_brush.0);
                    FillRect(hdc, &raw const right, self.bg_brush.0);
                }
                if dy > 0 {
                    let top = RECT {
                        left: 0,
                        top: 0,
                        right: area_w,
                        bottom: dy,
                    };
                    let bottom = RECT {
                        left: 0,
                        top: dy + side,
                        right: area_w,
                        bottom: area_h,
                    };
                    FillRect(hdc, &raw const top, self.bg_brush.0);
                    FillRect(hdc, &raw const bottom, self.bg_brush.0);
                }
                SetStretchBltMode(hdc, HALFTONE as i32);
                SetBrushOrgEx(hdc, 0, 0, null_mut());
                StretchDIBits(
                    hdc,
                    dx,
                    dy,
                    side,
                    side,
                    0,
                    0,
                    IMG_DIM,
                    IMG_DIM,
                    f.as_ptr().cast::<c_void>(),
                    &raw const BMI,
                    DIB_RGB_COLORS,
                    SRCCOPY,
                );
            }
        } else {
            let img_rc = RECT {
                left: 0,
                top: 0,
                right: area_w,
                bottom: area_h,
            };
            unsafe { FillRect(hdc, &raw const img_rc, self.bg_brush.0) };
        }
        unsafe { EndPaint(self.hwnd, &raw const ps) };
    }
    fn begin_close(&self) {
        if self.phase.get() == Phase::Closing {
            return;
        }
        self.phase.set(Phase::Closing);
        self.signal_cancel();
        self.cmd_tx.set(None);
        self.apply_ui();
        let worker = self.worker.take();
        if let Some(h) = worker {
            self.worker.set(Some(h));
        } else {
            unsafe { DestroyWindow(self.hwnd) };
        }
    }
    fn finish_close(&self) {
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        if self.phase.get() == Phase::Closing {
            unsafe { DestroyWindow(self.hwnd) };
        } else {
            self.ready.set(false);
            self.phase.set(Phase::Idle);
            self.status_w.set(None);
            self.cancel.set(None);
            self.apply_ui();
        }
    }
}
impl Drop for App {
    fn drop(&mut self) {
        self.signal_cancel();
        self.cmd_tx.set(None);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        unsafe {
            if GetWindowLongPtrW(self.hwnd, GWLP_USERDATA) != 0 {
                DestroyWindow(self.hwnd);
            }
            let f = self.font.replace(null_mut());
            if !f.is_null() {
                DeleteObject(f);
            }
        }
    }
}
unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *const App;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let app = unsafe { &*ptr };
    match msg {
        WM_SIZE => {
            app.layout();
            app.invalidate_image();
            0
        }
        WM_DPICHANGED => {
            let dpi = (wparam & 0xFFFF) as u32;
            app.update_font(dpi);
            let r = unsafe { &*(lparam as *const RECT) };
            unsafe {
                SetWindowPos(
                    hwnd,
                    null_mut(),
                    r.left,
                    r.top,
                    r.right - r.left,
                    r.bottom - r.top,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                )
            };
            app.layout();
            app.invalidate_image();
            0
        }
        WM_GETMINMAXINFO => {
            let dpi = app.dpi();
            let mmi = unsafe { &mut *(lparam as *mut MINMAXINFO) };
            mmi.ptMinTrackSize.x = scaled_px(MIN_TRACK_W, dpi);
            mmi.ptMinTrackSize.y = scaled_px(MIN_TRACK_H, dpi);
            0
        }
        WM_SETFOCUS | WM_LBUTTONDOWN => {
            unsafe { SetFocus(app.edit) };
            0
        }
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            app.paint();
            0
        }
        WM_CTLCOLOREDIT | WM_CTLCOLORSTATIC => unsafe {
            let hdc = wparam as HDC;
            SetBkColor(hdc, CTRL_BG);
            SetTextColor(hdc, CTRL_FG);
            app.ctrl_brush.0 as LRESULT
        },
        WM_APP_EVT => {
            app.drain_events();
            0
        }
        WM_APP_EXIT => {
            app.finish_close();
            0
        }
        WM_CLOSE => {
            app.begin_close();
            0
        }
        WM_DESTROY => unsafe {
            PostQuitMessage(0);
            0
        },
        WM_NCDESTROY => unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            DefWindowProcW(hwnd, msg, wparam, lparam)
        },
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}
fn create_ui_font(dpi: u32) -> HFONT {
    let mut ncm: NONCLIENTMETRICSW = unsafe { zeroed() };
    ncm.cbSize = size_of::<NONCLIENTMETRICSW>() as u32;
    if unsafe {
        SystemParametersInfoForDpi(
            SPI_GETNONCLIENTMETRICS,
            ncm.cbSize,
            (&raw mut ncm).cast::<c_void>(),
            0,
            dpi,
        )
    } != 0
    {
        unsafe { CreateFontIndirectW(&raw const ncm.lfMessageFont) }
    } else {
        null_mut()
    }
}
fn spawn_worker(hwnd_raw: usize, cmd_rx: Receiver<Cmd>, evt_tx: Sender<Evt>) -> JoinHandle<()> {
    thread::spawn(move || {
        let _exit = ExitGuard(hwnd_raw);
        let mut engine = Engine::new();
        let data_dir = known_dir(&FOLDERID_LocalAppData)
            .map_or_else(|| PathBuf::from(APP_NAME), |p| p.join(APP_NAME));
        let notify = || unsafe {
            PostMessageW(hwnd_raw as HWND, WM_APP_EVT, 0, 0);
        };
        while let Ok(cmd) = cmd_rx.recv() {
            let seq = cmd.seq;
            match cmd.kind {
                CmdKind::Initialize => {
                    let ok = engine.initialize(&data_dir, &cmd.cancel, &mut |status| {
                        let title = format!("{APP_NAME}: {status}")
                            .encode_utf16()
                            .chain(Some(0))
                            .collect();
                        let _ = evt_tx.send(Evt::Status { seq, title });
                        notify();
                    });
                    let _ = evt_tx.send(Evt::Ready { seq, ok });
                }
                CmdKind::Generate { prompt, seed } => {
                    let frame =
                        engine.generate(&prompt, seed, &cmd.cancel, &mut |step, preview| {
                            let _ = evt_tx.send(Evt::Step { seq, step, preview });
                            notify();
                        });
                    let cancelled = cmd.cancel.load(Ordering::Acquire);
                    if !cancelled
                        && let Some(bgr) = frame.as_deref().filter(|f| f.len() == IMG_BYTES)
                    {
                        let _ = save_to_pictures(bgr, seed);
                    }
                    let _ = evt_tx.send(Evt::Done {
                        seq,
                        frame,
                        cancelled,
                    });
                }
            }
            notify();
        }
    })
}
fn save_to_pictures(bgr: &[u8], seed: u64) -> Option<PathBuf> {
    let dir = known_dir(&FOLDERID_Pictures)?.join(APP_NAME);
    fs::create_dir_all(&dir).ok()?;
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let path = dir.join(format!("{APP_NAME}_{ms}_{seed:016x}.bmp"));
    let mut w = BufWriter::new(File::create(&path).ok()?);
    w.write_all(&BMP_HEADER).ok()?;
    for y in (0..IMG_SIZE).rev() {
        w.write_all(&bgr[y * IMG_STRIDE..(y + 1) * IMG_STRIDE])
            .ok()?;
    }
    w.flush().ok()?;
    Some(path)
}
fn known_dir(id: &GUID) -> Option<PathBuf> {
    let mut raw: *mut u16 = null_mut();
    let hr = unsafe { SHGetKnownFolderPath(id, 0, null_mut(), &raw mut raw) };
    if hr != S_OK || raw.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *raw.add(len) != 0 {
            len += 1;
        }
        let s = OsString::from_wide(std::slice::from_raw_parts(raw, len));
        CoTaskMemFree(raw.cast::<c_void>());
        Some(PathBuf::from(s))
    }
}
fn random_seed() -> u64 {
    let mut buf = [0u8; 8];
    if unsafe {
        BCryptGenRandom(
            null_mut(),
            buf.as_mut_ptr(),
            8,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    } == 0
    {
        return u64::from_le_bytes(buf);
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
        ^ ((&raw const buf) as usize as u64)
}
fn has_modifiers() -> bool {
    unsafe {
        GetKeyState(i32::from(VK_SHIFT)) < 0
            || GetKeyState(i32::from(VK_CONTROL)) < 0
            || GetKeyState(i32::from(VK_MENU)) < 0
    }
}
fn main() {
    let hinst = unsafe { GetModuleHandleW(null()) };
    let sys_dpi = unsafe { GetDpiForSystem() }.max(96);
    let icon_big = unsafe {
        LoadImageW(
            hinst,
            make_int_resource(APP_ICON_ID),
            IMAGE_ICON,
            GetSystemMetricsForDpi(SM_CXICON, sys_dpi),
            GetSystemMetricsForDpi(SM_CYICON, sys_dpi),
            LR_SHARED,
        )
    };
    let icon_sm = unsafe {
        LoadImageW(
            hinst,
            make_int_resource(APP_ICON_ID),
            IMAGE_ICON,
            GetSystemMetricsForDpi(SM_CXSMICON, sys_dpi),
            GetSystemMetricsForDpi(SM_CYSMICON, sys_dpi),
            LR_SHARED,
        )
    };
    let class_name = w!(concat!(env!("CARGO_PKG_NAME"), "_wnd"));
    let wc = WNDCLASSEXW {
        cbSize: size_of::<WNDCLASSEXW>() as u32,
        style: CS_HREDRAW | CS_VREDRAW,
        lpfnWndProc: Some(wnd_proc),
        hInstance: hinst,
        hIcon: icon_big,
        hIconSm: icon_sm,
        hCursor: unsafe { LoadCursorW(null_mut(), IDC_ARROW) },
        hbrBackground: null_mut(),
        lpszClassName: class_name,
        ..unsafe { zeroed() }
    };
    let atom = unsafe { RegisterClassExW(&raw const wc) };
    if atom == 0 {
        return;
    }
    let _class_reg = ClassReg { atom, hinst };
    let side = scaled_px(BASE_CLIENT_SIDE, sys_dpi);
    let mut rc = RECT {
        left: 0,
        top: 0,
        right: side,
        bottom: side + scaled_px(BASE_BAR_H, sys_dpi),
    };
    unsafe { AdjustWindowRectExForDpi(&raw mut rc, WND_STYLE, 0, 0, sys_dpi) };
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            make_int_resource(atom),
            w!(env!("CARGO_PKG_NAME")),
            WND_STYLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rc.right - rc.left,
            rc.bottom - rc.top,
            null_mut(),
            null_mut(),
            hinst,
            null(),
        )
    };
    if hwnd.is_null() {
        return;
    }
    let dark = 1i32;
    unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            &raw const dark as *const c_void,
            size_of::<i32>() as u32,
        )
    };
    let edit = unsafe {
        CreateWindowExW(
            0,
            w!("EDIT"),
            null(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_CLIPSIBLINGS | (ES_AUTOHSCROLL as u32),
            0,
            0,
            side,
            scaled_px(BASE_BAR_H, sys_dpi),
            hwnd,
            ID_EDIT as _,
            hinst,
            null(),
        )
    };
    if edit.is_null() {
        unsafe { DestroyWindow(hwnd) };
        return;
    }
    unsafe {
        SendMessageW(
            edit,
            EM_SETCUEBANNER,
            1,
            w!("Describe an image...") as LPARAM,
        )
    };
    let bg_brush = GdiObj(unsafe { CreateSolidBrush(BG_COLOR) });
    let ctrl_brush = GdiObj(unsafe { CreateSolidBrush(CTRL_BG) });
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let (evt_tx, evt_rx) = mpsc::channel();
    let worker = spawn_worker(hwnd as usize, cmd_rx, evt_tx);
    let app = Box::new(App {
        hwnd,
        edit,
        bg_brush,
        ctrl_brush,
        font: Cell::new(null_mut()),
        evt_rx,
        cmd_tx: Cell::new(Some(cmd_tx)),
        worker: Cell::new(Some(worker)),
        ready: Cell::new(false),
        phase: Cell::new(Phase::Initializing),
        step: Cell::new(0),
        status_w: Cell::new(None),
        displayed: Cell::new(None),
        last_frame: Cell::new(None),
        op_seq: Cell::new(0),
        cancel: Cell::new(None),
    });
    unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, (&raw const *app) as isize) };
    app.update_font(app.dpi());
    app.layout();
    unsafe { ShowWindow(hwnd, SW_SHOW) };
    app.start_op(Phase::Initializing, CmdKind::Initialize);
    let mut msg: MSG = unsafe { zeroed() };
    while unsafe { GetMessageW(&raw mut msg, null_mut(), 0, 0) } > 0 {
        if msg.message == WM_KEYDOWN {
            if msg.wParam == usize::from(VK_ESCAPE) && app.cancel_op() {
                continue;
            }
            if msg.hwnd == edit
                && msg.wParam == usize::from(VK_RETURN)
                && !has_modifiers()
                && (msg.lParam & (1isize << 30)) == 0
            {
                app.on_enter();
                continue;
            }
        }
        unsafe {
            TranslateMessage(&raw const msg);
            DispatchMessageW(&raw const msg);
        }
    }
}
