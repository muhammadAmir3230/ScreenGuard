"""
ScreenGuard live app (Windows): your laptop screen stays normal, while the audience sees it blurred.

How it works
  1. Captures your MAIN (laptop) screen about 30 times a second.
  2. Your trained detector finds names, previews, photos, messages, pop-ups,
     browser tabs and bookmarks.
  3. Builds a blurred copy of the screen and sends it to:
       • PROJECTOR (Windows set to *Extend*, Win+P): a fullscreen blurred mirror
         on the external screen. Your laptop screen is untouched.
       • GOOGLE MEET / ZOOM / TEAMS: the "ScreenGuard Presenter" window.
         In Meet choose  Present → A window → ScreenGuard Presenter.
       • Windows set to *Duplicate*: fallback overlay (both screens blurred,
         because Windows shows the same image on both).

    python app/screenguard.py --weights runs/screenguard/finetune/weights/best.pt

Hotkeys
    Ctrl+Alt+P   blur on / off
    Ctrl+Alt+M   open / close the Meet presenter window
    Ctrl+Alt+H   panic: audience sees a "Hidden" screen
    Hold Alt + hover over an item  → reveal only that item to the audience
"""
import argparse, ctypes, json, sys, threading, time
from pathlib import Path

import cv2
import mss
import numpy as np
from PySide6.QtCore import QObject, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QFont, QGuiApplication, QIcon, QImage,
                           QPainter, QPen, QPixmap)
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

CLASSES = ["contact_name", "message_preview", "profile_photo", "message_bubble",
           "notification", "browser_tab", "bookmark"]
CONFIG = Path.home() / ".screenguard.json"
IS_WIN = sys.platform == "win32"
WDA_EXCLUDEFROMCAPTURE = 0x11


# =============================================================== Windows bits
def active_display_paths() -> int:
    """Active display outputs. In Duplicate mode this is 2 even though Qt sees 1 screen."""
    if IS_WIN:
        try:
            n_paths, n_modes = ctypes.c_uint32(), ctypes.c_uint32()
            if ctypes.windll.user32.GetDisplayConfigBufferSizes(2, ctypes.byref(n_paths), ctypes.byref(n_modes)) == 0:
                return n_paths.value
        except Exception:
            pass
    return len(QGuiApplication.screens())


def display_state() -> str:
    """'single' | 'extend' | 'duplicate'"""
    screens = len(QGuiApplication.screens())
    if screens > 1:
        return "extend"
    return "duplicate" if active_display_paths() > 1 else "single"


def cursor_pos():
    """Cursor in physical pixels (process is per-monitor DPI aware)."""
    if not IS_WIN:
        return None
    import ctypes.wintypes as wt
    pt = wt.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def alt_down() -> bool:
    return bool(IS_WIN and ctypes.windll.user32.GetAsyncKeyState(0x12) & 0x8000)


def exclude_from_capture(widget: QWidget):
    if IS_WIN:
        if not ctypes.windll.user32.SetWindowDisplayAffinity(int(widget.winId()), WDA_EXCLUDEFROMCAPTURE):
            print("! SetWindowDisplayAffinity failed (needs Windows 10 2004 or newer)")


# ============================================================ image helpers
def pixelate(crop: np.ndarray, block: int) -> np.ndarray:
    h, w = crop.shape[:2]
    small = cv2.resize(crop, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def compose(frame: np.ndarray, boxes, reveal, block: int) -> np.ndarray:
    """Return a copy of frame with every box pixelated (except a revealed one)."""
    out = frame.copy()
    for x1, y1, x2, y2, _c in boxes:
        if reveal and x1 <= reveal[0] <= x2 and y1 <= reveal[1] <= y2:
            continue
        out[y1:y2, x1:x2] = pixelate(out[y1:y2, x1:x2], block)
    return out


def draw_cursor(img: np.ndarray, x: int, y: int, scale: float = 1.0):
    """Screen capture has no mouse pointer, so draw one for the audience."""
    h, w = img.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return
    s = 1.4 * scale
    pts = np.array([[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]], np.float32) * s
    pts = (pts + [x, y]).astype(np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255), lineType=cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (0, 0, 0), max(1, int(scale)), lineType=cv2.LINE_AA)


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def to_qimage(bgr: np.ndarray) -> QImage:
    h, w = bgr.shape[:2]
    return QImage(bgr.data, w, h, w * 3, QImage.Format_BGR888)


def make_icon(on: bool) -> QIcon:
    pm = QPixmap(64, 64); pm.fill(Qt.transparent)
    p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen); p.setBrush(QColor(11, 143, 90) if on else QColor(110, 115, 120))
    p.drawRoundedRect(0, 0, 64, 64, 14, 14)
    p.setBrush(QColor("white")); p.drawRoundedRect(16, 30, 32, 24, 4, 4)
    p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor("white"), 5)); p.drawArc(21, 12, 22, 30, 0, 180 * 16)
    p.end()
    return QIcon(pm)


# ============================================================ capture thread
class Capture(threading.Thread):
    """Grabs the primary monitor continuously. Areas in `mask` are blacked out
    (used so the presenter window never films itself)."""

    def __init__(self, fps: int):
        super().__init__(daemon=True)
        self.period = 1.0 / fps
        self.lock = threading.Lock()
        self.frame, self.fid, self.origin = None, 0, (0, 0)
        self.mask = []
        self.reset = True
        self.grab_ms = 0.0

    def run(self):
        while True:
            self.reset = False
            with mss.mss() as sct:
                mons = sct.monitors[1:]
                mon = next((m for m in mons if m["left"] == 0 and m["top"] == 0), mons[0])
                while not self.reset:
                    t0 = time.perf_counter()
                    try:
                        img = np.ascontiguousarray(np.asarray(sct.grab(mon))[:, :, :3])
                    except Exception as e:
                        print("capture error:", e); time.sleep(0.5); break
                    H, W = img.shape[:2]
                    for x1, y1, x2, y2 in list(self.mask):
                        img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 0
                    with self.lock:
                        self.frame, self.fid, self.origin = img, self.fid + 1, (mon["left"], mon["top"])
                    dt = time.perf_counter() - t0
                    self.grab_ms = dt * 1000
                    time.sleep(max(0.0, self.period - dt))

    def latest(self):
        with self.lock:
            return self.frame, self.fid


# =========================================================== detector thread
class Tracker:
    """Keeps a box alive for `hold` seconds after it was last seen, which stops flicker."""

    def __init__(self, hold: float):
        self.hold, self.tracks, self.lock = hold, [], threading.Lock()

    def update(self, boxes):
        now = time.monotonic()
        new = [{"b": b, "t": now} for b in boxes]
        with self.lock:
            for t in self.tracks:
                if now - t["t"] < self.hold and all(iou(t["b"], n["b"]) < 0.3 for n in new):
                    new.append(t)
            self.tracks = new

    def active(self):
        now = time.monotonic()
        with self.lock:
            return [t["b"] for t in self.tracks if now - t["t"] < self.hold]

    def clear(self):
        with self.lock:
            self.tracks = []


class Detector(threading.Thread):
    def __init__(self, args, capture: Capture, tracker: Tracker):
        super().__init__(daemon=True)
        self.a, self.cap, self.tracker = args, capture, tracker
        self.enabled = False
        self.classes = {CLASSES.index(c) for c in args.classes}
        self.ms = 0.0
        from ultralytics import YOLO
        import torch
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.half = self.device == 0 and str(args.weights).endswith(".pt")
        self.model = YOLO(args.weights)
        self.model.predict(np.zeros((640, 640, 3), np.uint8), imgsz=args.imgsz, device=self.device,
                           half=self.half, verbose=False)
        print(f"Model ready on {'GPU' if self.device == 0 else 'CPU (slow!)'}")

    def run(self):
        last = -1
        while True:
            if not self.enabled:
                time.sleep(0.1); continue
            frame, fid = self.cap.latest()
            if frame is None or fid == last:
                time.sleep(0.005); continue
            last = fid
            t0 = time.perf_counter()
            boxes = []
            try:
                r = self.model.predict(frame, imgsz=self.a.imgsz, conf=self.a.conf, device=self.device,
                                       half=self.half, verbose=False)[0]
                H, W = frame.shape[:2]
                p = self.a.pad
                for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy().astype(int),
                                               r.boxes.cls.cpu().numpy().astype(int)):
                    if int(c) in self.classes:
                        boxes.append((max(0, x1 - p), max(0, y1 - p), min(W, x2 + p), min(H, y2 + p), int(c)))
            except Exception as e:
                print("inference error:", e)
            self.tracker.update(boxes)
            dt = time.perf_counter() - t0
            self.ms = dt * 1000 if not self.ms else 0.9 * self.ms + 0.1 * dt * 1000
            time.sleep(max(0.0, 1.0 / self.a.det_fps - dt))


# ================================================================== windows
class FrameView(QWidget):
    """Paints a frame scaled to fit (letterboxed)."""

    def __init__(self, flags):
        super().__init__(None, flags)
        self.img = None
        self.panic = False

    def set_image(self, img: QImage):
        self.img = img
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        if self.panic:
            p.setPen(QColor(230, 232, 235)); p.setFont(QFont("Segoe UI", 24))
            p.drawText(self.rect(), Qt.AlignCenter, "Presentation paused")
            return
        if self.img is None or self.img.isNull():
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        iw, ih, ww, wh = self.img.width(), self.img.height(), self.width(), self.height()
        s = min(ww / iw, wh / ih)
        tw, th = int(iw * s), int(ih * s)
        p.drawImage(QRect((ww - tw) // 2, (wh - th) // 2, tw, th), self.img)


class MirrorWindow(FrameView):
    """Fullscreen blurred copy of the laptop screen, shown on the projector."""

    def __init__(self, screen):
        super().__init__(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.scr = screen
        self.setGeometry(screen.geometry())
        self.show()
        exclude_from_capture(self)


class PresenterWindow(FrameView):
    """A normal window that Google Meet / Zoom / Teams can share ('Share a window')."""

    def __init__(self):
        super().__init__(Qt.Window | Qt.FramelessWindowHint)
        self.setWindowTitle("ScreenGuard Presenter")
        self.setWindowIcon(make_icon(True))
        self.park()
        self.show()

    def park(self):
        """With a second screen, put it there (behind the mirror). Otherwise park it
        just past the right edge of the laptop screen, where Meet can still capture it."""
        prim = QGuiApplication.primaryScreen().geometry()
        others = [s for s in QGuiApplication.screens() if s != QGuiApplication.primaryScreen()]
        if others:
            o = others[0].geometry()
            self.setGeometry(o.x(), o.y(), prim.width(), prim.height())
        else:
            self.setGeometry(prim.right() - 6, prim.top(), prim.width(), prim.height())


class Overlay(QWidget):
    """Duplicate-mode fallback: click-through patches over the real screen."""

    def __init__(self, screen):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.scr = screen
        self.patches, self.panic = [], False
        self.setGeometry(screen.geometry())
        self.show()
        exclude_from_capture(self)

    def set_patches(self, patches):
        self.patches = patches
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if self.panic:
            p.fillRect(self.rect(), QColor(14, 16, 20, 250))
            p.setPen(QColor(230, 232, 235)); p.setFont(QFont("Segoe UI", 22))
            p.drawText(self.rect(), Qt.AlignCenter, "Presentation paused  ·  Ctrl+Alt+H")
            return
        for rect, img in self.patches:
            p.drawImage(rect, img)


# =============================================================== controller
class ScreenGuard(QObject):
    hotkey = Signal(str)

    def __init__(self, args):
        super().__init__()
        self.a = args
        self.cfg = {"blur": True}
        if CONFIG.exists():
            try: self.cfg.update(json.loads(CONFIG.read_text()))
            except Exception: pass
        self.panic = False
        self.state = None
        self.mirrors, self.overlay, self.presenter = [], None, None
        self._keep = None  # keeps the numpy buffer behind the QImage alive

        print("Loading model…")
        self.capture = Capture(args.fps); self.capture.start()
        self.tracker = Tracker(args.hold)
        self.detector = Detector(args, self.capture, self.tracker); self.detector.start()

        app = QGuiApplication.instance()
        app.screenAdded.connect(lambda *_: self.rebuild(force=True))
        app.screenRemoved.connect(lambda *_: self.rebuild(force=True))

        self.build_tray()
        self.hotkey.connect(self.on_hotkey)
        try:
            import keyboard
            keyboard.add_hotkey("ctrl+alt+p", lambda: self.hotkey.emit("blur"))
            keyboard.add_hotkey("ctrl+alt+m", lambda: self.hotkey.emit("presenter"))
            keyboard.add_hotkey("ctrl+alt+h", lambda: self.hotkey.emit("panic"))
        except Exception as e:
            print("Global hotkeys unavailable:", e)

        self.timer = QTimer(); self.timer.timeout.connect(self.tick); self.timer.start(int(1000 / args.fps))
        self.stat_t = time.time()

    # ------------------------------------------------------------ tray / keys
    def build_tray(self):
        self.tray = QSystemTrayIcon(make_icon(self.cfg["blur"]))
        m = QMenu()
        self.act_blur = QAction("Blur private content  (Ctrl+Alt+P)", m, checkable=True, checked=self.cfg["blur"])
        self.act_blur.triggered.connect(lambda: self.on_hotkey("blur")); m.addAction(self.act_blur)
        self.act_pres = QAction("Presenter window for Google Meet  (Ctrl+Alt+M)", m, checkable=True)
        self.act_pres.triggered.connect(lambda: self.on_hotkey("presenter")); m.addAction(self.act_pres)
        a = QAction("Panic / pause  (Ctrl+Alt+H)", m); a.triggered.connect(lambda: self.on_hotkey("panic")); m.addAction(a)
        m.addSeparator()
        q = QAction("Quit", m); q.triggered.connect(QApplication.quit); m.addAction(q)
        self.tray.setContextMenu(m); self.tray.show()

    def note(self, msg):
        self.tray.showMessage("ScreenGuard", msg, QSystemTrayIcon.Information, 2500)

    def on_hotkey(self, k):
        if k == "blur":
            self.cfg["blur"] = not self.cfg["blur"]
            CONFIG.write_text(json.dumps(self.cfg))
            self.act_blur.setChecked(self.cfg["blur"])
            self.note("Blur ON" if self.cfg["blur"] else "Blur OFF: the audience sees everything")
        elif k == "presenter":
            if self.presenter:
                self.presenter.close(); self.presenter = None; self.capture.mask = []
            else:
                self.presenter = PresenterWindow()
                self.note("In Google Meet: Present now → A window → 'ScreenGuard Presenter'")
            self.act_pres.setChecked(self.presenter is not None)
        elif k == "panic":
            self.panic = not self.panic
            for w in self.mirrors + [self.presenter, self.overlay]:
                if w:
                    w.panic = self.panic; w.update()
        self.tray.setIcon(make_icon(self.cfg["blur"]))

    # ---------------------------------------------------------------- outputs
    def rebuild(self, force=False):
        state = display_state()
        if state == self.state and not force:
            return
        self.state = state
        for w in self.mirrors:
            w.close()
        self.mirrors = []
        if self.overlay:
            self.overlay.close(); self.overlay = None
        prim = QGuiApplication.primaryScreen()
        if state == "extend":
            self.mirrors = [MirrorWindow(s) for s in QGuiApplication.screens() if s != prim]
            self.note("Projector connected (Extend): the audience sees a blurred copy of your screen")
        elif state == "duplicate":
            self.overlay = Overlay(prim)
            self.note("Duplicate mode: both screens get blurred. Press Win+P → Extend to keep your laptop clear")
        for w in self.mirrors + [self.overlay]:
            if w:
                w.panic = self.panic
        if self.presenter:
            self.presenter.park()
        self.capture.reset = True

    def presenter_mask(self):
        """Black out the part of the presenter window lying on the main screen (avoids infinite mirror)."""
        if not self.presenter:
            return []
        prim = QGuiApplication.primaryScreen()
        g, pg, dpr = self.presenter.frameGeometry(), prim.geometry(), prim.devicePixelRatio()
        inter = g.intersected(pg)
        if inter.isEmpty():
            return []
        x, y = inter.x() - pg.x(), inter.y() - pg.y()
        return [(int(x * dpr), int(y * dpr), int((x + inter.width()) * dpr), int((y + inter.height()) * dpr))]

    # -------------------------------------------------------------- main loop
    def tick(self):
        self.rebuild()
        outputs = self.mirrors + ([self.presenter] if self.presenter else [])
        need = bool(outputs or self.overlay)
        self.detector.enabled = need and self.cfg["blur"]
        if not self.detector.enabled:
            self.tracker.clear()
        self.capture.mask = self.presenter_mask()
        if not need or self.panic:
            return

        frame, _ = self.capture.latest()
        if frame is None:
            return
        boxes = self.tracker.active() if self.cfg["blur"] else []
        cur = cursor_pos()
        reveal = cur if (cur and alt_down()) else None
        dpr = QGuiApplication.primaryScreen().devicePixelRatio()

        if outputs:
            img = compose(frame, boxes, reveal, self.a.block)
            if cur:
                draw_cursor(img, cur[0], cur[1], dpr)
            self._keep = img
            q = to_qimage(img)
            for w in outputs:
                w.set_image(q)

        if self.overlay:
            patches = []
            for x1, y1, x2, y2, _c in boxes:
                if reveal and x1 <= reveal[0] <= x2 and y1 <= reveal[1] <= y2:
                    continue
                pix = np.ascontiguousarray(pixelate(frame[y1:y2, x1:x2], self.a.block))
                patches.append((QRect(int(x1 / dpr), int(y1 / dpr), int((x2 - x1) / dpr), int((y2 - y1) / dpr)),
                                to_qimage(pix).copy()))
            self.overlay.set_patches(patches)

        if self.a.verbose and time.time() - self.stat_t > 2:
            self.stat_t = time.time()
            print(f"[{self.state}] boxes={len(boxes)} detect={self.detector.ms:.0f}ms "
                  f"grab={self.capture.grab_ms:.0f}ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--fps", type=int, default=30, help="capture / display rate")
    ap.add_argument("--det-fps", type=int, default=12, help="max detections per second")
    ap.add_argument("--hold", type=float, default=0.8, help="seconds a patch stays after it disappears")
    ap.add_argument("--pad", type=int, default=6)
    ap.add_argument("--block", type=int, default=12, help="pixelation block size")
    ap.add_argument("--classes", nargs="+", default=CLASSES, choices=CLASSES)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    import signal
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    _wake = QTimer(); _wake.timeout.connect(lambda: None); _wake.start(200)
    _sg = ScreenGuard(args)
    print("ScreenGuard running. Ctrl+Alt+P blur · Ctrl+Alt+M Meet window · Ctrl+Alt+H panic · Alt+hover reveal")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
