# ============================================================
# AIR CURSOR — MINIMALIST MONOCHROME DESKTOP UTILITY
# ============================================================

import os
import sys
import json
import time
import math
import threading
import urllib.request

import numpy as np
import cv2
import mediapipe as mp
import pyautogui
import qrcode
from PIL import Image, ImageDraw
import customtkinter as ctk

try:
    import winsound
except ImportError:
    winsound = None


# ============================================================
# PYAUTOGUI & RESOURCE PATHS (PYINSTALLER SAFE)
# ============================================================

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True
SCREEN_W, SCREEN_H = pyautogui.size()

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def resource_path(relative_path):
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)


def find_model_path():
    candidates = [
        resource_path(os.path.join("models", "hand_landmarker.task")),
        resource_path(os.path.join("models3", "hand_landmarker.task")),
        resource_path("hand_landmarker.task"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[-1]


MODEL_PATH = find_model_path()
CONFIG_DIR = os.path.join(os.getenv("APPDATA") or os.path.expanduser("~"), "AirCursor")
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")


# ============================================================
# ENGINE CONSTANTS
# ============================================================

REQUESTED_WIDTH = 640
REQUESTED_HEIGHT = 480
DEAD_ZONE = 2

PINCH_ENGAGE_RATIO = 0.22
PINCH_RELEASE_RATIO = 0.35
PINCH_HOLD_TIME = 0.08
CLICK_COOLDOWN = 0.50

FIST_HOLD_TIME = 0.15

SCROLL_DEAD_ZONE = 0.035
SCROLL_MAX_OFFSET = 0.22
AUTO_SCROLL_MIN_SPEED = 20
AUTO_SCROLL_INTERVAL = 0.05

SHORTCUT_HOLD_TIME = 0.25
SHORTCUT_COOLDOWN = 0.80

QR_CHECK_INTERVAL = 0.15
QR_COOLDOWN = 2.00

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]
FINGERTIP_IDS = {4, 8, 12, 16, 20}


# ============================================================
# VELOCITY-ADAPTIVE ONE-EURO FILTER
# ============================================================

class AdaptiveOneEuroFilter:
    def __init__(self, min_cutoff=1.1, beta=0.04, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-5))

    def filter(self, x, t):
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x

        dt = max(t - self.t_prev, 1e-5)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None


# ============================================================
# HELPERS & SETTINGS PERSISTENCE
# ============================================================

def play_ting(paused):
    if winsound is None:
        return
    freq = 750 if paused else 1300
    threading.Thread(target=winsound.Beep, args=(freq, 90), daemon=True).start()


def round_image(pil_img, radius=12, bg_rgb=(17, 17, 17)):
    w, h = pil_img.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    rgba = pil_img.convert("RGBA")
    rgba.putalpha(mask)
    bg = Image.new("RGBA", (w, h), (*bg_rgb, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def load_settings():
    defaults = {
        "smoothing": 0.25,
        "scroll_max_speed": 160,
        "frame_margin": 0.15,
        "camera_index": 0,
        "show_preview": True,
        "dwell_enabled": False,
        "qr_secret": "AIRCURSOR",
    }
    try:
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                defaults.update(json.load(f))
    except Exception:
        pass
    return defaults


def save_settings(data):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


# ============================================================
# VISION & GESTURE MATH
# ============================================================

def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def finger_is_up(landmarks, tip_id, pip_id):
    return landmarks[tip_id].y < landmarks[pip_id].y


def get_four_fingers(landmarks):
    return (
        finger_is_up(landmarks, 8, 6),
        finger_is_up(landmarks, 12, 10),
        finger_is_up(landmarks, 16, 14),
        finger_is_up(landmarks, 20, 18),
    )


def is_l_sign(landmarks):
    index_up, middle_up, ring_up, pinky_up = get_four_fingers(landmarks)
    if not (index_up and not middle_up and not ring_up and not pinky_up):
        return False
    palm_size = distance(landmarks[0], landmarks[9])
    if palm_size < 1e-6:
        return False
    thumb_spread = distance(landmarks[4], landmarks[5]) / palm_size
    pinch_gap = distance(landmarks[4], landmarks[8]) / palm_size
    return thumb_spread > 0.65 and pinch_gap > 0.75


def is_closed_fist(landmarks):
    return (
        landmarks[8].y > landmarks[5].y
        and landmarks[12].y > landmarks[9].y
        and landmarks[16].y > landmarks[13].y
        and landmarks[20].y > landmarks[17].y
    )


def get_shortcut_gesture(landmarks):
    index_up, middle_up, ring_up, pinky_up = get_four_fingers(landmarks)
    if index_up and not middle_up and not ring_up and pinky_up:
        return "ROCK_ON"
    if is_l_sign(landmarks):
        return "L_SIGN"
    if index_up and middle_up and ring_up and not pinky_up:
        return "THREE_UP"
    return None


def get_pinch_ratio(landmarks):
    palm_size = distance(landmarks[0], landmarks[9])
    if palm_size < 1e-6:
        return 1.0
    return distance(landmarks[4], landmarks[8]) / palm_size


def is_scroll_gesture(landmarks):
    index_up, middle_up, ring_up, pinky_up = get_four_fingers(landmarks)
    return index_up and middle_up and not ring_up and not pinky_up


def two_finger_pos(landmarks):
    return (landmarks[8].x + landmarks[12].x) / 2.0, (landmarks[8].y + landmarks[12].y) / 2.0


def palm_center(landmarks):
    ids = (0, 5, 9, 13, 17)
    return sum(landmarks[i].x for i in ids) / 5.0, sum(landmarks[i].y for i in ids) / 5.0


def map_adaptive_cursor(hand_x, hand_y, prev_x, prev_y, smoothing, margin, filter_x, filter_y, now):
    usable = max(1.0 - (2.0 * margin), 0.1)
    clamped_x = max(margin, min(1.0 - margin, hand_x))
    clamped_y = max(margin, min(1.0 - margin, hand_y))

    norm_x = (clamped_x - margin) / usable
    norm_y = (clamped_y - margin) / usable

    target_x = max(1, min(SCREEN_W - 2, norm_x * SCREEN_W))
    target_y = max(1, min(SCREEN_H - 2, norm_y * SCREEN_H))

    if abs(target_x - prev_x) < DEAD_ZONE:
        target_x = prev_x
    if abs(target_y - prev_y) < DEAD_ZONE:
        target_y = prev_y

    filter_x.min_cutoff = 0.35 + (smoothing * 3.2)
    filter_y.min_cutoff = 0.35 + (smoothing * 3.2)
    filter_x.beta = 0.015 + (smoothing * 0.09)
    filter_y.beta = 0.015 + (smoothing * 0.09)

    return filter_x.filter(target_x, now), filter_y.filter(target_y, now)


# ============================================================
# MINIMAL MONOCHROME OPENCV OVERLAY
# ============================================================

def draw_overlay(frame, fps, mode_text, margin):
    fh, fw, _ = frame.shape
    cv2.rectangle(
        frame,
        (int(fw * margin), int(fh * margin)),
        (int(fw * (1.0 - margin)), int(fh * (1.0 - margin))),
        (75, 75, 75),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(frame, f"{int(fps)} FPS", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(frame, mode_text, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)


def draw_qr_box(frame, raw_points, label):
    fw = frame.shape[1]
    pts = raw_points[0].copy()
    pts[:, 0] = fw - pts[:, 0]
    pts = pts.astype(np.int32)
    cv2.polylines(frame, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame, label, (int(pts[0][0]), max(24, int(pts[0][1]) - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )


def draw_scroll_guide(frame, anchor_x, anchor_y, curr_y):
    fh, fw, _ = frame.shape
    ax, ay, cy = int(anchor_x * fw), int(anchor_y * fh), int(curr_y * fh)
    dz_px = int(SCROLL_DEAD_ZONE * fh)
    cv2.line(frame, (ax - 30, ay), (ax + 30, ay), (210, 210, 210), 1, cv2.LINE_AA)
    cv2.circle(frame, (ax, ay), dz_px, (100, 100, 100), 1, cv2.LINE_AA)
    if abs(curr_y - anchor_y) >= SCROLL_DEAD_ZONE:
        cv2.arrowedLine(frame, (ax, ay), (ax, cy), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)


def draw_hand_skeleton(frame, landmarks, mode="MOVE"):
    fh, fw, _ = frame.shape
    points = [(int(lm.x * fw), int(lm.y * fh)) for lm in landmarks]
    bone_color = (245, 245, 245) if mode in ("DRAG", "PINCH", "SCROLL") else (165, 165, 165)

    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, points[s], points[e], bone_color, 1, cv2.LINE_AA)

    for idx, (x, y) in enumerate(points):
        color = (255, 255, 255) if idx in FINGERTIP_IDS else (125, 125, 125)
        radius = 5 if idx in FINGERTIP_IDS else 3
        cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)

    if mode in ("PINCH", "DRAG"):
        cx, cy = palm_center(landmarks)
        cv2.circle(frame, (int(cx * fw), int(cy * fh)), 13, (255, 255, 255), 1, cv2.LINE_AA)


# ============================================================
# BACKGROUND TRACKER ENGINE
# ============================================================

class AirCursorEngine:
    def __init__(self, app):
        self.app = app
        self.running = False
        self.thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _run_loop(self):
        model_path = find_model_path()
        if not os.path.exists(model_path):
            try:
                self.app.update_status("Downloading model...", "ACTIVE")
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                urllib.request.urlretrieve(MODEL_URL, model_path)
            except Exception as exc:
                print(f"[ERROR] hand_landmarker.task download failed: {exc}")
                self.app.update_status("Model missing", "ERROR")
                self.running = False
                self.app.on_engine_stopped()
                return

        cam_idx = self.app.get_camera_index()
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(cam_idx, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            self.app.update_status(f"Camera {cam_idx} unavailable", "ERROR")
            self.running = False
            self.app.on_engine_stopped()
            return

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )

        qr_detector = cv2.QRCodeDetector()
        start_time = time.perf_counter()
        last_timestamp_ms = 0
        prev_frame_time = start_time
        fps = 0.0

        prev_mouse_x, prev_mouse_y = SCREEN_W / 2.0, SCREEN_H / 2.0
        filter_x = AdaptiveOneEuroFilter()
        filter_y = AdaptiveOneEuroFilter()

        pinching = False
        pinch_start_time = None
        pinch_clicked = False
        last_click_time = 0.0

        fist_start_time = None
        is_dragging = False

        scroll_anchor_x = None
        scroll_anchor_y = None
        last_scroll_time = 0.0

        active_shortcut = None
        shortcut_start_time = None
        shortcut_triggered = False
        last_shortcut_time = 0.0

        dwell_anchor = None
        dwell_start_time = None

        tracking_paused = False
        last_qr_check = 0.0
        last_toggle_time = 0.0
        last_qr_points = None
        last_qr_seen_time = 0.0

        SHORTCUT_MAP = {
            "ROCK_ON": (("win", "d"), "Win + D"),
            "L_SIGN": (("alt", "tab"), "Alt + Tab"),
            "THREE_UP": (("win", "tab"), "Win + Tab"),
        }

        def release_drag():
            nonlocal is_dragging, fist_start_time
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            fist_start_time = None

        try:
            with HandLandmarker.create_from_options(options) as landmarker:
                while self.running:
                    ret, raw_frame = cap.read()
                    if not ret:
                        self.app.update_status("Camera frame dropped", "ERROR")
                        break

                    now = time.perf_counter()
                    smoothing = self.app.smoothing_var.get()
                    max_scroll_speed = self.app.scroll_var.get()
                    margin = self.app.margin_var.get()
                    show_preview = self.app.preview_var.get()
                    dwell_enabled = self.app.dwell_var.get()
                    qr_secret = self.app.qr_var.get().strip()

                    if (now - last_qr_check) >= QR_CHECK_INTERVAL:
                        last_qr_check = now
                        qr_data, qr_points, _ = qr_detector.detectAndDecode(raw_frame)
                        if qr_data and (qr_secret == "" or qr_data.strip() == qr_secret):
                            last_qr_points = qr_points
                            last_qr_seen_time = now
                            if (now - last_toggle_time) >= QR_COOLDOWN:
                                tracking_paused = not tracking_paused
                                last_toggle_time = now
                                release_drag()
                                filter_x.reset()
                                filter_y.reset()
                                play_ting(tracking_paused)

                    frame = cv2.flip(raw_frame, 1)

                    if last_qr_points is not None and (now - last_qr_seen_time) < 0.4:
                        draw_qr_box(
                            frame, last_qr_points,
                            "Paused" if tracking_paused else "Resumed"
                        )

                    if tracking_paused:
                        release_drag()
                        pinching = False
                        scroll_anchor_y = None
                        active_shortcut = None
                        dwell_anchor = None
                        mode_text = "Paused · Show QR"
                        state_badge = "PAUSED"
                    else:
                        state_badge = "ACTIVE"
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                        timestamp_ms = max(int((now - start_time) * 1000), last_timestamp_ms + 1)
                        last_timestamp_ms = timestamp_ms
                        result = landmarker.detect_for_video(mp_image, timestamp_ms)

                        if result.hand_landmarks:
                            landmarks = result.hand_landmarks[0]
                            pinch_ratio = get_pinch_ratio(landmarks)
                            shortcut = get_shortcut_gesture(landmarks)
                            closed_fist = is_closed_fist(landmarks)

                            if closed_fist:
                                pinching = False
                                scroll_anchor_y = None
                                active_shortcut = None
                                dwell_anchor = None
                                if fist_start_time is None:
                                    fist_start_time = now
                                mode = "DRAG"
                                if not is_dragging and (now - fist_start_time) >= FIST_HOLD_TIME:
                                    pyautogui.mouseDown()
                                    is_dragging = True
                                if is_dragging:
                                    mode_text = "Dragging"
                                    hx, hy = palm_center(landmarks)
                                    prev_mouse_x, prev_mouse_y = map_adaptive_cursor(
                                        hx, hy, prev_mouse_x, prev_mouse_y,
                                        smoothing, margin, filter_x, filter_y, now
                                    )
                                    pyautogui.moveTo(int(prev_mouse_x), int(prev_mouse_y))
                                else:
                                    mode_text = "Grabbing"

                            elif shortcut is not None:
                                release_drag()
                                pinching = False
                                scroll_anchor_y = None
                                dwell_anchor = None
                                if shortcut != active_shortcut:
                                    active_shortcut = shortcut
                                    shortcut_start_time = now
                                    shortcut_triggered = False

                                keys, label = SHORTCUT_MAP[shortcut]
                                held = now - shortcut_start_time
                                mode = "SHORTCUT"
                                if (
                                    not shortcut_triggered
                                    and held >= SHORTCUT_HOLD_TIME
                                    and (now - last_shortcut_time) >= SHORTCUT_COOLDOWN
                                ):
                                    pyautogui.hotkey(*keys)
                                    shortcut_triggered = True
                                    last_shortcut_time = now
                                    mode_text = label
                                elif shortcut_triggered:
                                    mode_text = label
                                else:
                                    pct = int(min(1.0, held / SHORTCUT_HOLD_TIME) * 100)
                                    mode_text = f"{label} ({pct}%)"

                            else:
                                release_drag()
                                active_shortcut = None

                                if not pinching and pinch_ratio <= PINCH_ENGAGE_RATIO:
                                    pinching = True
                                    pinch_start_time = now
                                    pinch_clicked = False
                                elif pinching and pinch_ratio >= PINCH_RELEASE_RATIO:
                                    pinching = False
                                    pinch_start_time = None
                                    pinch_clicked = False

                                scrolling = (not pinching) and is_scroll_gesture(landmarks)

                                if pinching:
                                    scroll_anchor_y = None
                                    dwell_anchor = None
                                    mode = "PINCH"
                                    mode_text = "Click"
                                    if (
                                        not pinch_clicked
                                        and (now - pinch_start_time) >= PINCH_HOLD_TIME
                                        and (now - last_click_time) >= CLICK_COOLDOWN
                                    ):
                                        pyautogui.click()
                                        pinch_clicked = True
                                        last_click_time = now

                                elif scrolling:
                                    dwell_anchor = None
                                    mode = "SCROLL"
                                    cx, cy = two_finger_pos(landmarks)
                                    if scroll_anchor_y is None:
                                        scroll_anchor_x, scroll_anchor_y = cx, cy

                                    offset_y = cy - scroll_anchor_y
                                    if abs(offset_y) < SCROLL_DEAD_ZONE:
                                        mode_text = "Scroll Hold"
                                    else:
                                        eff = abs(offset_y) - SCROLL_DEAD_ZONE
                                        intensity = min(1.0, eff / SCROLL_MAX_OFFSET)
                                        speed = int(
                                            AUTO_SCROLL_MIN_SPEED
                                            + (max_scroll_speed - AUTO_SCROLL_MIN_SPEED) * intensity
                                        )
                                        direction = -1 if offset_y > 0 else 1
                                        mode_text = f"Scroll {'Down' if direction < 0 else 'Up'}"
                                        if (now - last_scroll_time) >= AUTO_SCROLL_INTERVAL:
                                            pyautogui.scroll(direction * speed)
                                            last_scroll_time = now

                                    draw_scroll_guide(frame, scroll_anchor_x, scroll_anchor_y, cy)

                                else:
                                    scroll_anchor_y = None
                                    mode = "MOVE"
                                    mode_text = "Tracking"
                                    hx, hy = palm_center(landmarks)
                                    prev_mouse_x, prev_mouse_y = map_adaptive_cursor(
                                        hx, hy, prev_mouse_x, prev_mouse_y,
                                        smoothing, margin, filter_x, filter_y, now
                                    )
                                    cx_int, cy_int = int(prev_mouse_x), int(prev_mouse_y)
                                    pyautogui.moveTo(cx_int, cy_int)

                                    if dwell_enabled:
                                        if dwell_anchor is None:
                                            dwell_anchor = (cx_int, cy_int)
                                            dwell_start_time = now
                                        elif math.hypot(cx_int - dwell_anchor[0], cy_int - dwell_anchor[1]) < 16:
                                            elapsed = now - dwell_start_time
                                            progress = min(elapsed / 1.2, 1.0)
                                            fh, fw, _ = frame.shape
                                            px, py = int(hx * fw), int(hy * fh)
                                            cv2.ellipse(
                                                frame, (px, py), (20, 20), 0, 0,
                                                int(360 * progress), (245, 245, 245), 1, cv2.LINE_AA
                                            )
                                            if elapsed >= 1.2:
                                                pyautogui.click()
                                                mode_text = "Dwell Click"
                                                dwell_start_time = now + 0.6
                                        else:
                                            dwell_anchor = (cx_int, cy_int)
                                            dwell_start_time = now

                            draw_hand_skeleton(frame, landmarks, mode=mode)
                        else:
                            release_drag()
                            pinching = False
                            scroll_anchor_y = None
                            active_shortcut = None
                            dwell_anchor = None
                            mode_text = "No Hand"

                    dt = now - prev_frame_time
                    prev_frame_time = now
                    if dt > 0:
                        fps = 0.9 * fps + 0.1 * (1.0 / dt)

                    self.app.update_status(f"{mode_text} · {int(fps)} fps", state_badge)

                    if show_preview:
                        draw_overlay(frame, fps, mode_text, margin)
                        self.app.push_preview_frame(frame)
                    else:
                        self.app.clear_preview_frame()

        except Exception as exc:
            print(f"[ENGINE ERROR] {exc}")
            self.app.update_status("Engine error", "ERROR")
        finally:
            release_drag()
            cap.release()
            self.running = False
            self.app.clear_preview_frame()
            self.app.on_engine_stopped()


# ============================================================
# CLEAN MONOCHROME LAUNCHER UI
# ============================================================

class AirCursorApp(ctk.CTk):
    BG = "#0B0B0B"
    SURFACE = "#131313"
    SURFACE_ALT = "#1A1A1A"
    BORDER = "#262626"
    DIVIDER = "#1F1F1F"
    TEXT_PRIMARY = "#F3F3F3"
    TEXT_SECONDARY = "#8A8A8A"
    TEXT_MUTED = "#5C5C5C"
    WHITE = "#F5F5F5"
    BLACK = "#0B0B0B"

    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        self.title("Air Cursor")
        self.geometry("920x580")
        self.minsize(860, 540)
        self.configure(fg_color=self.BG)

        self.settings = load_settings()
        self.engine = AirCursorEngine(self)
        self._preview_busy = False

        self.smoothing_var = ctk.DoubleVar(value=self.settings["smoothing"])
        self.scroll_var = ctk.IntVar(value=self.settings["scroll_max_speed"])
        self.margin_var = ctk.DoubleVar(value=self.settings["frame_margin"])
        self.preview_var = ctk.BooleanVar(value=self.settings["show_preview"])
        self.dwell_var = ctk.BooleanVar(value=self.settings["dwell_enabled"])
        self.qr_var = ctk.StringVar(value=self.settings["qr_secret"])
        self.cam_var = ctk.StringVar(value=f"Camera {self.settings['camera_index']}")

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        # ----------------------------------------------------
        # TOP HEADER
        # ----------------------------------------------------
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=28, pady=(22, 14))

        ctk.CTkLabel(
            header,
            text="Air Cursor",
            font=("Segoe UI", 19, "bold"),
            text_color=self.TEXT_PRIMARY,
        ).pack(side="left")

        ctk.CTkLabel(
            header,
            text="2.0",
            font=("Consolas", 12),
            text_color=self.TEXT_MUTED,
        ).pack(side="left", padx=(8, 0), pady=(3, 0))

        self.launch_btn = ctk.CTkButton(
            header,
            text="Start Tracking",
            height=34,
            width=142,
            corner_radius=8,
            font=("Segoe UI", 12, "bold"),
            fg_color=self.WHITE,
            hover_color="#DCDCDC",
            text_color=self.BLACK,
            command=self._toggle_engine,
        )
        self.launch_btn.pack(side="right", padx=(12, 0))

        status_pill = ctk.CTkFrame(
            header,
            fg_color=self.SURFACE,
            border_width=1,
            border_color=self.BORDER,
            corner_radius=8,
        )
        status_pill.pack(side="right")

        self.status_dot = ctk.CTkLabel(
            status_pill,
            text="•",
            font=("Segoe UI", 14, "bold"),
            text_color=self.TEXT_MUTED,
        )
        self.status_dot.pack(side="left", padx=(12, 5), pady=4)

        self.status_label = ctk.CTkLabel(
            status_pill,
            text="Idle",
            font=("Segoe UI", 12),
            text_color=self.TEXT_SECONDARY,
        )
        self.status_label.pack(side="left", padx=(0, 12), pady=4)

        # ----------------------------------------------------
        # MAIN WORKSPACE (LEFT CONTROLS / RIGHT STAGE + GESTURES)
        # ----------------------------------------------------
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=28, pady=(0, 26))
        body.grid_columnconfigure(0, weight=0)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # LEFT PANEL: SETTINGS
        left_card = ctk.CTkFrame(
            body,
            fg_color=self.SURFACE,
            border_width=1,
            border_color=self.BORDER,
            corner_radius=12,
            width=300,
        )
        left_card.grid(row=0, column=0, padx=(0, 16), sticky="ns")
        left_card.grid_propagate(False)

        ctk.CTkLabel(
            left_card,
            text="Controls",
            font=("Segoe UI", 12, "bold"),
            text_color=self.TEXT_SECONDARY,
        ).pack(anchor="w", padx=20, pady=(18, 12))

        self._build_slider(left_card, "Smoothing", self.smoothing_var, 0.10, 0.60, "{:.2f}")
        self._build_slider(left_card, "Scroll Speed", self.scroll_var, 60, 300, "{:d}")
        self._build_slider(left_card, "Active Area Margin", self.margin_var, 0.06, 0.28, "{:.2f}")

        ctk.CTkFrame(left_card, fg_color=self.DIVIDER, height=1).pack(fill="x", padx=20, pady=8)

        # Camera Source
        cam_row = ctk.CTkFrame(left_card, fg_color="transparent")
        cam_row.pack(fill="x", padx=20, pady=6)
        ctk.CTkLabel(
            cam_row, text="Camera", font=("Segoe UI", 12), text_color=self.TEXT_PRIMARY
        ).pack(side="left")
        ctk.CTkOptionMenu(
            cam_row,
            values=["Camera 0", "Camera 1", "Camera 2"],
            variable=self.cam_var,
            width=106,
            height=26,
            corner_radius=6,
            font=("Segoe UI", 11),
            fg_color=self.SURFACE_ALT,
            button_color="#242424",
            button_hover_color="#2E2E2E",
            text_color=self.TEXT_PRIMARY,
            dropdown_fg_color=self.SURFACE,
            dropdown_text_color=self.TEXT_PRIMARY,
            dropdown_hover_color=self.SURFACE_ALT,
        ).pack(side="right")

        # Embedded Feed Toggle
        self._build_switch(left_card, "Live Preview", self.preview_var)
        self._build_switch(left_card, "Dwell Click (1.2s)", self.dwell_var)

        ctk.CTkFrame(left_card, fg_color=self.DIVIDER, height=1).pack(fill="x", padx=20, pady=8)

        # QR Mute Key
        ctk.CTkLabel(
            left_card,
            text="QR Pause Key",
            font=("Segoe UI", 12),
            text_color=self.TEXT_SECONDARY,
        ).pack(anchor="w", padx=20, pady=(2, 6))

        qr_row = ctk.CTkFrame(left_card, fg_color="transparent")
        qr_row.pack(fill="x", padx=20)

        self.qr_entry = ctk.CTkEntry(
            qr_row,
            textvariable=self.qr_var,
            height=30,
            corner_radius=6,
            font=("Consolas", 11),
            fg_color=self.BG,
            border_color=self.BORDER,
            text_color=self.TEXT_PRIMARY,
            placeholder_text="Any QR",
        )
        self.qr_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        ctk.CTkButton(
            qr_row,
            text="Show",
            width=54,
            height=30,
            corner_radius=6,
            font=("Segoe UI", 11, "bold"),
            fg_color=self.SURFACE_ALT,
            hover_color="#262626",
            border_width=1,
            border_color=self.BORDER,
            text_color=self.TEXT_PRIMARY,
            command=self._show_qr_modal,
        ).pack(side="right")

        ctk.CTkLabel(
            left_card,
            text="Press Enter to start or stop",
            font=("Segoe UI", 11),
            text_color=self.TEXT_MUTED,
        ).pack(side="bottom", anchor="w", padx=20, pady=(0, 14))

        # RIGHT COLUMN: CAMERA STAGE + COMPACT GESTURE REFERENCE
        right_col = ctk.CTkFrame(body, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.grid_rowconfigure(0, weight=1)
        right_col.grid_rowconfigure(1, weight=0)
        right_col.grid_columnconfigure(0, weight=1)

        # Embedded Camera Preview Card
        stage_card = ctk.CTkFrame(
            right_col,
            fg_color=self.SURFACE,
            border_width=1,
            border_color=self.BORDER,
            corner_radius=12,
        )
        stage_card.grid(row=0, column=0, pady=(0, 14), sticky="nsew")
        stage_card.grid_rowconfigure(0, weight=1)
        stage_card.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            stage_card,
            text="Camera feed inactive",
            font=("Segoe UI", 12),
            text_color=self.TEXT_MUTED,
            fg_color="transparent",
        )
        self.video_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # Clean 2-Column Gesture Reference Card
        gestures_card = ctk.CTkFrame(
            right_col,
            fg_color=self.SURFACE,
            border_width=1,
            border_color=self.BORDER,
            corner_radius=12,
        )
        gestures_card.grid(row=1, column=0, sticky="ew")

        ctk.CTkLabel(
            gestures_card,
            text="Gestures",
            font=("Segoe UI", 12, "bold"),
            text_color=self.TEXT_SECONDARY,
        ).pack(anchor="w", padx=20, pady=(14, 8))

        grid_box = ctk.CTkFrame(gestures_card, fg_color="transparent")
        grid_box.pack(fill="x", padx=20, pady=(0, 14))
        grid_box.grid_columnconfigure((0, 1), weight=1)

        gestures = [
            ("Open Palm", "Move cursor"),
            ("Index Pinch", "Left click"),
            ("Closed Fist", "Select & drag"),
            ("Two Fingers Up", "Auto-scroll"),
            ("Rock-On Sign", "Win + D"),
            ("L-Sign", "Alt + Tab"),
            ("Three Fingers Up", "Win + Tab"),
            ("Show QR Code", "Pause / resume"),
        ]

        for idx, (gesture, action) in enumerate(gestures):
            r = idx // 2
            c = idx % 2
            cell = ctk.CTkFrame(grid_box, fg_color="transparent")
            cell.grid(row=r, column=c, padx=(0, 18) if c == 0 else (18, 0), pady=4, sticky="ew")

            ctk.CTkLabel(
                cell, text=gesture, font=("Segoe UI", 12), text_color=self.TEXT_PRIMARY
            ).pack(side="left")

            ctk.CTkLabel(
                cell, text=action, font=("Consolas", 11), text_color=self.TEXT_MUTED
            ).pack(side="right")

        self.bind("<Return>", self._on_enter_key)

    def _build_slider(self, parent, label, var, from_, to, fmt):
        top = ctk.CTkFrame(parent, fg_color="transparent")
        top.pack(fill="x", padx=20, pady=(2, 0))

        ctk.CTkLabel(top, text=label, font=("Segoe UI", 12), text_color=self.TEXT_PRIMARY).pack(side="left")
        val_lbl = ctk.CTkLabel(
            top, text=fmt.format(var.get()), font=("Consolas", 11), text_color=self.TEXT_SECONDARY
        )
        val_lbl.pack(side="right")

        def on_slide(v):
            val_lbl.configure(text=fmt.format(int(v) if fmt == "{:d}" else float(v)))

        ctk.CTkSlider(
            parent,
            from_=from_,
            to=to,
            variable=var,
            height=14,
            fg_color="#222222",
            progress_color=self.WHITE,
            button_color=self.WHITE,
            button_hover_color="#CCCCCC",
            command=on_slide,
        ).pack(fill="x", padx=20, pady=(4, 8))

    def _build_switch(self, parent, label, var):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=5)
        ctk.CTkLabel(
            row, text=label, font=("Segoe UI", 12), text_color=self.TEXT_PRIMARY
        ).pack(side="left")
        ctk.CTkSwitch(
            row,
            text="",
            variable=var,
            width=40,
            progress_color=self.WHITE,
            fg_color="#262626",
            button_color="#CCCCCC",
            button_hover_color=self.WHITE,
        ).pack(side="right")

    def _show_qr_modal(self):
        secret = self.qr_var.get().strip() or "AIRCURSOR"
        self.qr_var.set(secret)

        modal = ctk.CTkToplevel(self)
        modal.title("QR Pause Key")
        modal.geometry("290x330")
        modal.resizable(False, False)
        modal.configure(fg_color=self.BG)
        modal.transient(self)
        modal.grab_set()

        ctk.CTkLabel(
            modal, text="Scan with phone", font=("Segoe UI", 12), text_color=self.TEXT_SECONDARY
        ).pack(pady=(20, 12))

        qr_img = qrcode.make(secret).resize((190, 190), Image.Resampling.NEAREST)
        ctk_img = ctk.CTkImage(light_image=qr_img, dark_image=qr_img, size=(190, 190))

        qr_frame = ctk.CTkFrame(modal, fg_color=self.WHITE, corner_radius=8)
        qr_frame.pack()
        ctk.CTkLabel(qr_frame, image=ctk_img, text="").pack(padx=10, pady=10)

        ctk.CTkLabel(
            modal, text=secret, font=("Consolas", 12), text_color=self.TEXT_PRIMARY
        ).pack(pady=(12, 0))

    # ================= ENGINE BRIDGE =================
    def get_camera_index(self):
        try:
            return int(self.cam_var.get().split()[-1])
        except Exception:
            return 0

    def _on_enter_key(self, event):
        if self.focus_get() != self.qr_entry._entry:
            self._toggle_engine()

    def _toggle_engine(self):
        if str(self.launch_btn.cget("state")) == "disabled":
            return
        if not self.engine.running:
            self.launch_btn.configure(
                text="Stop Tracking",
                fg_color=self.SURFACE,
                hover_color=self.SURFACE_ALT,
                border_width=1,
                border_color=self.WHITE,
                text_color=self.WHITE,
            )
            self.update_status("Starting...", "ACTIVE")
            self.engine.start()
        else:
            self.launch_btn.configure(state="disabled", text="Stopping...")
            self.engine.stop()

    def update_status(self, text, state):
        def _apply():
            self.status_label.configure(text=text)
            if state == "ACTIVE":
                self.status_dot.configure(text_color=self.WHITE)
                self.status_label.configure(text_color=self.TEXT_PRIMARY)
            elif state == "PAUSED":
                self.status_dot.configure(text_color=self.TEXT_SECONDARY)
                self.status_label.configure(text_color=self.TEXT_SECONDARY)
            elif state == "ERROR":
                self.status_dot.configure(text_color=self.WHITE)
                self.status_label.configure(text_color=self.TEXT_PRIMARY)
            else:
                self.status_dot.configure(text_color=self.TEXT_MUTED)
                self.status_label.configure(text_color=self.TEXT_SECONDARY)

        self.after(0, _apply)

    def push_preview_frame(self, bgr_frame):
        if self._preview_busy:
            return
        self._preview_busy = True
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        def _render():
            try:
                lbl_w = max(self.video_label.winfo_width() - 8, 420)
                lbl_h = max(self.video_label.winfo_height() - 8, 280)
                resized = pil_img.resize((lbl_w, lbl_h), Image.Resampling.BILINEAR)
                rounded = round_image(resized, radius=8, bg_rgb=(19, 19, 19))
                ctk_img = ctk.CTkImage(light_image=rounded, dark_image=rounded, size=(lbl_w, lbl_h))
                self.video_label.configure(image=ctk_img, text="")
                self.video_label.image = ctk_img
            finally:
                self._preview_busy = False

        self.after(0, _render)

    def clear_preview_frame(self):
        def _clear():
            self.video_label.configure(image=None, text="Camera feed inactive")
            self.video_label.image = None

        self.after(0, _clear)

    def on_engine_stopped(self):
        def _reset():
            self.launch_btn.configure(
                state="normal",
                text="Start Tracking",
                fg_color=self.WHITE,
                hover_color="#DCDCDC",
                border_width=0,
                text_color=self.BLACK,
            )
            if "error" not in self.status_label.cget("text").lower() and "missing" not in self.status_label.cget("text").lower():
                self.update_status("Idle", "IDLE")

        self.after(0, _reset)

    def _on_close(self):
        save_settings({
            "smoothing": round(float(self.smoothing_var.get()), 2),
            "scroll_max_speed": int(self.scroll_var.get()),
            "frame_margin": round(float(self.margin_var.get()), 2),
            "camera_index": self.get_camera_index(),
            "show_preview": bool(self.preview_var.get()),
            "dwell_enabled": bool(self.dwell_var.get()),
            "qr_secret": self.qr_var.get().strip(),
        })
        self.engine.stop()
        self.destroy()


if __name__ == "__main__":
    app = AirCursorApp()
    app.mainloop()