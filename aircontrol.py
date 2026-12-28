"""
AirControl - All-in-One Hand Tracking AI Interface
--------------------------------------------------
Integrated version of the 30-step roadmap.

Main features:
1. Webcam input
2. MediaPipe Hand Landmarker
3. Hand landmark detection
4. Finger-state detection
5. Gesture detection
6. Gesture stabilization
7. Virtual cursor
8. Cursor smoothing
9. Cursor dead-zone
10. Cursor acceleration / dynamic response
11. Left click
12. Double click
13. Right click
14. Scroll
15. Drag and drop
16. Pause gesture
17. Cursor ON/OFF gesture
18. Settings ON/OFF gesture
19. Volume control
20. Brightness control
21. Media controls
22. Presentation/PPT controls
23. Virtual keyboard
24. Custom gesture labels
25. Gesture action feedback
26. FPS / speed information
27. Safety cooldowns
28. Keyboard controls
29. On-screen dashboard
30. Portfolio-ready integrated UI

Requirements:
    pip install opencv-python mediapipe numpy pyautogui screen-brightness-control

Model:
    hand_landmarker.task must be in this project folder.

Run:
    python hand_tracking_all_30.py

Important:
    The program controls your real mouse and some system controls.
    Test gestures slowly at first.
"""

import os
import time
import math
import ctypes
import json
from pathlib import Path

import cv2
import numpy as np
import pyautogui
import mediapipe as mp

try:
    import screen_brightness_control as sbc
    BRIGHTNESS_AVAILABLE = True
except ImportError:
    BRIGHTNESS_AVAILABLE = False


# ============================================================
# 1. BASIC CONFIGURATION
# ============================================================

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

CAMERA_INDEX = 0

WINDOW_NAME = "AirControl - Hand Tracking AI Interface"

# Cursor mapping area.
CONTROL_LEFT = 0.10
CONTROL_RIGHT = 0.90
CONTROL_TOP = 0.10
CONTROL_BOTTOM = 0.90

# Cursor response.
BASE_SMOOTHING = 0.30
FAST_SMOOTHING = 0.62
DEAD_ZONE = 2.0

# Cursor acceleration / dynamic response.
ACCELERATION_SPEED = 80.0
MIN_ACCELERATION = 0.80
MAX_ACCELERATION = 2.50

# Gesture stabilization.
GESTURE_STABLE_FRAMES = 5

# Click thresholds.
PINCH_DISTANCE = 0.055

LEFT_CLICK_COOLDOWN = 0.60
RIGHT_CLICK_COOLDOWN = 0.80

DOUBLE_CLICK_WINDOW = 0.45
DOUBLE_CLICK_COOLDOWN = 0.80

ACTION_COOLDOWN = 0.70

# Media/volume/brightness step sizes.
VOLUME_STEP = 5
BRIGHTNESS_STEP = 5

# ============================================================
# CUSTOM TRAINABLE GESTURES
# ============================================================

CUSTOM_GESTURE_FILE = Path(__file__).with_name("custom_gestures.json")
CUSTOM_SAMPLE_COUNT = 10
CUSTOM_RECORD_SECONDS = 2.5
CUSTOM_MATCH_THRESHOLD = 0.42
CUSTOM_STABLE_FRAMES = 5
CUSTOM_ACTION_COOLDOWN = 0.90

# Built-in gestures always have priority. Custom gestures are
# evaluated mainly when the hand does not match a built-in pose.
# This prevents a trained gesture from breaking normal controls.

CUSTOM_ACTIONS = {
    "1": ("Play / Pause", "play_pause"),
    "2": ("Next Track", "next"),
    "3": ("Previous Track", "previous"),
    "4": ("Volume Up", "volume_up"),
    "5": ("Volume Down", "volume_down"),
    "6": ("Brightness Up", "brightness_up"),
    "7": ("Brightness Down", "brightness_down"),
    "8": ("PPT Next", "ppt_next"),
    "9": ("PPT Previous", "ppt_previous"),
    "0": ("Cursor Toggle", "cursor_toggle"),
    "A": ("Settings Toggle", "settings_toggle"),
    "P": ("Pause / Resume", "pause_toggle"),
    "K": ("Virtual Keyboard", "keyboard_toggle"),
    "N": ("No Action", "none"),
}

# ============================================================
# 2. SCREEN INFORMATION
# ============================================================

SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

pyautogui.PAUSE = 0.02

# ============================================================
# 3. MEDIAPIPE TASKS API
# ============================================================

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions


# ============================================================
# 4. GLOBAL STATE
# ============================================================

cursor_enabled = True
left_click_enabled = True
right_click_enabled = True
scroll_enabled = True
drag_enabled = True
gesture_enabled = True

settings_visible = True
paused = False

dragging = False

previous_raw_x = None
previous_raw_y = None

previous_mouse_x = float(SCREEN_WIDTH / 2)
previous_mouse_y = float(SCREEN_HEIGHT / 2)

current_speed = 0.0
current_acceleration = 1.0

previous_gesture = "NONE"
stable_gesture = "NONE"
gesture_frame_count = 0

last_pinch_time = 0.0
last_double_click_time = 0.0
last_right_click_time = 0.0

last_action_time = 0.0

last_scroll_y = None

last_thumb_toggle = 0.0
last_settings_toggle = 0.0

last_volume_action = 0.0
last_brightness_action = 0.0
last_media_action = 0.0
last_ppt_action = 0.0

action_message = "System Ready"
action_message_until = 0.0

virtual_keyboard_visible = False
keyboard_shift = False
typed_text = ""

# Custom gesture state.
custom_gestures = {}
custom_gesture_name = "NONE"
custom_gesture_distance = 999.0
custom_gesture_confidence = 0.0
custom_previous_match = "NONE"
custom_stable_match = "NONE"
custom_match_frames = 0
last_custom_action_time = 0.0
custom_training_active = False

# FPS.
fps = 0.0
fps_counter = 0
fps_timer = time.perf_counter()


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def show_message(text, duration=1.2):
    global action_message, action_message_until
    action_message = text
    action_message_until = time.perf_counter() + duration


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2 +
        (a.z - b.z) ** 2
    )


def map_hand_to_screen(x, y):
    """
    Convert normalized MediaPipe coordinates to screen coordinates.
    """

    x = clamp(
        (x - CONTROL_LEFT) / (CONTROL_RIGHT - CONTROL_LEFT),
        0.0,
        1.0
    )

    y = clamp(
        (y - CONTROL_TOP) / (CONTROL_BOTTOM - CONTROL_TOP),
        0.0,
        1.0
    )

    screen_x = x * SCREEN_WIDTH
    screen_y = y * SCREEN_HEIGHT

    return screen_x, screen_y


def apply_dead_zone(old_x, old_y, new_x, new_y):
    dx = new_x - old_x
    dy = new_y - old_y

    if math.sqrt(dx * dx + dy * dy) < DEAD_ZONE:
        return old_x, old_y

    return new_x, new_y


def get_fingers(hand):
    """
    Returns:
        thumb, index, middle, ring, little
    """

    # This project uses a mirrored webcam image.
    thumb = hand[4].x < hand[3].x

    index = hand[8].y < hand[6].y
    middle = hand[12].y < hand[10].y
    ring = hand[16].y < hand[14].y
    little = hand[20].y < hand[18].y

    return thumb, index, middle, ring, little


def detect_gesture(hand):
    thumb, index, middle, ring, little = get_fingers(hand)

    total = sum([
        thumb,
        index,
        middle,
        ring,
        little
    ])

    # Point
    if index and not middle and not ring and not little:
        return "POINT"

    # Two fingers
    if index and middle and not ring and not little:
        return "TWO FINGERS"

    # Three fingers
    if index and middle and ring and not little:
        return "THREE FINGERS"

    # Thumb only
    if thumb and not index and not middle and not ring and not little:
        return "THUMB ONLY"

    # Open hand
    if total >= 4:
        return "OPEN HAND"

    # Fist
    if total == 0:
        return "FIST"

    return "OTHER"


def stabilize_gesture(gesture):
    global previous_gesture
    global stable_gesture
    global gesture_frame_count

    if gesture == previous_gesture:
        gesture_frame_count += 1
    else:
        previous_gesture = gesture
        gesture_frame_count = 1

    if gesture_frame_count >= GESTURE_STABLE_FRAMES:
        stable_gesture = gesture

    return stable_gesture


def release_drag():
    global dragging

    if dragging:
        pyautogui.mouseUp()
        dragging = False
        show_message("Drag Released")


# ============================================================
# 6. SYSTEM CONTROLS
# ============================================================

def volume_up():
    global last_volume_action

    now = time.perf_counter()

    if now - last_volume_action < 0.20:
        return

    last_volume_action = now

    for _ in range(VOLUME_STEP // 2):
        pyautogui.press("volumeup")

    show_message("Volume +")


def volume_down():
    global last_volume_action

    now = time.perf_counter()

    if now - last_volume_action < 0.20:
        return

    last_volume_action = now

    for _ in range(VOLUME_STEP // 2):
        pyautogui.press("volumedown")

    show_message("Volume -")


def volume_mute():
    global last_volume_action

    now = time.perf_counter()

    if now - last_volume_action < 0.50:
        return

    last_volume_action = now
    pyautogui.press("volumemute")
    show_message("Volume Mute")


def brightness_up():
    global last_brightness_action

    if not BRIGHTNESS_AVAILABLE:
        show_message("Brightness module missing")
        return

    now = time.perf_counter()

    if now - last_brightness_action < 0.40:
        return

    last_brightness_action = now

    try:
        current = sbc.get_brightness(display=0)

        if isinstance(current, list):
            current = current[0]

        new_value = clamp(
            int(current) + BRIGHTNESS_STEP,
            0,
            100
        )

        sbc.set_brightness(new_value, display=0)
        show_message(f"Brightness {new_value}%")

    except Exception:
        show_message("Brightness unavailable")


def brightness_down():
    global last_brightness_action

    if not BRIGHTNESS_AVAILABLE:
        show_message("Brightness module missing")
        return

    now = time.perf_counter()

    if now - last_brightness_action < 0.40:
        return

    last_brightness_action = now

    try:
        current = sbc.get_brightness(display=0)

        if isinstance(current, list):
            current = current[0]

        new_value = clamp(
            int(current) - BRIGHTNESS_STEP,
            0,
            100
        )

        sbc.set_brightness(new_value, display=0)
        show_message(f"Brightness {new_value}%")

    except Exception:
        show_message("Brightness unavailable")


def media_play_pause():
    global last_media_action

    now = time.perf_counter()

    if now - last_media_action < 0.70:
        return

    last_media_action = now
    pyautogui.press("playpause")
    show_message("Play / Pause")


def media_next():
    global last_media_action

    now = time.perf_counter()

    if now - last_media_action < 0.70:
        return

    last_media_action = now
    pyautogui.press("nexttrack")
    show_message("Next Track")


def media_previous():
    global last_media_action

    now = time.perf_counter()

    if now - last_media_action < 0.70:
        return

    last_media_action = now
    pyautogui.press("prevtrack")
    show_message("Previous Track")


def ppt_next():
    global last_ppt_action

    now = time.perf_counter()

    if now - last_ppt_action < 0.50:
        return

    last_ppt_action = now
    pyautogui.press("right")
    show_message("PPT Next")


def ppt_previous():
    global last_ppt_action

    now = time.perf_counter()

    if now - last_ppt_action < 0.50:
        return

    last_ppt_action = now
    pyautogui.press("left")
    show_message("PPT Previous")


def ppt_start():
    global last_ppt_action

    now = time.perf_counter()

    if now - last_ppt_action < 0.80:
        return

    last_ppt_action = now
    pyautogui.press("f5")
    show_message("PPT Start")


def ppt_end():
    global last_ppt_action

    now = time.perf_counter()

    if now - last_ppt_action < 0.80:
        return

    last_ppt_action = now
    pyautogui.press("esc")
    show_message("PPT End")


# ============================================================
# 7. VIRTUAL KEYBOARD
# ============================================================

KEYBOARD_ROWS = [
    list("1234567890"),
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),
]

SPECIAL_KEYS = [
    "SPACE",
    "BACK",
    "ENTER",
    "SHIFT",
]


def draw_virtual_keyboard(frame):
    h, w = frame.shape[:2]

    keyboard_x = 50
    keyboard_y = 330

    key_w = 72
    key_h = 45
    gap = 7

    for row_index, row in enumerate(KEYBOARD_ROWS):

        row_width = len(row) * key_w + (len(row) - 1) * gap
        start_x = int((w - row_width) / 2)

        for col_index, key in enumerate(row):

            x1 = start_x + col_index * (key_w + gap)
            y1 = keyboard_y + row_index * (key_h + gap)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x1 + key_w, y1 + key_h),
                (180, 180, 180),
                2
            )

            display_key = key.lower() if not keyboard_shift else key

            cv2.putText(
                frame,
                display_key,
                (x1 + 23, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

    # Special row
    y = keyboard_y + 4 * (key_h + gap) + 5

    special_widths = {
        "SPACE": 260,
        "BACK": 100,
        "ENTER": 100,
        "SHIFT": 100,
    }

    current_x = 100

    for key in SPECIAL_KEYS:

        width = special_widths[key]

        cv2.rectangle(
            frame,
            (current_x, y),
            (current_x + width, y + key_h),
            (180, 180, 180),
            2
        )

        cv2.putText(
            frame,
            key,
            (current_x + 12, y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        current_x += width + gap

    # Typed text
    cv2.rectangle(
        frame,
        (40, 260),
        (w - 40, 310),
        (30, 30, 30),
        -1
    )

    display_text = typed_text[-60:]

    cv2.putText(
        frame,
        display_text,
        (55, 295),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


def keyboard_key_from_position(x, y, frame_width, frame_height):
    """
    Convert camera pixel coordinates into a virtual keyboard key.
    """

    keyboard_x = 50
    keyboard_y = 330

    key_w = 72
    key_h = 45
    gap = 7

    for row_index, row in enumerate(KEYBOARD_ROWS):

        row_width = len(row) * key_w + (len(row) - 1) * gap
        start_x = int((frame_width - row_width) / 2)

        for col_index, key in enumerate(row):

            x1 = start_x + col_index * (key_w + gap)
            y1 = keyboard_y + row_index * (key_h + gap)

            if (
                x1 <= x <= x1 + key_w
                and
                y1 <= y <= y1 + key_h
            ):
                return key

    y = keyboard_y + 4 * (key_h + gap) + 5

    special_widths = {
        "SPACE": 260,
        "BACK": 100,
        "ENTER": 100,
        "SHIFT": 100,
    }

    current_x = 100

    for key in SPECIAL_KEYS:

        width = special_widths[key]

        if (
            current_x <= x <= current_x + width
            and
            y <= y <= y + key_h
        ):
            return key

        current_x += width + gap

    return None


def press_virtual_key(key):
    global typed_text
    global keyboard_shift

    if key is None:
        return

    if key in list("1234567890"):
        typed_text += key
        pyautogui.write(key)
        return

    if key in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        letter = key if keyboard_shift else key.lower()

        typed_text += letter
        pyautogui.write(letter)

        if keyboard_shift:
            keyboard_shift = False

        return

    if key == "SPACE":
        typed_text += " "
        pyautogui.press("space")
        return

    if key == "BACK":
        typed_text = typed_text[:-1]
        pyautogui.press("backspace")
        return

    if key == "ENTER":
        pyautogui.press("enter")
        typed_text += "\n"
        return

    if key == "SHIFT":
        keyboard_shift = not keyboard_shift
        show_message(
            "Shift ON" if keyboard_shift else "Shift OFF"
        )


# ============================================================
# 8. CUSTOM GESTURE AI ENGINE
# ============================================================

def load_custom_gestures():
    """Load user-trained gestures from JSON."""
    global custom_gestures

    if not CUSTOM_GESTURE_FILE.exists():
        custom_gestures = {}
        return

    try:
        with open(CUSTOM_GESTURE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        custom_gestures = data.get("gestures", {})

    except Exception as e:
        print("Could not load custom gestures:", e)
        custom_gestures = {}


def save_custom_gestures():
    """Save all trained gestures to JSON."""
    data = {
        "version": 1,
        "gestures": custom_gestures,
    }

    with open(CUSTOM_GESTURE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def normalize_landmarks(hand):
    """
    Convert 21 MediaPipe landmarks into a scale-independent feature vector.

    Wrist becomes the origin and all coordinates are divided by the
    largest landmark distance from the wrist. This makes the gesture
    less dependent on how close the hand is to the camera.
    """
    if hand is None or len(hand) != 21:
        return None

    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand],
        dtype=np.float32
    )

    # Wrist is landmark 0.
    points = points - points[0]

    scale = float(np.max(np.linalg.norm(points, axis=1)))

    if scale < 1e-6:
        return None

    points = points / scale

    return points.flatten().tolist()


def landmark_distance(vector_a, vector_b):
    """Return normalized RMSE between two landmark vectors."""
    try:
        a = np.asarray(vector_a, dtype=np.float32)
        b = np.asarray(vector_b, dtype=np.float32)
    except (ValueError, TypeError):
        # A malformed/non-numeric sample (hand-edited or corrupted
        # custom_gestures.json) should be treated as "no match", not
        # crash gesture recognition for every other trained gesture.
        return 999.0

    if a.shape != b.shape:
        return 999.0

    return float(np.sqrt(np.mean((a - b) ** 2)))


def recognize_custom_gesture(hand):
    """
    Find the nearest trained gesture sample.

    Returns:
        (name, distance, confidence)
    """
    if not custom_gestures:
        return "NONE", 999.0, 0.0

    vector = normalize_landmarks(hand)

    if vector is None:
        return "NONE", 999.0, 0.0

    best_name = "NONE"
    best_distance = 999.0

    for name, info in custom_gestures.items():
        samples = info.get("samples", [])

        for sample in samples:
            d = landmark_distance(vector, sample)

            if d < best_distance:
                best_distance = d
                best_name = name

    if best_distance > CUSTOM_MATCH_THRESHOLD:
        return "NONE", best_distance, 0.0

    confidence = max(
        0.0,
        min(
            1.0,
            1.0 - (best_distance / CUSTOM_MATCH_THRESHOLD)
        )
    )

    return best_name, best_distance, confidence


def stabilize_custom_gesture(name):
    """Require several consecutive frames before accepting a match."""
    global custom_previous_match
    global custom_stable_match
    global custom_match_frames

    if name == custom_previous_match:
        custom_match_frames += 1
    else:
        custom_previous_match = name
        custom_match_frames = 1

    if custom_match_frames >= CUSTOM_STABLE_FRAMES:
        custom_stable_match = name

    return custom_stable_match


def choose_custom_action():
    """Ask the user which predefined action the new gesture should perform."""
    print()
    print("Choose an action for this custom gesture:")

    for key, (label, _) in CUSTOM_ACTIONS.items():
        print(f"  {key} -> {label}")

    while True:
        choice = input("Action: ").strip().upper()

        if choice in CUSTOM_ACTIONS:
            return CUSTOM_ACTIONS[choice]

        print("Invalid choice. Please choose one of the listed keys.")


def record_custom_gesture(cap, landmarker, start_time, last_timestamp_ms):
    """
    Record a new gesture directly from the live camera.

    Press R in the main window, enter a name in the terminal, then hold
    the desired pose. Ten normalized landmark samples are collected.
    """
    global custom_training_active

    if custom_training_active:
        return last_timestamp_ms

    custom_training_active = True

    try:
        print()
        print("=" * 60)
        print("CUSTOM GESTURE TRAINING")
        print("=" * 60)
        print("Use a short unique name, for example: MyPlay")
        print("Do not use a built-in gesture name.")

        name = input("Gesture name: ").strip()

        if not name:
            print("Training cancelled: empty name.")
            return last_timestamp_ms

        # Avoid accidental duplicate names.
        if name.upper() in {
            "POINT",
            "TWO FINGERS",
            "THREE FINGERS",
            "THUMB ONLY",
            "OPEN HAND",
            "FIST",
        }:
            print("That name is reserved for a built-in gesture.")
            return last_timestamp_ms

        action_label, action_id = choose_custom_action()

        print()
        print(f"Training: {name}")
        print(f"Action: {action_label}")
        print(f"Hold the pose for about {CUSTOM_RECORD_SECONDS:.1f} seconds.")
        print("Press ESC during recording to cancel.")

        samples = []
        record_start = time.perf_counter()
        next_sample_time = 0.0

        while time.perf_counter() - record_start < CUSTOM_RECORD_SECONDS:
            ret, frame = cap.read()

            if not ret:
                print("Camera frame could not be read during training.")
                break

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1

            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            elapsed = time.perf_counter() - record_start
            progress = min(1.0, elapsed / CUSTOM_RECORD_SECONDS)

            # Draw training interface.
            cv2.rectangle(
                frame,
                (20, 20),
                (frame_width - 20, 150),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                frame,
                f"TRAINING: {name}",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {len(samples)}/{CUSTOM_SAMPLE_COUNT}",
                (40, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (220, 220, 220),
                2
            )

            cv2.rectangle(
                frame,
                (40, 115),
                (frame_width - 40, 130),
                (80, 80, 80),
                -1
            )

            cv2.rectangle(
                frame,
                (40, 115),
                (40 + int((frame_width - 80) * progress), 130),
                (255, 255, 255),
                -1
            )

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                vector = normalize_landmarks(hand)

                if vector is not None and len(samples) < CUSTOM_SAMPLE_COUNT:
                    # Sample at roughly 4 Hz.
                    if elapsed >= next_sample_time:
                        samples.append(vector)
                        next_sample_time = elapsed + 0.24

                draw_hand_landmarks(frame, hand)

                cv2.putText(
                    frame,
                    "HAND DETECTED - HOLD STEADY",
                    (40, frame_height - 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )
            else:
                cv2.putText(
                    frame,
                    "SHOW YOUR HAND TO THE CAMERA",
                    (40, frame_height - 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                samples = []
                print("Training cancelled.")
                break

        if len(samples) < 5:
            print(f"Training failed: only {len(samples)} samples recorded.")
            print("Try again with your hand clearly visible.")
            return last_timestamp_ms

        custom_gestures[name] = {
            "action": action_id,
            "samples": samples,
        }

        save_custom_gestures()

        print()
        print("SUCCESS!")
        print(f"Gesture: {name}")
        print(f"Samples: {len(samples)}")
        print(f"Action: {action_label}")
        print(f"Saved to: {CUSTOM_GESTURE_FILE}")
        print("=" * 60)

        show_message(f"Trained: {name}", 2.0)

    finally:
        custom_training_active = False

    return last_timestamp_ms


def execute_custom_action(action):
    """Execute only predefined actions assigned to custom gestures."""
    global cursor_enabled
    global settings_visible
    global paused
    global virtual_keyboard_visible
    global last_custom_action_time

    now = time.perf_counter()

    if now - last_custom_action_time < CUSTOM_ACTION_COOLDOWN:
        return

    last_custom_action_time = now

    if action == "play_pause":
        media_play_pause()

    elif action == "next":
        media_next()

    elif action == "previous":
        media_previous()

    elif action == "volume_up":
        volume_up()

    elif action == "volume_down":
        volume_down()

    elif action == "brightness_up":
        brightness_up()

    elif action == "brightness_down":
        brightness_down()

    elif action == "ppt_next":
        ppt_next()

    elif action == "ppt_previous":
        ppt_previous()

    elif action == "cursor_toggle":
        cursor_enabled = not cursor_enabled
        if not cursor_enabled:
            release_drag()
        show_message("Cursor ON" if cursor_enabled else "Cursor OFF")

    elif action == "settings_toggle":
        settings_visible = not settings_visible
        show_message("Settings ON" if settings_visible else "Settings OFF")

    elif action == "pause_toggle":
        paused = not paused
        if paused:
            release_drag()
        show_message("PAUSED" if paused else "ACTIVE")

    elif action == "keyboard_toggle":
        virtual_keyboard_visible = not virtual_keyboard_visible
        show_message(
            "Virtual Keyboard ON"
            if virtual_keyboard_visible
            else
            "Virtual Keyboard OFF"
        )


def handle_custom_gesture(hand, built_in_gesture):
    """
    Recognize and trigger a user-trained gesture.

    Built-in gestures get priority. Custom gestures are checked when the
    built-in classifier returns OTHER, which keeps the original controls
    stable while allowing user-defined gestures to layer on top.
    """
    global custom_gesture_name
    global custom_gesture_distance
    global custom_gesture_confidence

    # Built-in gesture priority.
    if built_in_gesture not in ("OTHER", "NONE"):
        custom_gesture_name = "NONE"
        custom_gesture_distance = 999.0
        custom_gesture_confidence = 0.0
        stabilize_custom_gesture("NONE")
        return "NONE"

    name, d, confidence = recognize_custom_gesture(hand)

    custom_gesture_name = name
    custom_gesture_distance = d
    custom_gesture_confidence = confidence

    stable = stabilize_custom_gesture(name)

    if (
        stable != "NONE"
        and stable == name
        and custom_previous_match == stable
        and custom_match_frames == CUSTOM_STABLE_FRAMES
    ):
        info = custom_gestures.get(stable, {})
        action = info.get("action", "none")
        execute_custom_action(action)

    return stable


def delete_custom_gesture():
    """Delete one trained gesture from JSON."""
    if not custom_gestures:
        print("No custom gestures saved.")
        return

    print()
    print("Saved custom gestures:")
    names = list(custom_gestures.keys())

    for i, name in enumerate(names, 1):
        action = custom_gestures[name].get("action", "none")
        print(f"  {i}. {name} -> {action}")

    choice = input("Enter gesture number to delete (or blank to cancel): ").strip()

    if not choice:
        return

    try:
        index = int(choice) - 1
        name = names[index]
    except (ValueError, IndexError):
        print("Invalid selection.")
        return

    del custom_gestures[name]
    save_custom_gestures()
    print(f"Deleted custom gesture: {name}")
    show_message(f"Deleted: {name}", 1.5)


def show_custom_gestures():
    """Print and display the current custom gesture library."""
    print()
    print("=" * 60)
    print("CUSTOM GESTURE LIBRARY")
    print("=" * 60)

    if not custom_gestures:
        print("No custom gestures trained yet.")
    else:
        for name, info in custom_gestures.items():
            action = info.get("action", "none")
            count = len(info.get("samples", []))
            print(f"{name} -> {action} ({count} samples)")

    print("=" * 60)
    show_message(
        f"Custom gestures: {len(custom_gestures)}",
        2.0
    )


# ============================================================
# 9. DRAWING FUNCTIONS
# ============================================================

def draw_hand_landmarks(frame, hand):
    h, w = frame.shape[:2]

    points = []

    for landmark in hand:
        px = int(landmark.x * w)
        py = int(landmark.y * h)

        points.append((px, py))

        cv2.circle(
            frame,
            (px, py),
            4,
            (255, 255, 255),
            -1
        )

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17)
    ]

    for a, b in connections:

        cv2.line(
            frame,
            points[a],
            points[b],
            (180, 180, 180),
            2
        )


def draw_control_area(frame):
    h, w = frame.shape[:2]

    x1 = int(CONTROL_LEFT * w)
    x2 = int(CONTROL_RIGHT * w)

    y1 = int(CONTROL_TOP * h)
    y2 = int(CONTROL_BOTTOM * h)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (100, 100, 100),
        2
    )

    cv2.putText(
        frame,
        "CURSOR AREA",
        (x1 + 10, y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1
    )


def draw_dashboard(frame, gesture):
    h, w = frame.shape[:2]

    panel_x1 = 10
    panel_y1 = 10
    panel_x2 = 310
    panel_y2 = 285

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (panel_x1, panel_y1),
        (panel_x2, panel_y2),
        (20, 20, 20),
        -1
    )

    frame[:] = cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0
    )

    cv2.rectangle(
        frame,
        (panel_x1, panel_y1),
        (panel_x2, panel_y2),
        (150, 150, 150),
        1
    )

    lines = [
        "AIRCONTROL",
        f"Gesture : {gesture}",
        f"Cursor  : {'ON' if cursor_enabled else 'OFF'}",
        f"Left    : {'ON' if left_click_enabled else 'OFF'}",
        f"Right   : {'ON' if right_click_enabled else 'OFF'}",
        f"Scroll  : {'ON' if scroll_enabled else 'OFF'}",
        f"Drag    : {'ON' if drag_enabled else 'OFF'}",
        f"Speed   : {current_speed:.1f}",
        f"Accel   : {current_acceleration:.2f}x",
        f"FPS     : {fps:.1f}",
        f"Mode    : {'PAUSED' if paused else 'ACTIVE'}",
    ]

    y = 35

    for i, text in enumerate(lines):

        scale = 0.70 if i == 0 else 0.48
        thickness = 2 if i == 0 else 1

        cv2.putText(
            frame,
            text,
            (22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thickness
        )

        y += 23


def draw_settings(frame):
    if not settings_visible:
        return

    h, w = frame.shape[:2]

    x1 = w - 300
    y1 = 10
    x2 = w - 10
    y2 = 265

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (25, 25, 25),
        -1
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (150, 150, 150),
        1
    )

    title = "CONTROLS"

    cv2.putText(
        frame,
        title,
        (x1 + 15, y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    controls = [
        "1 Cursor",
        "2 Left Click",
        "3 Right Click",
        "4 Scroll",
        "5 Drag",
        "6 Gestures",
        "S Settings",
        "V Virtual Keyboard",
        "Q / ESC Exit",
    ]

    y = y1 + 52

    for text in controls:

        cv2.putText(
            frame,
            text,
            (x1 + 15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 220, 220),
            1
        )

        y += 22


def draw_action_message(frame):
    if time.perf_counter() > action_message_until:
        return

    h, w = frame.shape[:2]

    text_size = cv2.getTextSize(
        action_message,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        2
    )[0]

    x = int((w - text_size[0]) / 2)
    y = h - 25

    cv2.putText(
        frame,
        action_message,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )


# ============================================================
# 10. CURSOR CONTROL
# ============================================================

def update_cursor(hand, gesture):
    global previous_raw_x
    global previous_raw_y
    global previous_mouse_x
    global previous_mouse_y
    global current_speed
    global current_acceleration

    if not cursor_enabled:
        return

    if gesture != "POINT":
        previous_raw_x = None
        previous_raw_y = None
        return

    index_tip = hand[8]

    raw_x, raw_y = map_hand_to_screen(
        index_tip.x,
        index_tip.y
    )

    # First frame after entering POINT.
    if previous_raw_x is None:
        previous_raw_x = raw_x
        previous_raw_y = raw_y
        return

    raw_dx = raw_x - previous_raw_x
    raw_dy = raw_y - previous_raw_y

    speed = math.sqrt(
        raw_dx ** 2 +
        raw_dy ** 2
    )

    current_speed = speed

    speed_ratio = clamp(
        speed / ACCELERATION_SPEED,
        0.0,
        1.0
    )

    current_acceleration = (
        MIN_ACCELERATION
        +
        speed_ratio *
        (MAX_ACCELERATION - MIN_ACCELERATION)
    )

    # Acceleration is applied to the hand movement.
    accelerated_x = (
        previous_mouse_x
        +
        raw_dx * current_acceleration
    )

    accelerated_y = (
        previous_mouse_y
        +
        raw_dy * current_acceleration
    )

    # Also keep the absolute hand position as a soft target.
    absolute_target_x = (
        previous_mouse_x
        +
        (raw_x - previous_mouse_x)
        * BASE_SMOOTHING
    )

    absolute_target_y = (
        previous_mouse_y
        +
        (raw_y - previous_mouse_y)
        * BASE_SMOOTHING
    )

    # Blend velocity response with absolute tracking.
    target_x = (
        accelerated_x * 0.55
        +
        absolute_target_x * 0.45
    )

    target_y = (
        accelerated_y * 0.55
        +
        absolute_target_y * 0.45
    )

    # Faster hand movement gets faster cursor response.
    dynamic_smoothing = (
        BASE_SMOOTHING
        +
        speed_ratio *
        (FAST_SMOOTHING - BASE_SMOOTHING)
    )

    new_x = (
        previous_mouse_x
        +
        (target_x - previous_mouse_x)
        * dynamic_smoothing
    )

    new_y = (
        previous_mouse_y
        +
        (target_y - previous_mouse_y)
        * dynamic_smoothing
    )

    new_x, new_y = apply_dead_zone(
        previous_mouse_x,
        previous_mouse_y,
        new_x,
        new_y
    )

    new_x = clamp(
        new_x,
        0,
        SCREEN_WIDTH - 1
    )

    new_y = clamp(
        new_y,
        0,
        SCREEN_HEIGHT - 1
    )

    try:
        pyautogui.moveTo(
            int(new_x),
            int(new_y),
            duration=0
        )
    except Exception:
        pass

    previous_mouse_x = new_x
    previous_mouse_y = new_y

    previous_raw_x = raw_x
    previous_raw_y = raw_y


# ============================================================
# 11. CLICK / DOUBLE CLICK / RIGHT CLICK
# ============================================================

def handle_clicks(hand, gesture):
    global last_pinch_time
    global last_double_click_time
    global last_right_click_time

    now = time.perf_counter()

    thumb = hand[4]
    index = hand[8]
    middle = hand[12]

    thumb_index_distance = distance(
        thumb,
        index
    )

    thumb_middle_distance = distance(
        thumb,
        middle
    )

    # Left click / double click.
    if left_click_enabled:

        pinch_now = (
            thumb_index_distance
            < PINCH_DISTANCE
        )

        if pinch_now:

            if (
                now - last_pinch_time
                > 0.15
            ):

                if (
                    now - last_pinch_time
                    <= DOUBLE_CLICK_WINDOW
                    and
                    now - last_double_click_time
                    > DOUBLE_CLICK_COOLDOWN
                ):
                    pyautogui.doubleClick()
                    last_double_click_time = now
                    show_message("Double Click")

                elif (
                    now - last_pinch_time
                    > LEFT_CLICK_COOLDOWN
                ):
                    pyautogui.click()
                    show_message("Left Click")

                last_pinch_time = now

    # Right click.
    if right_click_enabled:

        right_pinch = (
            thumb_middle_distance
            < PINCH_DISTANCE
        )

        if (
            right_pinch
            and
            now - last_right_click_time
            > RIGHT_CLICK_COOLDOWN
        ):
            pyautogui.rightClick()
            last_right_click_time = now
            show_message("Right Click")


# ============================================================
# 12. SCROLL
# ============================================================

def handle_scroll(hand, gesture):
    global last_scroll_y

    if not scroll_enabled:
        last_scroll_y = None
        return

    if gesture != "TWO FINGERS":
        last_scroll_y = None
        return

    middle_y = hand[12].y

    if last_scroll_y is None:
        last_scroll_y = middle_y
        return

    movement = middle_y - last_scroll_y

    if abs(movement) > 0.015:

        if movement < 0:
            pyautogui.scroll(2)
            show_message("Scroll Up", 0.4)
        else:
            pyautogui.scroll(-2)
            show_message("Scroll Down", 0.4)

        last_scroll_y = middle_y


# ============================================================
# 13. DRAG
# ============================================================

def handle_drag(gesture):
    global dragging

    if not drag_enabled:
        release_drag()
        return

    if gesture == "FIST":

        if not dragging:
            pyautogui.mouseDown()
            dragging = True
            show_message("Dragging")

    else:
        release_drag()


# ============================================================
# 14. SPECIAL GESTURES
# ============================================================

def handle_special_gestures(gesture):
    global cursor_enabled
    global settings_visible
    global paused
    global last_thumb_toggle
    global last_settings_toggle

    now = time.perf_counter()

    # Open hand = pause.
    if gesture == "OPEN HAND":

        if not paused:
            paused = True
            release_drag()
            show_message("PAUSED")

        return

    # Thumb only = cursor ON/OFF.
    if gesture == "THUMB ONLY":

        if now - last_thumb_toggle > 1.0:

            cursor_enabled = not cursor_enabled
            last_thumb_toggle = now

            if not cursor_enabled:
                release_drag()

            show_message(
                "Cursor ON"
                if cursor_enabled
                else
                "Cursor OFF"
            )

    # Three fingers = settings.
    if gesture == "THREE FINGERS":

        if now - last_settings_toggle > 1.0:

            settings_visible = not settings_visible
            last_settings_toggle = now

            show_message(
                "Settings ON"
                if settings_visible
                else
                "Settings OFF"
            )


# ============================================================
# 15. KEYBOARD COMMANDS
# ============================================================

def keyboard_controls(key):
    global cursor_enabled
    global left_click_enabled
    global right_click_enabled
    global scroll_enabled
    global drag_enabled
    global gesture_enabled
    global settings_visible
    global paused
    global virtual_keyboard_visible

    if key == ord("1"):
        cursor_enabled = not cursor_enabled
        show_message(
            "Cursor ON"
            if cursor_enabled
            else
            "Cursor OFF"
        )

    elif key == ord("2"):
        left_click_enabled = not left_click_enabled
        show_message(
            "Left Click ON"
            if left_click_enabled
            else
            "Left Click OFF"
        )

    elif key == ord("3"):
        right_click_enabled = not right_click_enabled
        show_message(
            "Right Click ON"
            if right_click_enabled
            else
            "Right Click OFF"
        )

    elif key == ord("4"):
        scroll_enabled = not scroll_enabled
        show_message(
            "Scroll ON"
            if scroll_enabled
            else
            "Scroll OFF"
        )

    elif key == ord("5"):
        drag_enabled = not drag_enabled

        if not drag_enabled:
            release_drag()

        show_message(
            "Drag ON"
            if drag_enabled
            else
            "Drag OFF"
        )

    elif key == ord("6"):
        gesture_enabled = not gesture_enabled
        show_message(
            "Gestures ON"
            if gesture_enabled
            else
            "Gestures OFF"
        )

    elif key in (ord("s"), ord("S")):
        settings_visible = not settings_visible
        show_message(
            "Settings ON"
            if settings_visible
            else
            "Settings OFF"
        )

    elif key in (ord("v"), ord("V")):
        virtual_keyboard_visible = (
            not virtual_keyboard_visible
        )

        show_message(
            "Virtual Keyboard ON"
            if virtual_keyboard_visible
            else
            "Virtual Keyboard OFF"
        )

    elif key in (ord("r"), ord("R")):
        # Training is started from the main loop because it needs access
        # to the live MediaPipe landmarker and camera.
        show_message("Training mode: follow terminal instructions", 2.0)

    elif key in (ord("g"), ord("G")):
        show_custom_gestures()

    elif key in (ord("d"), ord("D")):
        delete_custom_gesture()

    elif key == ord("p"):
        paused = not paused

        if paused:
            release_drag()

        show_message(
            "PAUSED"
            if paused
            else
            "ACTIVE"
        )

    # Media.
    elif key == ord(" "):
        media_play_pause()

    elif key == ord("n"):
        media_next()

    elif key == ord("b"):
        media_previous()

    # Volume.
    elif key == ord("+"):
        volume_up()

    elif key == ord("-"):
        volume_down()

    # Brightness.
    elif key == ord("]"):
        brightness_up()

    elif key == ord("["):
        brightness_down()

    # PPT.
    elif key == ord(">"):
        ppt_next()

    elif key == ord("<"):
        ppt_previous()


# ============================================================
# 16. GESTURE-BASED ADVANCED CONTROLS
# ============================================================

def advanced_gesture_controls(hand, gesture):
    """
    Additional gestures:

    Thumb + Ring finger pinch:
        Volume up

    Thumb + Little finger pinch:
        Volume down

    Index + Ring pinch:
        Brightness up

    Index + Little pinch:
        Brightness down

    Open hand + wrist movement:
        Not used for safety; open hand remains pause.

    POINT:
        Cursor.

    THREE FINGERS:
        Settings.

    TWO FINGERS:
        Scroll.

    FIST:
        Drag.
    """

    now = time.perf_counter()

    thumb = hand[4]
    index = hand[8]
    ring = hand[16]
    little = hand[20]

    thumb_ring = distance(thumb, ring)
    thumb_little = distance(thumb, little)

    index_ring = distance(index, ring)
    index_little = distance(index, little)

    if (
        thumb_ring < PINCH_DISTANCE
        and
        now - last_action_time > ACTION_COOLDOWN
    ):
        volume_up()

    if (
        thumb_little < PINCH_DISTANCE
        and
        now - last_action_time > ACTION_COOLDOWN
    ):
        volume_down()

    if (
        index_ring < PINCH_DISTANCE
        and
        now - last_action_time > ACTION_COOLDOWN
    ):
        brightness_up()

    if (
        index_little < PINCH_DISTANCE
        and
        now - last_action_time > ACTION_COOLDOWN
    ):
        brightness_down()


# ============================================================
# 17. CUSTOM GESTURE DISPLAY / ACTION MAPPING
# ============================================================

CUSTOM_GESTURES = {
    "POINT": "Cursor",
    "TWO FINGERS": "Scroll",
    "THREE FINGERS": "Settings",
    "THUMB ONLY": "Cursor Toggle",
    "OPEN HAND": "Pause",
    "FIST": "Drag",
    "OTHER": "No Action",
    "NONE": "Waiting",
}


def draw_gesture_info(frame, gesture):
    h, w = frame.shape[:2]

    # Custom gesture status.
    if custom_gesture_name != "NONE":
        cv2.putText(
            frame,
            f"Custom: {custom_gesture_name}",
            (20, h - 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Confidence: {custom_gesture_confidence * 100:.0f}%",
            (20, h - 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

    text = CUSTOM_GESTURES.get(
        gesture,
        "Custom Gesture"
    )

    cv2.putText(
        frame,
        f"Action: {text}",
        (20, h - 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1
    )


# ============================================================
# 18. MAIN PROGRAM
# ============================================================

if not MODEL_PATH.exists():
    print()
    print("ERROR: hand_landmarker.task not found.")
    print()
    print("Put hand_landmarker.task in:")
    print(MODEL_PATH.parent)
    print()
    print("Official model URL:")
    print(
        "https://storage.googleapis.com/"
        "mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/"
        "hand_landmarker.task"
    )
    raise SystemExit


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)


load_custom_gestures()

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    raise SystemExit

# IMPORTANT:
# We intentionally do NOT force camera width/height here.
# Some cameras/drivers can hang when cap.set() is used.

time.sleep(0.5)

# Keep the AirControl camera window visible above VS Code/Desktop.
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    WINDOW_NAME,
    cv2.WND_PROP_TOPMOST,
    1
)
cv2.resizeWindow(WINDOW_NAME, 1100, 700)

print()
print("=" * 60)
print("AIRCONTROL - ALL 30 STEPS")
print("=" * 60)
print("Camera started.")
print()
print("Gestures:")
print("POINT             -> Cursor")
print("Thumb + Index     -> Left Click")
print("Two quick pinches -> Double Click")
print("Thumb + Middle    -> Right Click")
print("TWO FINGERS       -> Scroll")
print("THREE FINGERS     -> Settings")
print("THUMB ONLY        -> Cursor ON/OFF")
print("OPEN HAND         -> Pause")
print("FIST              -> Drag")
print()
print("Advanced pinches:")
print("Thumb + Ring      -> Volume Up")
print("Thumb + Little    -> Volume Down")
print("Index + Ring      -> Brightness Up")
print("Index + Little    -> Brightness Down")
print()
print("Keyboard:")
print("1-6               -> Toggle features")
print("S                 -> Settings")
print("V                 -> Virtual keyboard")
print("R                 -> Train custom gesture")
print("G                 -> Show custom gesture library")
print("D                 -> Delete custom gesture")
print("P                 -> Pause")
print("SPACE             -> Play/Pause")
print("N / B             -> Next / Previous")
print("+ / -             -> Volume")
print("[ / ]             -> Brightness")
print("< / >             -> PPT previous/next")
print("Q / ESC           -> Exit")
print("=" * 60)
print()


with HandLandmarker.create_from_options(options) as landmarker:

    start_time = time.perf_counter()
    last_timestamp_ms = -1

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame could not be read.")
            break

        # Mirror webcam.
        frame = cv2.flip(frame, 1)

        frame_height, frame_width = frame.shape[:2]

        # MediaPipe image.
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Timestamp must continuously increase.
        timestamp_ms = int(
            (time.perf_counter() - start_time)
            * 1000
        )

        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1

        last_timestamp_ms = timestamp_ms

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        detected_hand = None
        raw_gesture = "NONE"

        if result.hand_landmarks:

            detected_hand = result.hand_landmarks[0]

            raw_gesture = detect_gesture(
                detected_hand
            )

        else:
            previous_raw_x = None
            previous_raw_y = None

            if dragging:
                release_drag()

        # Stabilize gesture.
        if detected_hand is not None:
            if gesture_enabled:
                gesture = stabilize_gesture(
                    raw_gesture
                )
            else:
                gesture = "NONE"
        else:
            gesture = "NONE"

            previous_gesture = "NONE"
            stable_gesture = "NONE"
            gesture_frame_count = 0

            # Reset custom recognition when the hand disappears.
            custom_gesture_name = "NONE"
            custom_gesture_distance = 999.0
            custom_gesture_confidence = 0.0
            stabilize_custom_gesture("NONE")

        # Custom gesture recognition.
        if detected_hand is not None and gesture_enabled and not custom_training_active:
            handle_custom_gesture(
                detected_hand,
                gesture
            )
        else:
            stabilize_custom_gesture("NONE")

        # Draw hand.
        if detected_hand is not None:
            draw_hand_landmarks(
                frame,
                detected_hand
            )

        # ====================================================
        # ACTIVE MODE
        # ====================================================

        if detected_hand is not None and not paused:

            # Special gestures first.
            if gesture_enabled:
                handle_special_gestures(
                    gesture
                )

            # If special gesture caused pause.
            if paused:
                release_drag()

            else:

                # Cursor.
                update_cursor(
                    detected_hand,
                    gesture
                )

                # Mouse clicks.
                handle_clicks(
                    detected_hand,
                    gesture
                )

                # Scroll.
                handle_scroll(
                    detected_hand,
                    gesture
                )

                # Drag.
                handle_drag(
                    gesture
                )

                # Advanced controls.
                advanced_gesture_controls(
                    detected_hand,
                    gesture
                )

        else:

            # Keep drag safe.
            if paused:
                release_drag()

            if detected_hand is None:
                release_drag()

        # ====================================================
        # VIRTUAL KEYBOARD
        # ====================================================

        if virtual_keyboard_visible:

            draw_virtual_keyboard(frame)

            # If index is pointing, use the index position
            # to highlight the keyboard key.
            if (
                detected_hand is not None
                and
                gesture == "POINT"
            ):

                ix = int(
                    detected_hand[8].x
                    * frame_width
                )

                iy = int(
                    detected_hand[8].y
                    * frame_height
                )

                key = keyboard_key_from_position(
                    ix,
                    iy,
                    frame_width,
                    frame_height
                )

                if key is not None:

                    cv2.putText(
                        frame,
                        f"KEY: {key}",
                        (20, 320),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2
                    )

                    # Pinch to press the virtual key.
                    pinch = distance(
                        detected_hand[4],
                        detected_hand[8]
                    )

                    if pinch < PINCH_DISTANCE:

                        now = time.perf_counter()

                        if (
                            now - last_pinch_time
                            > LEFT_CLICK_COOLDOWN
                        ):

                            press_virtual_key(key)
                            last_pinch_time = now

        # ====================================================
        # DRAW UI
        # ====================================================

        draw_control_area(frame)

        draw_dashboard(
            frame,
            gesture
        )

        draw_settings(frame)

        draw_gesture_info(
            frame,
            gesture
        )

        draw_action_message(frame)

        # Pause overlay.
        if paused:

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (0, 0),
                (frame_width, frame_height),
                (0, 0, 0),
                -1
            )

            frame[:] = cv2.addWeighted(
                overlay,
                0.45,
                frame,
                0.55,
                0
            )

            text = "PAUSED"

            size = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                1.6,
                3
            )[0]

            cv2.putText(
                frame,
                text,
                (
                    (frame_width - size[0]) // 2,
                    (frame_height + size[1]) // 2
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.6,
                (255, 255, 255),
                3
            )

        # ====================================================
        # FPS
        # ====================================================

        fps_counter += 1

        now = time.perf_counter()

        if now - fps_timer >= 1.0:

            fps = fps_counter / (
                now - fps_timer
            )

            fps_counter = 0
            fps_timer = now

        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        # ====================================================
        # KEYBOARD INPUT
        # ====================================================

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break

        # R starts the live custom-gesture trainer.
        if key in (ord("r"), ord("R")):
            last_timestamp_ms = record_custom_gesture(
                cap,
                landmarker,
                start_time,
                last_timestamp_ms
            )
            continue

        keyboard_controls(key)


# ============================================================
# 19. SAFE CLEANUP
# ============================================================

release_drag()

cap.release()

cv2.destroyAllWindows()

print()
print("AirControl stopped safely.")
