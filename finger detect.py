"""
Finger Detection - Detects finger names and open/closed state from webcam.

Requirements:
    pip install opencv-python mediapipe

Run:
    python finger_detection.py
"""
import mediapipe as mp
import cv2

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

# Landmark indices for each finger tip and its PIP joint (middle knuckle)
FINGERS = {
    "Thumb":       {"tip": 4,  "pip": 3,  "mcp": 2},
    "Index":       {"tip": 8,  "pip": 6,  "mcp": 5},
    "Middle":      {"tip": 12, "pip": 10, "mcp": 9},
    "Ring":        {"tip": 16, "pip": 14, "mcp": 13},
    "Pinky":       {"tip": 20, "pip": 18, "mcp": 17},
}

# Wrist landmark index
WRIST = 0

# Colours (BGR)
COLOR_OPEN = (0, 220, 80)    # green
COLOR_CLOSED = (0, 80, 220)    # red-orange
COLOR_LABEL = (255, 255, 255)  # white
COLOR_BG = (30, 30, 30)    # dark panel background


def is_finger_open(lm, finger_name: str, handedness: str) -> bool:
    """
    Returns True if the finger is extended (open).

    Thumb: compared horizontally (x-axis) relative to hand side.
    Other fingers: tip y < pip y  →  tip is above PIP knuckle → open.
    """
    tip = finger_name  # key into FINGERS dict

    if finger_name == "Thumb":
        tip_x = lm[FINGERS["Thumb"]["tip"]].x
        pip_x = lm[FINGERS["Thumb"]["pip"]].x
        # For right hand, open thumb goes left (smaller x); left hand goes right
        if handedness == "Right":
            return tip_x < pip_x
        else:
            return tip_x > pip_x
    else:
        tip_y = lm[FINGERS[finger_name]["tip"]].y
        pip_y = lm[FINGERS[finger_name]["pip"]].y
        return tip_y < pip_y  # smaller y = higher on screen = open


def draw_hud(frame, results):
    """Draw landmark overlays and a side-panel HUD for each detected hand."""
    h, w = frame.shape[:2]
    panel_w = 220

    # Dark side panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    if not results.multi_hand_landmarks:
        msg = "No hand detected"
        cv2.putText(frame, msg, (w - panel_w + 10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 130, 130), 1, cv2.LINE_AA)
        return

    for hand_idx, (hand_lm, handedness_info) in enumerate(
        zip(results.multi_hand_landmarks, results.multi_handedness)
    ):
        # "Left" / "Right"
        hand_label = handedness_info.classification[0].label
        lm = hand_lm.landmark

        # Draw landmarks on the video frame
        mp_draw.draw_landmarks(
            frame, hand_lm, mp_hands.HAND_CONNECTIONS,
            mp_style.get_default_hand_landmarks_style(),
            mp_style.get_default_hand_connections_style(),
        )

        # ── Panel header ───────────────────────────────────────────────────────
        y_start = 20 + hand_idx * 200
        header = f"{hand_label} Hand"
        cv2.putText(frame, header, (w - panel_w + 10, y_start),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 200, 255), 2, cv2.LINE_AA)

        # ── Per-finger rows ────────────────────────────────────────────────────
        open_count = 0
        for i, (fname, _) in enumerate(FINGERS.items()):
            state = is_finger_open(lm, fname, hand_label)
            label = "OPEN  " if state else "CLOSED"
            color = COLOR_OPEN if state else COLOR_CLOSED
            y = y_start + 28 + i * 28

            if state:
                open_count += 1

            # Bullet dot
            cx = w - panel_w + 18
            cv2.circle(frame, (cx, y - 6), 6, color, -1)

            # Finger name
            cv2.putText(frame, fname.ljust(7), (cx + 14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_LABEL, 1, cv2.LINE_AA)

            # State label
            cv2.putText(frame, label, (cx + 90, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)

        # ── Summary line ───────────────────────────────────────────────────────
        y_sum = y_start + 28 + 5 * 28 + 10
        cv2.putText(frame, f"Open: {open_count}/5", (w - panel_w + 10, y_sum),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)

        # ── Annotate fingertip on the live feed ───────────────────────────────
        for fname, ids in FINGERS.items():
            tip_lm = lm[ids["tip"]]
            px, py = int(tip_lm.x * w), int(tip_lm.y * h)
            state = is_finger_open(lm, fname, hand_label)
            color = COLOR_OPEN if state else COLOR_CLOSED
            cv2.circle(frame, (px, py), 10, color, -1)
            cv2.putText(frame, fname[:3], (px - 14, py - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check your camera index.")
        return

    print("Finger Detection running — press  Q  to quit.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to grab frame.")
                break

            # mirror so it feels natural
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            draw_hud(frame, results)

            # Header bar
            cv2.rectangle(
                frame, (0, 0), (frame.shape[1], 32), (20, 20, 20), -1)
            cv2.putText(frame, "Finger Detector  |  Press Q to quit",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (160, 160, 160), 1, cv2.LINE_AA)

            cv2.imshow("Finger Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Stopped.")


if __name__ == "__main__":
    main()
