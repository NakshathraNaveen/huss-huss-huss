"""Huss Huss Huss - says "huss" every time you dab your hands.

Uses Google MediaPipe hand tracking + your webcam.
One quick hand movement (a "dab") = one "huss", right when you do it.
Take your hands off screen and the sound stops immediately.
Press Q (or Esc) in the camera window to quit.
"""

import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import pygame
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
SOUND_PATH = os.path.join(HERE, "huss.wav")

# Hand speed (screen widths per second) that counts as a dab. Raise it if it
# husses too easily, lower it if you have to dab really hard.
DAB_SPEED = 2.0
# The hand has to slow down below this before the next dab can huss,
# so one dab = exactly one huss.
REARM_SPEED = 0.7
# Safety gap between two husses (seconds).
MIN_GAP = 0.15


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand tracking model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def ensure_sound():
    """Use huss.wav if it exists, otherwise make one with text-to-speech."""
    if os.path.exists(SOUND_PATH):
        return
    import pyttsx3

    print("Generating huss.wav with text-to-speech...")
    engine = pyttsx3.init()
    engine.setProperty("rate", 220)
    engine.save_to_file("huss", SOUND_PATH)
    engine.runAndWait()


def palm_center(hand):
    # Average of wrist + the base of each finger: steadier than one point.
    pts = [hand[i] for i in (0, 5, 9, 13, 17)]
    return (sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts))


def main():
    ensure_model()
    ensure_sound()

    pygame.mixer.pre_init(44100, -16, 2, 256)  # small buffer = low delay
    pygame.mixer.init()
    huss = pygame.mixer.Sound(SOUND_PATH)
    channel = pygame.mixer.Channel(0)

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")

    hands = {}  # hand label -> {"pos", "t", "speed", "armed"}
    last_huss = 0.0
    huss_count = 0
    flash_until = 0.0
    start = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror, feels natural
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        now = time.monotonic()
        result = landmarker.detect_for_video(image, int((now - start) * 1000))

        # No hands on screen -> stop the sound right now.
        if not result.hand_landmarks:
            channel.stop()
            hands.clear()

        dabbed = False
        seen = set()
        for i, hand in enumerate(result.hand_landmarks):
            label = result.handedness[i][0].category_name if result.handedness else str(i)
            seen.add(label)
            pos = palm_center(hand)
            state = hands.get(label)
            if state is None:
                hands[label] = {"pos": pos, "t": now, "speed": 0.0, "armed": True}
            else:
                dt = max(now - state["t"], 1e-3)
                raw = math.hypot(pos[0] - state["pos"][0], pos[1] - state["pos"][1]) / dt
                # Light smoothing so tracking jitter doesn't count as a dab.
                state["speed"] = 0.5 * state["speed"] + 0.5 * raw
                state["pos"], state["t"] = pos, now
                if state["armed"] and state["speed"] > DAB_SPEED:
                    dabbed = True
                    state["armed"] = False
                elif state["speed"] < REARM_SPEED:
                    state["armed"] = True

            for c in connections:
                a, b = hand[c.start], hand[c.end]
                cv2.line(frame, (int(a.x * w), int(a.y * h)),
                         (int(b.x * w), int(b.y * h)), (255, 255, 255), 2)
            for p in hand:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 140, 255), -1)

        for k in list(hands):
            if k not in seen:
                del hands[k]

        if dabbed and now - last_huss > MIN_GAP:
            channel.play(huss)  # restarts instantly, even mid-huss
            last_huss = now
            huss_count += 1
            flash_until = now + 0.3

        if now < flash_until:
            cv2.putText(frame, "HUSS", (w // 2 - 130, h // 2), cv2.FONT_HERSHEY_DUPLEX,
                        3, (0, 0, 255), 6, cv2.LINE_AA)
        cv2.putText(frame, f"huss x{huss_count}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("huss huss huss  (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
