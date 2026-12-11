# huss huss huss 🙃

Hand tracking that says **"huss"** every time you move your hands.

Built in Python with [Google MediaPipe](https://ai.google.dev/edge/mediapipe) hand tracking and OpenCV.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python huss.py
```

Wave your hands at the webcam. Press **Q** to quit.

The hand model downloads automatically on first run.

## Use your own "huss"

The repo comes with `huss.wav`, a single huss. To use a different sound, replace `huss.wav` with your own clip. If there's no `huss.wav`, it falls back to a text-to-speech "huss".

## How it works

- Each quick hand movement (a "dab") plays exactly one huss, right when you make it.
- Take your hands off screen and the sound stops immediately.

## Tweak it

In `huss.py`:
- `DAB_SPEED` sets how fast a hand has to move to count as a dab. Lower it for more huss.
- `REARM_SPEED` sets how much a hand has to slow down before the next dab can huss.

#husshusshuss #handtracking #creativecoding
