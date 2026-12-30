# ChAngeFrameFromCameraOnMem

A Java desktop application that captures your webcam feed, detects hand
gestures in real time — **thumbs up, fist, open palm, peace/victory sign** —
and swaps the camera image for a cat meme matching the recognized gesture.
The result is shown in a preview window and, when available, streamed to a
virtual camera device named `AI Camera`.

## How it works

Each captured frame goes through the following pipeline:

1. Grab a frame from the physical webcam and mirror it horizontally.
2. Detect the hand with two MediaPipe ONNX models (palm detector, then a
   21-point hand landmark estimator) via OpenCV DNN.
3. Classify the gesture geometrically from the 21 landmarks.
4. Debounce: a gesture must be stable for 5 consecutive frames before it
   activates.
5. Replace the frame with the meme image mapped to the active gesture
   (no gesture keeps the live camera feed).
6. Show the frame in a Swing preview window and record it to the virtual
   camera (FFmpeg DirectShow, raw video, BGR24, 25 fps).

## Technology stack

- **Java 17**, **Maven** multi-module build
- **JavaCV / OpenCV** (`org.bytedeco:javacv-platform:1.5.10`) — frame
  capture, DNN inference, virtual camera output
- **MediaPipe ONNX models** in `models/`:
  - `palm_detection_mediapipe_2023feb.onnx` — palm detector
  - `handpose_estimation_mediapipe_2023feb.onnx` — 21-point hand landmarks
- **Swing** `CanvasFrame` for the preview window
- Meme images (JPEG) in `memes/`

## Repository layout

```
pom.xml                 Parent POM
support_for_core/       CV/AI logic (hand detection, gesture classification,
                        meme overlay, camera service)
core/                   Application entry point (AIapp.app.Main)
models/                 ONNX models (loaded at runtime, relative path)
memes/                  Meme images (loaded at runtime, relative path)
