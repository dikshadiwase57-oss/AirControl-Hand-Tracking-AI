# AirControl – Hand Tracking AI Interface

AirControl is a computer-vision based hands-free interaction system that allows users to control different computer functions using hand gestures through a webcam.

## Features

- Real-time hand tracking using MediaPipe
- Virtual cursor control
- Left click
- Right click
- Double click
- Scrolling
- Drag and drop
- Cursor enable/disable
- Volume control
- Brightness control
- Media playback control
- PowerPoint navigation
- Virtual keyboard
- Pause/resume control
- Custom trainable gestures
- Gesture library stored in JSON
- Gesture recognition using normalized hand landmarks
- Gesture stabilization to reduce accidental actions
- Cursor smoothing and dead-zone control

## Custom Gesture Training

One of the main features of AirControl is user-trainable gestures.

The user can:

1. Press `R` to start training.
2. Enter a custom gesture name.
3. Select an action.
4. Hold the gesture in front of the camera.
5. The system collects hand landmark samples.
6. The samples are normalized and stored in `custom_gestures.json`.
7. The trained gesture can later be recognized automatically.

The system uses the 21 MediaPipe hand landmarks and normalizes them relative to the wrist and hand size.

## Technology Stack

- Python
- OpenCV
- MediaPipe
- NumPy
- PyAutoGUI
- Screen Brightness Control

## Project Architecture

Webcam
↓
MediaPipe Hand Tracking
↓
21 Hand Landmarks
↓
Landmark Normalization
↓
Gesture Recognition
↓
Gesture Stabilization
↓
Action Engine
↓
Computer Control

## Keyboard Controls

| Key | Function |
|---|---|
| 1–6 | Toggle features |
| S | Settings |
| V | Virtual keyboard |
| R | Train custom gesture |
| G | Show custom gesture library |
| D | Delete custom gesture |
| P | Pause |
| SPACE | Play/Pause |
| N / B | Next / Previous |
| + / - | Volume |
| [ / ] | Brightness |
| < / > | PowerPoint previous/next |
| Q / ESC | Exit |

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd HandTrackingAI