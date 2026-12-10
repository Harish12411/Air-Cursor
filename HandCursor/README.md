# Air Cursor 2.0

Touchless desktop pointer and gesture control powered by MediaPipe HandLandmarker, OpenCV, and a velocity-adaptive One-Euro filter—wrapped in a minimalist monochrome desktop launcher.

Built for **Arbiter Hacks V1 (General Track)**.

---

## Features

- **Velocity-Adaptive Cursor Smoothing:** Uses a dynamic One-Euro filter that suppresses micro-tremors when hovering over small UI targets while eliminating phase lag during rapid movements across the screen.
- **Full Gesture Suite:**
  - **Open Palm:** Smooth cursor navigation within an adjustable ergonomic reach margin.
  - **Index Pinch:** Hysteresis-stabilized left click (`0.22` engage / `0.35` release) to prevent cursor slip.
  - **Closed Fist:** Hold to select and drag files, windows, or text.
  - **Two Fingers Up:** Proportional auto-scroll with a visual dead-zone anchor and directional speed scaling.
  - **OS Shortcuts:** `Rock-On` (`Win + D`), `L-Sign` (`Alt + Tab`), and `Three Fingers Up` (`Win + Tab`).
  - **Dwell Click (Optional):** Hands-free `1.2s` hover click for accessibility use cases.
- **QR Pause / Resume Key:** Hold a custom QR code up to the webcam to instantly toggle tracking on or off with subtle audio feedback.
- **Minimalist Monochrome Launcher:** Built with CustomTkinter featuring an embedded live camera feed, live FPS/state telemetry, QR generator modal, and automatic settings persistence (`%APPDATA%\AirCursor\settings.json`).

---

## Gesture Reference

| Gesture | Action |
| :--- | :--- |
| **Open Palm** | Move cursor |
| **Index + Thumb Pinch** | Left click |
| **Closed Fist (Hold)** | Select & drag |
| **Index + Middle Up** | Proportional auto-scroll |
| **Rock-On Sign** | `Win + D` (Show desktop) |
| **L-Sign (Thumb + Index)** | `Alt + Tab` (Switch window) |
| **Three Fingers Up** | `Win + Tab` (Task view) |
| **Show QR Key** | Pause / resume tracking |

---

## Quick Start

### 1. Clone the repository
```bash
git clone [https://github.com/Harish12411/Air-Cursor.git](https://github.com/Harish12411/Air-Cursor.git)
cd Air-Cursor
