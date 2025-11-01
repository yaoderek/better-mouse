# Better Mouse - Webcam-Based Hand Tracking Mouse System

A webcam-based hand tracking system that maps hand position to screen coordinates using absolute positioning.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. **Update screen dimensions** in `calibration.py`:
   - Edit `SCREEN_WIDTH` and `SCREEN_HEIGHT` to match your display

## Usage

### Step 1: Calibration

Run the calibration script first:
```bash
python calibration.py
```

- Point your index finger at each corner when prompted (top-left, top-right, bottom-right, bottom-left)
- Press **SPACE** to capture each corner
- This creates a `calibration_data.json` file with the homography mapping

### Step 2: Tracking

**Visualization mode only (no cursor control):**
```bash
python main.py
```

**With actual cursor control:**
```bash
python main.py --control-cursor
```

- The system will show your hand tracking and the mapped screen coordinates
- When cursor control is enabled, your system cursor will move to follow your index finger
- Press **'q'** to quit
- Press **'c'** to recalibrate on-the-fly (useful if you moved between calibration and usage)

### Gesture Controls

**Tracking Control:**
- **FIST** = Start/resume cursor tracking
- **OPEN PALM** = Stop/pause cursor tracking (cursor freezes in place)

**Click & Drag:**
- **Thumb + Index Pinch** = Left click (or drag if you move while pinching)
- **Thumb + Index + Middle Pinch** = Right click

The current gesture state is displayed on screen with color coding

## macOS Accessibility Permissions

**Required for cursor control (`--control-cursor` flag):**

When you first run with `--control-cursor`, you'll need to grant Accessibility permissions:

1. Go to **System Preferences** → **Security & Privacy** → **Privacy** → **Accessibility**
2. Click the lock icon to make changes
3. Add your terminal app (e.g., Terminal.app, iTerm.app) or Python executable
4. Enable the checkbox next to it

If you get an error about cursor control, this is likely the cause.

## How It Works

1. **MediaPipe Hands** detects hand landmarks (uses index finger tip - landmark #8 for cursor position)
2. **Gesture recognition** detects:
   - Fist vs open palm (fingertip distances from wrist)
   - Pinch gestures (thumb-index distance for left click, thumb-index-middle for right click)
3. **Homography transformation** maps camera coordinates to screen coordinates
4. **Separate cursor thread** runs at 120 FPS to smoothly interpolate cursor movement (decoupled from MediaPipe processing)
5. **Click handling** with state tracking for drag operations (mouseDown while moving, mouseUp on release)
6. **Exponential smoothing** creates natural gliding motion between detected positions
7. **Visualization** shows the detected position, gesture state, and calculated screen coordinates

## Features

- ✓ Absolute positioning (point where you want the cursor)
- ✓ Calibration-based mapping for accurate screen space conversion
- ✓ Real-time hand tracking visualization
- ✓ In-bounds/out-of-bounds detection
- ✓ Actual cursor control with smooth, high-frequency updates (120 FPS cursor thread)
- ✓ Toggle between visualization-only and cursor control modes
- ✓ Decoupled cursor movement for silky-smooth motion independent of MediaPipe FPS
- ✓ Gesture-based tracking control (fist to start, open palm to stop)
- ✓ Pinch gestures for left click, right click, and drag operations
- ✓ On-the-fly recalibration with 'c' hotkey

## Future Enhancements

- Scroll gestures (two-finger swipe, etc.)
- Double-click gesture
- Advanced smoothing/filtering algorithms (Kalman filter, etc.)
- Multi-monitor support
- Configuration file for customizing sensitivity, thresholds, and behavior
- Custom gesture training

