import cv2
import mediapipe as mp
import numpy as np
import json
import os
import pyautogui
import argparse
import threading
import time
from calibration import run_calibration_process

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Disable PyAutoGUI fail-safe (optional, allows moving to corners)
pyautogui.FAILSAFE = False

# Shared state for cursor position (thread-safe)
cursor_lock = threading.Lock()
target_position = {'x': None, 'y': None}
cursor_active = {'running': False}
tracking_enabled = {'enabled': True}  # Gesture-based tracking control

# Click/drag state
left_click_active = {'active': False, 'was_active': False}
right_click_active = {'active': False, 'was_active': False}
drag_active = {'active': False}

def load_calibration():
    if not os.path.exists('calibration_data.json'):
        print("No calibration data found. Please run calibration.py first.")
        return None
    
    with open('calibration_data.json', 'r') as f:
        data = json.load(f)
    
    homography = np.array(data['homography_matrix'], dtype=np.float32)
    return homography, data['screen_width'], data['screen_height']

def smooth_cursor_thread(screen_w, screen_h):
    """Separate thread that smoothly moves cursor at high frequency"""
    smooth_x, smooth_y = None, None
    smoothing_factor = 0.3  # Lower = smoother
    
    while cursor_active['running']:
        # Check if tracking is enabled (gesture control)
        if not tracking_enabled['enabled']:
            time.sleep(1 / 120)
            continue
        
        with cursor_lock:
            target_x = target_position['x']
            target_y = target_position['y']
        
        if target_x is not None and target_y is not None:
            # Initialize smooth position
            if smooth_x is None or smooth_y is None:
                smooth_x, smooth_y = float(target_x), float(target_y)
            else:
                # Exponential smoothing
                smooth_x = smooth_x * (1 - smoothing_factor) + target_x * smoothing_factor
                smooth_y = smooth_y * (1 - smoothing_factor) + target_y * smoothing_factor
            
            cursor_x = int(smooth_x)
            cursor_y = int(smooth_y)
            
            # Move cursor if in bounds
            if 0 <= cursor_x <= screen_w and 0 <= cursor_y <= screen_h:
                try:
                    pyautogui.moveTo(cursor_x, cursor_y, duration=0)
                except Exception as e:
                    pass  # Silently ignore cursor errors
            
            # Handle click gestures
            try:
                # Left click
                if left_click_active['active'] and not left_click_active['was_active']:
                    # Just started pinching - mouse down for potential drag
                    pyautogui.mouseDown()
                    left_click_active['was_active'] = True
                elif not left_click_active['active'] and left_click_active['was_active']:
                    # Released pinch - mouse up (completes click or drag)
                    pyautogui.mouseUp()
                    left_click_active['was_active'] = False
                
                # Right click
                if right_click_active['active'] and not right_click_active['was_active']:
                    pyautogui.rightClick()
                    right_click_active['was_active'] = True
                elif not right_click_active['active']:
                    right_click_active['was_active'] = False
            except Exception as e:
                pass  # Silently ignore click errors
        
        # High refresh rate - 120 FPS
        time.sleep(1 / 120)

def main():
    parser = argparse.ArgumentParser(description='Hand tracking mouse control')
    parser.add_argument('--control-cursor', action='store_true',
                       help='Enable actual cursor control (requires Accessibility permissions)')
    args = parser.parse_args()
    
    calibration_result = load_calibration()
    if calibration_result is None:
        return
    
    homography, screen_w, screen_h = calibration_result
    
    if args.control_cursor:
        print("Cursor control ENABLED")
        print("Note: This requires Accessibility permissions on macOS")
        
        # Start smooth cursor thread
        cursor_active['running'] = True
        cursor_thread = threading.Thread(target=smooth_cursor_thread, args=(screen_w, screen_h), daemon=True)
        cursor_thread.start()
    else:
        print("Visualization mode (use --control-cursor to enable cursor control)")
    
    cap = cv2.VideoCapture(0)
    
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:
        
        print("Tracking started. Press 'q' to quit, 'c' to recalibrate.")
        print("Gestures:")
        print("  - FIST = Start tracking")
        print("  - OPEN PALM = Stop tracking")
        print("  - Thumb + Index pinch = Left click / Drag")
        print("  - Thumb + Index + Middle pinch = Right click")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    # Detect gesture: open palm vs fist
                    # Get key landmarks
                    wrist = hand_landmarks.landmark[0]
                    thumb_tip = hand_landmarks.landmark[4]
                    index_tip = hand_landmarks.landmark[8]
                    middle_tip = hand_landmarks.landmark[12]
                    ring_tip = hand_landmarks.landmark[16]
                    pinky_tip = hand_landmarks.landmark[20]
                    
                    # Calculate distances from wrist to fingertips
                    def distance(p1, p2):
                        return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5
                    
                    finger_distances = [
                        distance(wrist, thumb_tip),
                        distance(wrist, index_tip),
                        distance(wrist, middle_tip),
                        distance(wrist, ring_tip),
                        distance(wrist, pinky_tip)
                    ]
                    
                    avg_distance = sum(finger_distances) / len(finger_distances)
                    
                    # Detect pinch gestures for clicks
                    thumb_index_dist = distance(thumb_tip, index_tip)
                    thumb_middle_dist = distance(thumb_tip, middle_tip)
                    
                    pinch_threshold = 0.05  # Distance threshold for pinch detection
                    
                    # Right click: thumb + index + middle pinch (check this first)
                    if thumb_index_dist < pinch_threshold and thumb_middle_dist < pinch_threshold:
                        right_click_active['active'] = True
                        left_click_active['active'] = False
                        gesture_text = "RIGHT CLICK"
                        gesture_color = (255, 0, 255)  # Magenta
                    # Left click/drag: thumb + index pinch only
                    elif thumb_index_dist < pinch_threshold:
                        left_click_active['active'] = True
                        right_click_active['active'] = False
                        gesture_text = "LEFT CLICK / DRAG"
                        gesture_color = (255, 165, 0)  # Orange
                    else:
                        left_click_active['active'] = False
                        right_click_active['active'] = False
                        
                        # Gesture detection: open palm = high avg distance, fist = low avg distance
                        if avg_distance > 0.35:  # Open palm threshold
                            tracking_enabled['enabled'] = False
                            gesture_text = "OPEN PALM - STOPPED"
                            gesture_color = (0, 0, 255)
                        elif avg_distance < 0.25:  # Fist threshold
                            tracking_enabled['enabled'] = True
                            gesture_text = "FIST - TRACKING"
                            gesture_color = (0, 255, 0)
                        else:
                            gesture_text = "TRACKING" if tracking_enabled['enabled'] else "STOPPED"
                            gesture_color = (0, 255, 0) if tracking_enabled['enabled'] else (0, 0, 255)
                    
                    # Apply homography transformation
                    src_point = np.array([[index_tip.x, index_tip.y]], dtype=np.float32)
                    src_point = src_point.reshape(-1, 1, 2)
                    screen_point = cv2.perspectiveTransform(src_point, homography)
                    
                    screen_x = int(screen_point[0][0][0])
                    screen_y = int(screen_point[0][0][1])
                    
                    # Update target position for cursor thread (only if tracking enabled)
                    if args.control_cursor and tracking_enabled['enabled']:
                        with cursor_lock:
                            target_position['x'] = screen_x
                            target_position['y'] = screen_y
                    
                    # Check if in bounds
                    in_bounds = 0 <= screen_x <= screen_w and 0 <= screen_y <= screen_h
                    
                    # Draw visualization on camera feed
                    h, w, _ = frame.shape
                    cx, cy = int(index_tip.x * w), int(index_tip.y * h)
                    cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)
                    
                    # Display gesture status
                    cv2.putText(frame, gesture_text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, gesture_color, 2)
                    
                    # Display mapped screen coordinates
                    cv2.putText(frame, f"Screen: ({screen_x}, {screen_y})", (10, 65),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    # Show if pointing is within screen bounds
                    status = "IN BOUNDS" if in_bounds else "OUT OF BOUNDS"
                    color = (0, 255, 0) if in_bounds else (0, 0, 255)
                    cv2.putText(frame, status, (10, 95),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Show cursor control status
                    if args.control_cursor:
                        cv2.putText(frame, "CURSOR CONTROL: ON", (10, 125),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow('Hand Tracking', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                print("\nRecalibration requested...")
                # Temporarily pause cursor updates
                cursor_active['running'] = False
                time.sleep(0.1)  # Give cursor thread time to stop
                
                new_homography = run_calibration_process(cap, hands, screen_w, screen_h)
                if new_homography is not None:
                    homography = new_homography
                    print("Recalibration successful! Resuming tracking...")
                else:
                    print("Recalibration cancelled. Using previous calibration.")
                
                # Restart cursor thread if control is enabled
                if args.control_cursor:
                    cursor_active['running'] = True
                    cursor_thread = threading.Thread(target=smooth_cursor_thread, args=(screen_w, screen_h), daemon=True)
                    cursor_thread.start()
    
    # Stop cursor thread
    cursor_active['running'] = False
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

