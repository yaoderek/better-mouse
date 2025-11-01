import cv2
import mediapipe as mp
import numpy as np
import json

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Get screen dimensions
SCREEN_WIDTH = 1920  # Adjust to your screen
SCREEN_HEIGHT = 1080  # Adjust to your screen

# Corner positions for calibration (screen coordinates)
CORNERS = [
    ("Top-Left", (0, 0)),
    ("Top-Right", (SCREEN_WIDTH, 0)),
    ("Bottom-Right", (SCREEN_WIDTH, SCREEN_HEIGHT)),
    ("Bottom-Left", (0, SCREEN_HEIGHT))
]

def run_calibration_process(cap, hands, screen_width, screen_height):
    """Reusable calibration function that takes existing cap and hands objects"""
    corners = [
        ("Top-Left", (0, 0)),
        ("Top-Right", (screen_width, 0)),
        ("Bottom-Right", (screen_width, screen_height)),
        ("Bottom-Left", (0, screen_height))
    ]
    
    calibration_points_camera = []
    calibration_points_screen = []
    current_corner = 0
    
    print("Starting recalibration...")
    
    while current_corner < len(corners):
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        corner_name, screen_pos = corners[current_corner]
        
        # Draw instructions
        cv2.putText(frame, f"Point to {corner_name}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press SPACE when pointing", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Corner {current_corner + 1}/4", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "Press ESC to cancel", (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Get index finger tip (landmark 8)
                index_tip = hand_landmarks.landmark[8]
                h, w, _ = frame.shape
                cx, cy = int(index_tip.x * w), int(index_tip.y * h)
                cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)
        
        cv2.imshow('Hand Tracking', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' ') and results.multi_hand_landmarks:
            # Capture calibration point
            hand_landmarks = results.multi_hand_landmarks[0]
            index_tip = hand_landmarks.landmark[8]
            calibration_points_camera.append([index_tip.x, index_tip.y])
            calibration_points_screen.append(screen_pos)
            print(f"Captured {corner_name}")
            current_corner += 1
        elif key == 27:  # ESC key
            print("Calibration cancelled")
            return None
    
    if len(calibration_points_camera) == 4:
        # Compute homography
        src_pts = np.array(calibration_points_camera, dtype=np.float32)
        dst_pts = np.array(calibration_points_screen, dtype=np.float32)
        homography_matrix, _ = cv2.findHomography(src_pts, dst_pts)
        
        # Save calibration
        calibration_data = {
            'homography_matrix': homography_matrix.tolist(),
            'screen_width': screen_width,
            'screen_height': screen_height
        }
        
        with open('calibration_data.json', 'w') as f:
            json.dump(calibration_data, f)
        
        print("Calibration complete! Saved to calibration_data.json")
        return homography_matrix
    else:
        print("Calibration failed. Not enough points captured.")
        return None

def calibrate():
    cap = cv2.VideoCapture(0)
    calibration_points_camera = []
    calibration_points_screen = []
    current_corner = 0
    
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:
        
        while current_corner < len(CORNERS):
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            corner_name, screen_pos = CORNERS[current_corner]
            
            # Draw instructions
            cv2.putText(frame, f"Point to {corner_name}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press SPACE when pointing", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Corner {current_corner + 1}/4", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    # Get index finger tip (landmark 8)
                    index_tip = hand_landmarks.landmark[8]
                    h, w, _ = frame.shape
                    cx, cy = int(index_tip.x * w), int(index_tip.y * h)
                    cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)
            
            cv2.imshow('Calibration', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and results.multi_hand_landmarks:
                # Capture calibration point
                hand_landmarks = results.multi_hand_landmarks[0]
                index_tip = hand_landmarks.landmark[8]
                calibration_points_camera.append([index_tip.x, index_tip.y])
                calibration_points_screen.append(screen_pos)
                print(f"Captured {corner_name}")
                current_corner += 1
            elif key == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if len(calibration_points_camera) == 4:
        # Compute homography
        src_pts = np.array(calibration_points_camera, dtype=np.float32)
        dst_pts = np.array(calibration_points_screen, dtype=np.float32)
        homography_matrix, _ = cv2.findHomography(src_pts, dst_pts)
        
        # Save calibration
        calibration_data = {
            'homography_matrix': homography_matrix.tolist(),
            'screen_width': SCREEN_WIDTH,
            'screen_height': SCREEN_HEIGHT
        }
        
        with open('calibration_data.json', 'w') as f:
            json.dump(calibration_data, f)
        
        print("Calibration complete! Saved to calibration_data.json")
        return True
    else:
        print("Calibration failed. Not enough points captured.")
        return False

if __name__ == "__main__":
    print("Starting calibration...")
    print(f"Screen dimensions: {SCREEN_WIDTH}x{SCREEN_HEIGHT}")
    print("Point your index finger at each corner and press SPACE")
    calibrate()

