import cv2
import mediapipe as mp
import numpy as np
import csv
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# MediaPipe Initialization (Tasks API)
MODEL_PATH = 'hand_landmarker.task'

# Check if model exists, if not, provide instructions
if not os.path.exists(MODEL_PATH):
    print(f"Error: {MODEL_PATH} not found.")
    print("Downloading the model...")
    import requests
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    r = requests.get(url, allow_redirects=True)
    open(MODEL_PATH, 'wb').write(r.content)
    print("Model downloaded successfully.")

# Initialize the hand landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Data Configuration
DATA_FILE = 'landmark_data.csv'

# Labels: A to Z, SPACE, DELETE
LABELS = [chr(i) for i in range(ord('A'), ord('Z') + 1)] + ['SPACE', 'DELETE']

def draw_landmarks_on_image(rgb_image, detection_result):
    """Draws hand landmarks on the image."""
    annotated_image = np.copy(rgb_image)
    if not detection_result.hand_landmarks:
        return annotated_image

    for hand_landmarks in detection_result.hand_landmarks:
        # Draw points
        for landmark in hand_landmarks:
            x = int(landmark.x * annotated_image.shape[1])
            y = int(landmark.y * annotated_image.shape[0])
            cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)
        
        # Draw connections (simplified)
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4), # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8), # Index
            (9, 10), (10, 11), (11, 12),    # Middle
            (13, 14), (14, 15), (15, 16),   # Ring
            (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
            (5, 9), (9, 13), (13, 17)       # Palm
        ]
        for start, end in connections:
            p1 = hand_landmarks[start]
            p2 = hand_landmarks[end]
            x1, y1 = int(p1.x * annotated_image.shape[1]), int(p1.y * annotated_image.shape[0])
            x2, y2 = int(p2.x * annotated_image.shape[1]), int(p2.y * annotated_image.shape[0])
            cv2.line(annotated_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
    return annotated_image

def normalize_landmarks(hand_landmarks):
    """
    Normalizes the hand landmarks relative to the wrist (landmark 0).
    """
    base_x, base_y, base_z = hand_landmarks[0].x, hand_landmarks[0].y, hand_landmarks[0].z
    normalized = []
    
    for lm in hand_landmarks:
        normalized.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
    
    # Scale invariance
    max_val = max([abs(val) for val in normalized])
    if max_val > 0:
        normalized = [val / max_val for val in normalized]
        
    return normalized

def main():
    # Initialize the CSV file with headers if it doesn't exist
    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, mode='w', newline='') as f:
            writer = csv.writer(f)
            header = ['label'] + [f'lm_{i}' for i in range(63)]
            writer.writerow(header)
            
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    current_label_idx = 0
    is_collecting = False
    samples_collected = 0
    REQUIRED_SAMPLES = 500
    
    print("Sign Language Data Collection Started (Tasks API).")
    print("Press 'c' to start/stop collection.")
    print("Press 'n' for next class, 'p' for previous class.")
    print("Press 'q' to quit.")
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break
        
        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image with Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = detector.detect(mp_image)
        
        # Display Info
        label_name = LABELS[current_label_idx]
        cv2.putText(image, f"Class: {label_name}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(image, f"Samples: {samples_collected} / {REQUIRED_SAMPLES}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(image, "Controls: 'c' Toggle | 'n' Next | 'p' Prev | 'q' Quit", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        if is_collecting:
            cv2.putText(image, "COLLECTING...", (350, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
        if results.hand_landmarks:
            # Draw landmarks
            image = draw_landmarks_on_image(image, results)
            
            # Use the first hand detected
            hand_landmarks = results.hand_landmarks[0]
            
            if is_collecting and samples_collected < REQUIRED_SAMPLES:
                features = normalize_landmarks(hand_landmarks)
                with open(DATA_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([label_name] + features)
                samples_collected += 1
                
            if samples_collected >= REQUIRED_SAMPLES:
                is_collecting = False
        
        cv2.imshow('Data Collection', image)
        
        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            is_collecting = not is_collecting
        elif key == ord('n'):
            current_label_idx = (current_label_idx + 1) % len(LABELS)
            samples_collected = 0
            is_collecting = False
        elif key == ord('p'):
            current_label_idx = (current_label_idx - 1) % len(LABELS)
            samples_collected = 0
            is_collecting = False
            
    cap.release()
    cv2.destroyAllWindows()
    # Close detector
    detector.close()

if __name__ == '__main__':
    main()
