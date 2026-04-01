import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import collections
import time
import pyttsx3
import threading
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# File paths
MODEL_FILE = 'model.h5'
LABELS_FILE = 'labels.json'
HAND_LANDMARKER_TASK = 'hand_landmarker.task'

# Check if model exists, if not, provide instructions
if not os.path.exists(HAND_LANDMARKER_TASK):
    print(f"Error: {HAND_LANDMARKER_TASK} not found.")
    print("Downloading the model...")
    try:
        import requests
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        r = requests.get(url, allow_redirects=True)
        open(HAND_LANDMARKER_TASK, 'wb').write(r.content)
        print("Model downloaded successfully.")
    except Exception as e:
        print(f"Failed to download model: {e}")
        print("Please download it manually from: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

# Initialize the hand landmarker
base_options = python.BaseOptions(model_asset_path=HAND_LANDMARKER_TASK)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2, # Allow 2 hands for reset logic
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Initialize TTS Engine safely in a thread
def speak_text(text):
    if not text.strip():
        return
    def run_tts():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except RuntimeError:
            pass # Catch loop already running exception
    threading.Thread(target=run_tts, daemon=True).start()

def draw_landmarks_on_image(image, detection_result, theme_color=(0, 255, 255)):
    """Draws hand landmarks on the image using custom logic with a glowing effect."""
    if not detection_result.hand_landmarks:
        return image

    for hand_landmarks in detection_result.hand_landmarks:
        # Connections logic
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4), # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8), # Index
            (9, 10), (10, 11), (11, 12),    # Middle
            (13, 14), (14, 15), (15, 16),   # Ring
            (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
            (5, 9), (9, 13), (13, 17)       # Palm
        ]
        
        # Draw glowing lines
        for start, end in connections:
            p1 = hand_landmarks[start]
            p2 = hand_landmarks[end]
            x1, y1 = int(p1.x * image.shape[1]), int(p1.y * image.shape[0])
            x2, y2 = int(p2.x * image.shape[1]), int(p2.y * image.shape[0])
            
            # Glow effect (thicker line with lower opacity drawn directly on image will just be a thicker line)
            # We simulate glow by drawing a thick dark/colored line and a thin white line
            cv2.line(image, (x1, y1), (x2, y2), theme_color, 6, cv2.LINE_AA)
            cv2.line(image, (x1, y1), (x2, y2), (255, 255, 255), 2, cv2.LINE_AA)

        # Draw points
        for landmark in hand_landmarks:
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])
            cv2.circle(image, (x, y), 6, theme_color, -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
            
    return image

def normalize_landmarks(hand_landmarks):
    """Normalizes landmarks relative to the wrist."""
    base_x, base_y, base_z = hand_landmarks[0].x, hand_landmarks[0].y, hand_landmarks[0].z
    normalized = []
    
    for lm in hand_landmarks:
        normalized.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
    
    max_val = max([abs(val) for val in normalized])
    if max_val > 0:
        normalized = [val / max_val for val in normalized]
        
    return normalized

def main():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
        print("Error: Models not found. Please run train_model.py first.")
        return

    # Load Model and Labels
    model = tf.keras.models.load_model(MODEL_FILE)
    
    with open(LABELS_FILE, 'r') as f:
        label_mapping = json.load(f)
    label_mapping = {int(k): v for k, v in label_mapping.items()}

    cap = cv2.VideoCapture(0)
    # Request a higher resolution from the webcam for better large-mode display
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Enable a resizable window so it stretches to fill the screen
    cv2.namedWindow('Sign Language Recognition', cv2.WINDOW_NORMAL)
    
    # State flags
    sentence = ""
    prediction_buffer = collections.deque(maxlen=15)
    
    # Motion tracking for dynamic gestures (J and Z)
    pinky_history = collections.deque(maxlen=30) # For 'J'
    index_history = collections.deque(maxlen=30) # For 'Z'
    
    last_commit_time = time.time()
    COOLDOWN_SECONDS = 1.5
    dark_theme = True
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break
            
        image = cv2.flip(image, 1)
        H, W, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process with Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = detector.detect(mp_image)
        
        # UI Colors
        bg_color = (25, 25, 25) if dark_theme else (245, 245, 245)
        text_color = (255, 255, 255) if dark_theme else (30, 30, 30)
        accent_color = (255, 144, 30) if dark_theme else (200, 100, 20) # A nice sleek blue/orange
        glow_color = (255, 144, 30) if dark_theme else (150, 50, 10)
        
        overlay = image.copy()
        
        # Floating Top-Left HUD Panel for Stats
        cv2.rectangle(overlay, (15, 15), (350, 120), bg_color, -1)
        # Floating Bottom HUD Panel for Sentence
        cv2.rectangle(overlay, (15, H - 85), (W - 15, H - 15), bg_color, -1)
        # Floating Top-Right HUD Panel for Controls
        cv2.rectangle(overlay, (W - 370, 15), (W - 15, 55), bg_color, -1)
        
        # Apply alpha blending for glassmorphism effect
        alpha = 0.85
        image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        
        # Add sleek borders to panels
        cv2.rectangle(image, (15, 15), (350, 120), accent_color, 2, cv2.LINE_AA)
        cv2.rectangle(image, (15, H - 85), (W - 15, H - 15), accent_color, 2, cv2.LINE_AA)
        cv2.rectangle(image, (W - 370, 15), (W - 15, 55), accent_color, 2, cv2.LINE_AA)

        is_resetting = False
        if results.hand_landmarks and len(results.hand_landmarks) == 2:
            sentence = ""
            prediction_buffer.clear()
            pinky_history.clear()
            index_history.clear()
            is_resetting = True
            
            # Reset Overlay Effect
            reset_overlay = image.copy()
            cv2.rectangle(reset_overlay, (0, 0), (W, H), (0, 0, 200), -1)
            image = cv2.addWeighted(reset_overlay, 0.3, image, 0.7, 0)
            
            text_size = cv2.getTextSize("SYSTEM RESETTING", cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)[0]
            text_x = (W - text_size[0]) // 2
            cv2.putText(image, "SYSTEM RESETTING", (text_x, H//2), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)

        current_confidence = 0.0
        current_prediction = ""
        
        if not is_resetting and results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            image = draw_landmarks_on_image(image, results, theme_color=accent_color)
            
            # Predict Static Sign
            features = normalize_landmarks(hand_landmarks)
            prediction = model.predict(np.array([features]), verbose=0)
            predicted_class = np.argmax(prediction, axis=1)[0]
            current_confidence = np.max(prediction) * 100
            current_prediction = label_mapping.get(predicted_class, "Unknown")

            # --- DYNAMIC GESTURE TRACKING ---
            idx_tip = hand_landmarks[8]
            pky_tip = hand_landmarks[20]
            index_history.append((int(idx_tip.x * W), int(idx_tip.y * H)))
            pinky_history.append((int(pky_tip.x * W), int(pky_tip.y * H)))

            # Draw Traces for Visualization with fading effect
            for i in range(1, len(index_history)):
                thickness = int(np.interp(i, [0, len(index_history)], [1, 5]))
                cv2.line(image, index_history[i-1], index_history[i], accent_color, thickness, cv2.LINE_AA)
            for i in range(1, len(pinky_history)):
                thickness = int(np.interp(i, [0, len(pinky_history)], [1, 5]))
                cv2.line(image, pinky_history[i-1], pinky_history[i], (200, 100, 255), thickness, cv2.LINE_AA)

            # Heuristic Override for 'J'
            if current_prediction == 'I' and len(pinky_history) > 20:
                y_coords = [p[1] for p in pinky_history]
                x_coords = [p[0] for p in pinky_history]
                if y_coords[-1] > y_coords[0] + 50 and abs(x_coords[-1] - x_coords[0]) > 30:
                    current_prediction = 'J'
                    current_confidence = 100.0

            # Heuristic Override for 'Z'
            if (current_prediction == '1' or current_prediction == 'D') and len(index_history) > 25:
                x_coords = [p[0] for p in index_history]
                if abs(x_coords[-1] - x_coords[0]) > 100:
                    current_prediction = 'Z'
                    current_confidence = 100.0
            # ---------------------------------
            
            if current_confidence > 80.0:
                prediction_buffer.append(current_prediction)
            
        if len(prediction_buffer) > 0 and not is_resetting:
            most_common = max(set(prediction_buffer), key=prediction_buffer.count)
            if prediction_buffer.count(most_common) >= 10:
                if time.time() - last_commit_time > COOLDOWN_SECONDS:
                    if most_common == 'SPACE': sentence += ' '
                    elif most_common == 'DELETE': sentence = sentence[:-1]
                    else: sentence += most_common
                    prediction_buffer.clear()
                    pinky_history.clear()
                    index_history.clear()
                    last_commit_time = time.time()
                    
                    # Flash green effect on commit
                    flash_overlay = image.copy()
                    cv2.rectangle(flash_overlay, (0, 0), (W, H), (0, 255, 0), -1)
                    image = cv2.addWeighted(flash_overlay, 0.15, image, 0.85, 0)
                    
        # Professional Typography
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(image, "SIGN DETECTED", (30, 40), font, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(image, f"{current_prediction}", (30, 95), font, 1.8, accent_color, 2, cv2.LINE_AA)
        
        cv2.putText(image, "CONFIDENCE", (190, 40), font, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
        conf_color = (0, 255, 0) if current_confidence > 80 else (0, 165, 255) if current_confidence > 50 else (0, 0, 255)
        cv2.putText(image, f"{current_confidence:.1f}%", (190, 95), font, 1.2, conf_color, 2, cv2.LINE_AA)
        
        cv2.putText(image, "OUTPUT STREAM", (30, H - 55), font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(image, f"{sentence}_", (30, H - 25), cv2.FONT_HERSHEY_COMPLEX, 0.9, text_color, 2, cv2.LINE_AA)
        
        cv2.putText(image, "[S] Speak  [T] Theme  [C] Clear", (W - 355, 38), font, 0.5, text_color, 1, cv2.LINE_AA)

        # Dynamic Circular Progress Indicator (HUD style)
        time_since_commit = time.time() - last_commit_time
        if time_since_commit < COOLDOWN_SECONDS and not is_resetting:
            progress_ratio = time_since_commit / COOLDOWN_SECONDS
            angle = int(360 * progress_ratio)
            
            center = (390, 65) # Draw it next to the slightly wider top-left HUD
            radius = 25
            # Draw background circle
            cv2.circle(image, center, radius, (80, 80, 80), 3, cv2.LINE_AA)
            # Draw progress arc (ellipse function)
            cv2.ellipse(image, center, (radius, radius), 270, 0, angle, accent_color, 4, cv2.LINE_AA)
            # Put a small dot in the middle
            cv2.circle(image, center, 3, accent_color, -1, cv2.LINE_AA)

        cv2.imshow('Sign Language Recognition', image)
        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'): break
        elif key == ord('c'): sentence = ""
        elif key == ord('s'): speak_text(sentence)
        elif key == ord('t'): dark_theme = not dark_theme
                
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

if __name__ == '__main__':
    main()
