# AI-Based Sign Language Recognition System

A complete real-time sign language recognition system written in Python. It detects hand landmarks using MediaPipe, processes them through a custom neural network using TensorFlow, forms dynamic sentences, and outputs speech using pyttsx3.

## 🚀 Key Features
- **Real-Time Recognition:** Smooth detection over webcam at >15 FPS.
- **Dynamic Normalization:** Captures distance-agnostic spatial information for accurate prediction.
- **Two-Hands Reset:** Show both hands directly to the camera to instantly clear the sentence and buffer.
- **Text-to-Speech:** Press `s` at any time to read the formed sentence aloud.
- **Dark/Light Theme:** Press `t` to toggle UI colors easily.
- **Data Collection Script:** Quickly collect custom signs or standard A-Z alphabets.

## 📦 Instructions to Run

### Step 1: Install Dependencies
Ensure you are in your project root, then run:
```bash
pip install -r requirements.txt
```
Make sure you have `tensorflow`, `scikit-learn`, `pandas`, `mediapipe`, `opencv-python`, and `pyttsx3` installed.

### Step 2: Data Collection
To train the model, we first need to collect images/landmarks. Let's create our dataset.
```bash
python data_collection.py
```
**Controls during Data Collection:**
- **'c'**: Start or stop collecting frames for the current letter shown on top left.
- **'n'**: Skip to the next class (From 'A' to 'B').
- **'p'**: Go back to the previous class.
- **'q'**: Quit when done.
Try to gather at least 500 samples for each sign (A-Z, SPACE, DELETE) under different lighting and hand rotations.

### Step 3: Model Training
Once data is collected (`landmark_data.csv` is populated), train your neural network:
```bash
python train_model.py
```
This script will:
- Process & mathematically normalize your dataset.
- Train a Dense Deep Learning network over 50 epochs.
- Save a highly accurate `model.h5` and mapping `labels.json`.
*Note: If you run this without capturing data first, a temporary dummy model will be generated so `app.py` doesn't crash, but prediction will be random.*

### Step 4: Run the Real-Time Application
Launch the robust UI interface for classification!
```bash
python app.py
```

**App Controls:**
- **Hold Sign (1.5s)**: Lock in your letter/sign safely (visualized by the bottom-right wait bar).
- **Two Hands Displayed**: Will instantly trigger a "System Reset" and clear your sentence.
- **'s'**: Trigger Python to physically speak the formed sentence aloud via voice synthesis.
- **'t'**: Toggle the Dark/Light UI theme styling.
- **'c'**: Manually clear the sentence text.
- **'q'**: Quit application.

## 🧪 Advanced Testing Tips
- **Flicker-Free Logic:** Try doing the letter 'SPACE' repeatedly by breaking off the sign then putting it back.
- **Distances:** Try moving your hand very close and very far away from the webcam. The custom coordinate translation logic in code guarantees scale/position invariance.
