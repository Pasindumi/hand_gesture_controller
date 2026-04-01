import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import json
import os

DATA_FILE = 'landmark_data.csv'
MODEL_FILE = 'model.h5'
LABELS_FILE = 'labels.json'

def main():
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Please run data collection first.")
        print("Note: Creating a dummy model to allow 'app.py' to run without crashing.")
        create_dummy_model()
        return

    # Load data
    try:
        df = pd.read_csv(DATA_FILE)
    except pd.errors.EmptyDataError:
        print(f"Error: {DATA_FILE} is empty. Creating a dummy model for now.")
        create_dummy_model()
        return

    if len(df) == 0:
        print("Dataset is empty. Creating a dummy model for now.")
        create_dummy_model()
        return

    print("Loading data...")
    # Extract features and labels
    X = df.drop('label', axis=1).values
    y = df['label'].values

    # Encode labels mathematically
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    # Save label mapping to be used in real-time prediction
    label_mapping = {int(index): label for index, label in enumerate(encoder.classes_)}
    with open(LABELS_FILE, 'w') as f:
        json.dump(label_mapping, f)
    print(f"Found {len(label_mapping)} unique classes.")

    # One hot encoding for neural network output
    num_classes = len(encoder.classes_)
    y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes=num_classes)

    # Split train and test data
    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

    # Build the Neural Network
    model = Sequential([
        Dense(128, activation='relu', input_shape=(X.shape[1],)),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Train the model
    print("Training the deep learning model...")
    model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Model Training Complete! Test Accuracy: {accuracy * 100:.2f}%")

    # Save model and parameters
    model.save(MODEL_FILE)
    print(f"Model successfully saved to {MODEL_FILE}")
    print(f"Labels successfully saved to {LABELS_FILE}")

def create_dummy_model():
    """Fallback method if the user attempts to run training without datasets."""
    print("Generating a dummy mock model...")
    # Default full classes to prevent KeyError in prediction script later
    labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)] + ['SPACE', 'DELETE']
    num_classes = len(labels)
    
    dummy_X = np.random.rand(10, 63)
    dummy_y = tf.keras.utils.to_categorical(np.random.randint(0, num_classes, 10), num_classes=num_classes)
    
    # Generate labels mapping json
    label_mapping = {i: label for i, label in enumerate(labels)}
    with open(LABELS_FILE, 'w') as f:
        json.dump(label_mapping, f)
        
    model = Sequential([
        Dense(10, activation='relu', input_shape=(63,)),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(dummy_X, dummy_y, epochs=1, verbose=0)
    model.save(MODEL_FILE)
    print(f"Dummy placeholder model saved to {MODEL_FILE}. Please collect real data soon.")

if __name__ == '__main__':
    main()
