# Real-Time-Hand-Gesture-Recognition
A Python-based hand gesture recognition system using computer vision and machine learning. The application detects hand landmarks through a webcam and classifies gestures in real time.
Real-Time Hand Gesture Recognition

A Python-based hand gesture recognition system using computer vision and machine learning. The application detects hand landmarks through a webcam and classifies gestures in real time.

Features
Hand detection and landmark extraction using MediaPipe.
Extraction of 21 hand landmarks (X, Y coordinates).
Landmark normalization and feature preprocessing.
Handedness handling for left and right hands.
Gesture classification using K-Nearest Neighbors (KNN).
Model evaluation using accuracy and confusion matrix.
Real-time gesture recognition through webcam.
Technologies
Python
OpenCV
MediaPipe
scikit-learn
NumPy
Pandas
Joblib
Project Workflow
Data Collection: Extract hand landmarks from gesture images using MediaPipe.
Data Preprocessing: Normalize landmark coordinates and prepare the feature dataset.
Model Training: Train a KNN classifier using labeled gesture data.
Evaluation: Evaluate model performance using a train/test split, accuracy and confusion matrix.
Real-Time Recognition: Detect hand landmarks from webcam input and classify the corresponding gesture.
Model

The project uses a K-Nearest Neighbors classifier with 5 neighbors. MediaPipe extracts hand landmarks, which are transformed into numerical features used by the classification model.

Requirements

Install the required Python packages:

bash
pip install opencv-python mediapipe scikit-learn numpy pandas joblib


The MediaPipe hand landmarker model file and trained classification model must also be available before running the application.
