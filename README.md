Face Expression Recognition App
Overview

This application detects and classifies human facial expressions in real time using a webcam feed.
It recognizes six emotions: happiness, sadness, anger, fear, surprise, and neutral, then overlays a corresponding PNG emoji on the detected face.

Tech Stack

Language: Python

Machine Learning: TensorFlow / Keras

Computer Vision: OpenCV, MediaPipe

Interaction: Real-time camera stream

Model

The model is trained on the Facial Expression Recognition (FER/FRE) dataset, a public dataset containing thousands of labeled facial images across emotion classes.

Training

To train your own model:

python train_model.py


This script:

Loads the FRE dataset (download instructions below)

Preprocesses and augments images

Builds and trains a CNN model

Saves model weights to model/emoji_model.h5

You can modify hyperparameters in train_model.py to adjust batch size, learning rate, or epochs.

Download the FRE Dataset

Download the dataset from the official source:
https://www.kaggle.com/datasets/msambare/fer2013

Place the unzipped folder inside the data/ directory (ignored by Git).

Installation

Clone the repository:

git clone https://github.com/RaulM2006/face-expression-recognition-app.git
cd face-expression-recognition-app


Create a virtual environment:

python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt

Usage
Run in Webcam Mode
python run_realtime.py


The webcam feed opens.

Detected faces are analyzed in real time.

The app displays bounding boxes, predicted emotions, and their corresponding emoji overlays

Folder Structure
face-expression-recognition-app/
│
├── run_realtime.py                 # Main entry point (real-time inference)
├── train_model.py         # Training script
├── models/                 # Trained model weights
├── data/                  # Dataset folder (ignored in Git)
├── assets/                # PNG emoji files
├── requirements.txt
└── README.md

Author

Developed by Moldovan Raul

License

MIT License
