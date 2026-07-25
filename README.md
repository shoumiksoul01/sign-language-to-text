<div align="center">

# 🖐 Sign Language to Text

### Real-Time ASL Recognition — No GPU. No Cloud. No Special Hardware.

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.35-00C853?style=flat-square)](https://developers.google.com/mediapipe)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0.0-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)
[![Accuracy](https://img.shields.io/badge/Accuracy-97.99%25-brightgreen?style=flat-square)]()
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)]()

<br/>

![Demo Screenshot](screenshots/demo.png)

*Recognizing ASL hand signs in real time using only a laptop webcam*

</div>

---

## What It Does

Point your webcam at your hand. Make an ASL sign. See the letter appear on screen — instantly, locally, with no internet required.

This system converts American Sign Language (ASL) hand signs (A–Z) into text in real time. Instead of throwing raw pixels at a heavy neural network, it converts each hand into a compact **63-number geometric fingerprint** and classifies that. The result is a model that trains in minutes, runs on any laptop CPU, and hits **97.99% accuracy**.

---

## How It Works

```
Webcam Feed
    │
    ▼
MediaPipe HandLandmarker
    │  Detects 21 hand keypoints in 3D
    │  (x, y, z) × 21 = 63 features
    ▼
Random Forest Classifier
    │  200 decision trees
    │  Trained on 49,917 samples
    ▼
Stability Filter
    │  Holds prediction for 1 second
    │  Prevents flickering output
    ▼
Letter Added to Sentence
```

---

## Results

| Metric | Value |
|---|---|
| Overall Accuracy | **97.99%** |
| Training Samples | 49,917 |
| Testing Samples | 12,480 |
| Classes | 26 (A–Z) |
| Model | Random Forest (200 trees) |
| Features per Frame | 63 (21 landmarks × 3D) |
| Inference Speed | ~17 FPS on CPU |
| GPU Required | ❌ No |
| Internet Required | ❌ No |
| Best Letters | F, P, T, X — 100% precision |
| Hardest Letter | U — 93% F1 |

---

## Tech Stack

| Library | Version | Role |
|---|---|---|
| Python | 3.14.4 | Core language |
| MediaPipe | 0.10.35 | Hand landmark detection |
| OpenCV | 5.0.0 | Webcam capture + display |
| scikit-learn | 1.9.0 | Random Forest classifier |
| NumPy | 2.5.1 | Numerical operations |
| Pandas | 3.0.5 | Data handling |

---

## Project Structure

```
sign_language_project/
│
├── collect_data.py        # Extract landmarks from dataset images → CSV
├── train_model.py         # Train Random Forest, evaluate, save model
├── recognize_gui.py       # Live webcam recognition app
│
├── data/
│   └── asl_alphabet_train/   # Kaggle dataset (not committed)
│   └── landmarks.csv         # Extracted features (not committed)
│
├── model/
│   └── sign_model.pkl        # Trained model (not committed)
│
├── hand_landmarker.task   # MediaPipe model (auto-downloaded)
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/shoumiksoul01/sign-language-to-text.git
cd sign-language-to-text
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Get the **ASL Alphabet** dataset from Kaggle:
👉 [kaggle.com/datasets/grassknoted/asl-alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

Extract and place it at:
```
data/asl_alphabet_train/A/
data/asl_alphabet_train/B/
...
```

### 4. Extract hand landmarks
```bash
python collect_data.py
```
This processes all 78,000 images and saves `data/landmarks.csv`. Takes ~15 minutes.

### 5. Train the model
```bash
python train_model.py
```
Trains in ~3 minutes. Prints per-letter accuracy and saves `model/sign_model.pkl`.

### 6. Run the live app
```bash
python recognize_gui.py
```

---

## Controls

| Key | Action |
|---|---|
| `SPACE` | Add a space |
| `BACKSPACE` | Delete last letter |
| `ESC` | Quit |

---

## GUI Features

- 🟢 **LIVE** / 🔴 **NO HAND** camera status indicator
- Large current sign letter display
- Real-time confidence bar
- Hold progress bar (fills as you hold a sign)
- Accumulated sentence display
- FPS counter
- 21 hand landmark dots drawn on the webcam feed

---

## Why Random Forest Over a Neural Network?

Most sign language projects use CNNs trained on raw images. This approach has a key problem: the model learns the background as much as the hand.

By extracting **normalized 3D landmark coordinates** with MediaPipe, the feature vector describes only the hand's geometric shape — scale-invariant, background-invariant, and position-invariant. A Random Forest classifier then trains on these 63 numbers in seconds, achieving better accuracy than a CNN would on this dataset size, with a fraction of the compute.

---

## Known Limitations

- Static signs only — J and Z require motion and may not recognize correctly
- Performance depends on lighting conditions (well-lit hand works best)
- Single hand only
- Trained on a specific dataset — may vary across different skin tones or backgrounds

---

## Future Work

- [ ] Dynamic sign support (J, Z) using motion tracking
- [ ] Text-to-speech output
- [ ] Multi-hand support
- [ ] Mobile app version
- [ ] Support for Bangladesh Sign Language (BdSL)
- [ ] Personalized training data collection per user

---

## Dataset

**ASL Alphabet** by grassknoted on Kaggle
87,000 images · 29 classes · 200×200px
We use only the 26 letter classes (A–Z)
👉 [Download here](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

---

## Team

| Name | ID | Contribution |
|---|---|---|
| Sk Shoumik Haque | 232-35-034 | System architecture, GUI, model integration, GitHub |
| Maliha Rahman | 232-35-229 | Data pipeline, landmark extraction, preprocessing |
| Arafat Islam | 232-35-432 | Model training, evaluation, testing, debugging |
| Mst. Sumaya Khoundker | 232-35-175 | Feature engineering, data analysis, performance evaluation |

**Supervisor:** Mr. Md. Rashedul Alam, Lecturer — Dept. of Software Engineering, DIU

---

## Course Info

**Course:** Artificial Intelligence (SE 333) · Summer 2026  
**University:** Daffodil International University

---

<div align="center">

Made with 🖐 and Python · [shoumiksoul01.github.io](https://shoumiksoul01.github.io)

</div>
