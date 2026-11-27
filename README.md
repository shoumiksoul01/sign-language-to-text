<div align="center">

# Sign Language to Text

**Real-time ASL fingerspelling recognition from a plain laptop webcam.**
No GPU. No cloud. No special hardware.

**[Try the live demo](https://shoumiksoul01.github.io/sign-language-to-text/)** (runs in your browser, no video is uploaded)

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.35-00A67E?style=for-the-badge)](https://developers.google.com/mediapipe)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.99%25-2EA44F?style=for-the-badge)](#results)

<br/>

<img src="screenshots/demo.png" alt="Sign Language to Text demo" width="85%"/>

</div>

<br/>

## Overview

Hold up an ASL letter in front of your webcam and it appears as text on screen. Everything runs locally on the CPU, so it works offline.

Most sign recognition projects feed raw camera frames into a CNN, which means the model has to learn to ignore backgrounds, lighting and skin tone before it can learn the sign itself. This project takes a different route. [MediaPipe](https://developers.google.com/mediapipe) finds 21 landmarks on the hand, and those landmarks become a 63-number description of the hand's shape. A Random Forest classifies that vector. Training takes a few minutes and inference runs on any laptop.

## Demo

<table>
  <tr>
    <td align="center"><img src="screenshots/letter_b.png" alt="Letter B" width="100%"/><br/><sub><b>B</b></sub></td>
    <td align="center"><img src="screenshots/letter_a.png" alt="Letter A" width="100%"/><br/><sub><b>A</b></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="screenshots/letter_y.png" alt="Letter Y" width="100%"/><br/><sub><b>Y</b></sub></td>
    <td align="center"><img src="screenshots/letter_w.png" alt="Letter W" width="100%"/><br/><sub><b>W</b></sub></td>
  </tr>
</table>

## How It Works

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe<br/>HandLandmarker]
    B --> C[63 features<br/>21 points x 3D]
    C --> D[Random Forest<br/>200 trees]
    D --> E[Vote buffer<br/>last 7 frames]
    E --> F[Hold filter<br/>1 second]
    F --> G[Letter added<br/>to sentence]
```

1. **Capture.** OpenCV grabs a frame and mirrors it.
2. **Landmarks.** MediaPipe returns 21 hand keypoints, each with x, y, z. That gives 21 x 3 = 63 numbers.
3. **Classify.** A Random Forest of 200 trees predicts the letter from those 63 numbers.
4. **Smooth.** The most common prediction across the last 7 frames wins, which removes single-frame glitches.
5. **Confirm.** The same letter has to be held for 1 second before it is typed. Without this, one held sign would type itself many times a second.

## Results

Measured on a held-out 20% test split of the dataset.

| Metric | Value |
|---|---|
| Overall accuracy | **97.99%** |
| Training samples | 49,917 |
| Test samples | 12,480 |
| Classes | 26 (A-Z) |
| Model | Random Forest, 200 trees |
| Features per sample | 63 |
| Hardware | CPU only, no internet |

<details>
<summary><b>Per-letter F1-score</b></summary>

<br/>

| Letter | F1 | Letter | F1 | Letter | F1 |
|:-:|:-:|:-:|:-:|:-:|:-:|
| A | 0.98 | J | 0.99 | S | 0.98 |
| B | 0.99 | K | 0.98 | T | 0.99 |
| C | 0.99 | L | 0.99 | U | 0.93 |
| D | 0.99 | M | 0.95 | V | 0.96 |
| E | 0.98 | N | 0.95 | W | 0.99 |
| F | 0.99 | O | 0.99 | X | 0.98 |
| G | 0.99 | P | 0.98 | Y | 0.99 |
| H | 0.98 | Q | 0.98 | Z | 0.99 |
| I | 0.99 | R | 0.96 | | |

The weakest letters are U, M and N, which look very similar to other signs when the hand is viewed from the front.

</details>

> **A note on real-world performance.** The 97.99% figure is on the dataset's test split. With a live webcam, results depend heavily on lighting and how closely your hand position matches the training images. A bright, evenly lit hand against a plain background works best.

> **Two models.** The desktop app uses a 200-tree Random Forest (97.99% test accuracy). The browser demo uses a smaller 40-tree forest (93.38%) so it downloads quickly, about 16 MB.

## Getting Started

**1. Clone and install**

```bash
git clone https://github.com/shoumiksoul01/sign-language-to-text.git
cd sign-language-to-text
pip install -r requirements.txt
```

**2. Get the dataset**

Download [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) from Kaggle and extract it so the folders look like this:

```
data/asl_alphabet_train/A/
data/asl_alphabet_train/B/
...
```

**3. Extract landmarks** (about 15 minutes)

```bash
python collect_data.py
```

This downloads the MediaPipe hand model on first run and writes `data/landmarks.csv`.

**4. Train** (about 3 minutes)

```bash
python train_model.py
```

Prints a per-letter report and saves the model to `model/sign_model.pkl`.

**5. Run the app**

```bash
python recognize_gui.py
```

> The scripts use absolute Windows paths such as `D:\sign_language_project\...`. If your project lives somewhere else, update the path constants at the top of each file.

### Controls

| Key | Action |
|---|---|
| `SPACE` | Add a space |
| `BACKSPACE` | Delete the last letter |
| `ESC` | Quit |

## Project Structure

```
.
├── collect_data.py      # dataset images -> landmark CSV
├── train_model.py       # train, evaluate and save the Random Forest
├── recognize_gui.py     # live webcam app
├── requirements.txt
├── data/                # dataset and landmarks.csv (not committed)
└── model/               # sign_model.pkl (not committed)
```

## Tech Stack

| | |
|---|---|
| **Language** | Python 3.14 |
| **Hand tracking** | MediaPipe 0.10.35 (Tasks API) |
| **Video and UI** | OpenCV 5.0 |
| **Model** | scikit-learn 1.9 (Random Forest) |
| **Data** | NumPy, Pandas |

## Limitations

- **Static letters only.** J and Z involve motion, so a single frame cannot capture them properly.
- **Lighting sensitive.** Dim or uneven light makes landmark detection less reliable.
- **One hand at a time.**
- **Single dataset.** Accuracy may drop on hands, skin tones and backgrounds that differ from the training images.

## Roadmap

- [ ] Dynamic signs (J, Z) with motion tracking
- [ ] Collect personal training samples to adapt to a specific user
- [ ] Text-to-speech output
- [ ] Bangla Sign Language support
- [ ] Mobile version

## Dataset

[ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) by grassknoted on Kaggle. It has 87,000 images across 29 classes at 200x200 px. Only the 26 letter classes are used, which is 78,000 images. MediaPipe detected a hand in 62,397 of them, and those became the training and test data.

---

<div align="center">

Built by **[Sk Shoumik Haque](https://github.com/shoumiksoul01)** &nbsp;|&nbsp; [Portfolio](https://shoumiksoul01.github.io)

</div>