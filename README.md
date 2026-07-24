\# Real-Time Sign Language to Text Conversion System



A webcam-based AI system that recognizes American Sign Language (ASL) hand signs

(A-Z) and converts them into text in real time — using only a laptop webcam,

no special hardware required.



!\[Sign Language to Text Demo](screenshots/demo.png)



\---



\## How It Works



1\. Webcam captures live video at \~30 FPS

2\. MediaPipe detects the hand and extracts 21 landmark points in 3D (63 numbers)

3\. A Random Forest classifier (200 trees) predicts the sign from those 63 numbers

4\. A stability filter confirms the letter after 1 second of consistent prediction

5\. The confirmed letter is added to the sentence on screen



Instead of feeding raw pixels into a heavy neural network, the system converts

the hand into a compact geometric feature vector and classifies that.

The result is a model that trains in minutes, runs on any laptop CPU,

and achieves 97.99% recognition accuracy.



\---



\## Results



| Metric              | Value         |

|---------------------|---------------|

| Overall Accuracy    | 97.99%        |

| Training Samples    | 49,917        |

| Testing Samples     | 12,480        |

| Classes             | 26 (A-Z)      |

| Model               | Random Forest |

| Trees               | 200           |

| Features per sample | 63            |

| Hardware required   | CPU only      |



\---



\## Tech Stack



\- Python 3.14

\- MediaPipe 0.10.35 (hand landmark detection)

\- OpenCV 5.0.0 (webcam + display)

\- scikit-learn 1.9.0 (Random Forest classifier)

\- NumPy, Pandas



\---



\## Project Structure



sign\_language\_project/

├── data/ <- landmark CSV (gitignored)

├── model/ <- trained model .pkl (gitignored)

├── collect\_data.py <- extract landmarks from dataset images

├── train\_model.py <- train and evaluate the model

├── recognize\_gui.py <- live webcam recognition app

├── requirements.txt <- dependencies

└── README.md





\---



\## How To Run



\### 1. Clone the repository



git clone https://github.com/shoumiksoul01/sign-language-to-text.git

cd sign-language-to-text





\### 2. Install dependencies



pip install -r requirements.txt





\### 3. Download the MediaPipe hand landmarker model

Download from:

https://storage.googleapis.com/mediapipe-models/hand\_landmarker/hand\_landmarker/float16/latest/hand\_landmarker.task



Place it in the project root as `hand\_landmarker.task`



\### 4. Download the dataset

Download ASL Alphabet dataset from Kaggle:

https://www.kaggle.com/datasets/grassknoted/asl-alphabet



Place it at: `data/asl\_alphabet\_train/`



\### 5. Extract landmarks



python collect\_data.py





\### 6. Train the model



python train\_model.py





\### 7. Run the live recognition app



python recognize\_gui.py





\---



\## Controls



| Key        | Action          |

|------------|-----------------|

| SPACE      | Add a space     |

| BACKSPACE  | Delete last letter |

| ESC        | Quit            |



\---



\## Known Limitations



\- Static signs only (J and Z require motion, may not recognize correctly)

\- Performance depends on lighting conditions

\- Trained on a specific dataset — may vary with different skin tones or backgrounds

\- Single hand only



\---



\## Future Improvements



\- Support for dynamic signs (J, Z) using motion tracking

\- Multi-hand support

\- Mobile app version

\- Real-time text-to-speech output

\- Support for other sign languages (BSL, BdSL)



\---



\## Dataset



ASL Alphabet Dataset from Kaggle:

https://www.kaggle.com/datasets/grassknoted/asl-alphabet



87,000 images across 29 classes (A-Z + del, nothing, space)

We use only the 26 letter classes (A-Z)



\---



\## Author



\*\*Sheikh Shoumik\*\*

GitHub: https://github.com/shoumiksoul01

Portfolio: https://shoumiksoul01.github.io

