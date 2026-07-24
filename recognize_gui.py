import cv2
import numpy as np
import pickle
import time
import mediapipe as mp
from collections import deque, Counter

# ── Load model ───────────────────────────────────────────────────────────────
MODEL_PATH      = r"D:\sign_language_project\model\sign_model.pkl"
LANDMARKER_PATH = r"D:\sign_language_project\hand_landmarker.task"

with open(MODEL_PATH, 'rb') as f:
    data    = pickle.load(f)
model   = data['model']
classes = data['classes']

# ── MediaPipe setup ───────────────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=LANDMARKER_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.2
)

# ── Colors ────────────────────────────────────────────────────────────────────
PANEL_COLOR = (20, 20, 35)
ACCENT      = (0, 200, 255)
GREEN       = (0, 220, 100)
WHITE       = (255, 255, 255)
GRAY        = (140, 140, 155)
RED         = (50, 50, 180)
DARK_ACCENT = (0, 100, 130)

# ── Settings ──────────────────────────────────────────────────────────────────
STABILITY_TIME   = 1.0
MIN_CONFIDENCE   = 0.70
VOTE_BUFFER_SIZE = 7
PANEL_WIDTH      = 300

# ── State ─────────────────────────────────────────────────────────────────────
sentence       = ""
current_letter = ""
confidence_val = 0.0
stable_letter  = ""
stable_start   = None
progress       = 0.0
vote_buffer    = deque(maxlen=VOTE_BUFFER_SIZE)
fps            = 0
frame_count    = 0
fps_start      = time.time()

def draw_landmarks(frame, hand_landmarks, w, h):
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17)
    ]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], DARK_ACCENT, 2)
    for i, (x, y) in enumerate(pts):
        color = ACCENT if i == 0 else GREEN
        cv2.circle(frame, (x, y), 6, color, -1)
        cv2.circle(frame, (x, y), 6, WHITE, 1)

def draw_bar(canvas, x, y, w, h, value, color):
    cv2.rectangle(canvas, (x, y), (x+w, y+h), (40, 40, 60), -1)
    if value > 0:
        cv2.rectangle(canvas, (x, y), (x+int(w*value), y+h), color, -1)
    cv2.rectangle(canvas, (x, y), (x+w, y+h), GRAY, 1)

def draw_panel(canvas, cam_w, h, detected):
    px = cam_w
    fw = cam_w + PANEL_WIDTH

    cv2.rectangle(canvas, (px, 0), (fw, h), PANEL_COLOR, -1)
    cv2.line(canvas, (px, 0), (px, h), ACCENT, 2)

    # Title
    cv2.putText(canvas, "SIGN LANGUAGE", (px+15, 32),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, ACCENT, 1)
    cv2.putText(canvas, "TO TEXT", (px+15, 58),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, ACCENT, 1)
    cv2.line(canvas, (px+10, 68), (fw-10, 68), DARK_ACCENT, 1)

    # Camera status
    dot_color = GREEN if detected else RED
    cv2.circle(canvas, (fw-20, 20), 7, dot_color, -1)
    status_text = "LIVE" if detected else "NO HAND"
    cv2.putText(canvas, status_text, (fw-70, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                GREEN if detected else RED, 1)

    # Current sign
    cv2.putText(canvas, "CURRENT SIGN", (px+15, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1)
    letter = current_letter if detected else "-"
    letter_color = ACCENT if detected else GRAY
    cv2.putText(canvas, letter, (px+85, 175),
                cv2.FONT_HERSHEY_DUPLEX, 5.0, letter_color, 6)

    # Confidence
    cv2.putText(canvas, "CONFIDENCE", (px+15, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1)
    draw_bar(canvas, px+15, 208, 260, 12, confidence_val, GREEN)
    cv2.putText(canvas, f"{confidence_val*100:.0f}%", (px+235, 219),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, WHITE, 1)

    # Hold progress
    cv2.putText(canvas, "HOLD PROGRESS", (px+15, 242),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1)
    bar_color = GREEN if progress >= 1.0 else ACCENT
    draw_bar(canvas, px+15, 250, 260, 12, progress, bar_color)

    cv2.line(canvas, (px+10, 278), (fw-10, 278), DARK_ACCENT, 1)

    # Sentence
    cv2.putText(canvas, "SENTENCE", (px+15, 300),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1)
    display = sentence[-16:] if len(sentence) > 16 else sentence
    cv2.putText(canvas, display if display else "_", (px+15, 332),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, WHITE, 2)

    cv2.line(canvas, (px+10, 355), (fw-10, 355), DARK_ACCENT, 1)

    # How it works
    cv2.putText(canvas, "HOW IT WORKS", (px+15, 375),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1)
    cv2.putText(canvas, "Hold a sign steadily.", (px+15, 393),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, GRAY, 1)
    cv2.putText(canvas, "Once recognized, the", (px+15, 410),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, GRAY, 1)
    cv2.putText(canvas, "letter is added to", (px+15, 427),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, GRAY, 1)
    cv2.putText(canvas, "your sentence.", (px+15, 444),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, GRAY, 1)

    cv2.line(canvas, (px+10, 458), (fw-10, 458), DARK_ACCENT, 1)

    # Controls
    cv2.putText(canvas, "SPACE  = add space", (px+15, 476),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, GRAY, 1)
    cv2.putText(canvas, "BKSP   = delete last", (px+15, 492),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, GRAY, 1)
    cv2.putText(canvas, "ESC    = quit", (px+15, 508),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, GRAY, 1)

# ── Main loop ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cv2.namedWindow("Sign Language to Text", cv2.WINDOW_NORMAL)

print("Starting Sign Language to Text...")
print("SPACE = space | BACKSPACE = delete | ESC = quit")

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # FPS
        frame_count += 1
        if time.time() - fps_start >= 1.0:
            fps         = frame_count
            frame_count = 0
            fps_start   = time.time()

        # MediaPipe
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_img)

        detected = False
        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            draw_landmarks(frame, landmarks, w, h)

            row = []
            for lm in landmarks:
                row.extend([lm.x, lm.y, lm.z])

            features   = np.array(row).reshape(1, -1)
            probs      = model.predict_proba(features)[0]
            pred_idx   = np.argmax(probs)
            pred_label = classes[pred_idx]
            pred_conf  = probs[pred_idx]

            vote_buffer.append(pred_label)
            smoothed = Counter(vote_buffer).most_common(1)[0][0]

            current_letter = smoothed
            confidence_val = pred_conf
            detected       = True

            if pred_conf >= MIN_CONFIDENCE:
                if smoothed == stable_letter:
                    elapsed  = time.time() - stable_start
                    progress = min(elapsed / STABILITY_TIME, 1.0)
                    if elapsed >= STABILITY_TIME:
                        sentence      += smoothed
                        stable_letter  = ""
                        stable_start   = None
                        progress       = 0.0
                        vote_buffer.clear()
                else:
                    stable_letter = smoothed
                    stable_start  = time.time()
                    progress      = 0.0
            else:
                stable_letter = ""
                stable_start  = None
                progress      = 0.0
        else:
            current_letter = ""
            confidence_val = 0.0
            stable_letter  = ""
            stable_start   = None
            progress       = 0.0
            vote_buffer.clear()

        # Build canvas
        full_w = w + PANEL_WIDTH
        canvas = np.zeros((h, full_w, 3), dtype=np.uint8)
        canvas[:, :w] = frame
        draw_panel(canvas, w, h, detected)

        # FPS on camera feed
        cv2.putText(canvas, f"FPS: {fps}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, GREEN, 2)

        cv2.imshow("Sign Language to Text", canvas)
        cv2.setWindowProperty("Sign Language to Text",
                              cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == 32:
            sentence += " "
        elif key == 8:
            sentence = sentence[:-1]

cap.release()
cv2.destroyAllWindows()
print("Closed.")