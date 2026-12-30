import mediapipe as mp
import cv2
import numpy as np
from PIL import ImageFont, ImageDraw, Image
import time
FONT_FILE = "times.ttf"
def load_font(font_file, font_size):
    try:
       return ImageFont.truetype(font_file, font_size)
    except OSError:
        print(f"Font file '{FONT_FILE}' not found. Using default font.")
        return ImageFont.load_default()
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)  
names = ["Thumb", "Index Finger", "Middle Finger", "Ring Finger", "pinky"]
def fingers_up(lm, label):
    up = []
    if label == "Right":
        up.append(lm[4].x < lm[3].x)
    else:
            up.append(lm[4].x > lm[3].x)
    for tip, joint in zip([8, 12, 16, 20], [6, 10, 14, 18]):
            up.append(lm[tip].y < lm[joint].y)
    return up
def draw_texts(frame, items):
     pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
     pen = ImageDraw.Draw(pil_img)
     for text, position, font, color in items:
         pen.text(position, text, font=font, fill=color)
     return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
big_font = load_font(FONT_FILE, 40)
small_font = load_font(FONT_FILE, 20)
prev_time = time.time()
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    texts = []
    total = 0
    row = 60
    if result.multi_hand_landmarks:
         for hand, info in zip(result.multi_hand_landmarks, result.multi_handedness):
               mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
               label = info.classification[0].label
               up = fingers_up(hand.landmark, label)
               total += sum(up)
               texts.append((f"Total fingers up: {total}", (10, row), small_font, (0, 255, 0)))
               row += 39
               for name, is_up in zip(names, up):
                state = "Up" if is_up else "Down"
                color = (0, 255, 0) if is_up else (0, 0, 255)
                texts.append((f"{name}: {state}", (10, row), small_font, (0, 225, 0)))
                row += 30
    row += 10
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    texts.append((f"FPS: {int(fps)}", (10, row), small_font, (0, 255, 0)))    
    frame = draw_texts(frame, texts)
    cv2.imshow("Hand Tracking V2", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()