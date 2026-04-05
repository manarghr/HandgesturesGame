import cv2
import numpy as np
import tensorflow as tf
import random
import time

model = tf.keras.models.load_model("models/rps_robust_model.h5")
CLASSES = ["paper", "rock", "scissors"]

# Load gesture images
GESTURES = {}
for g in CLASSES:
    img = cv2.imread(f"{g}.png", cv2.IMREAD_UNCHANGED)
    GESTURES[g] = cv2.resize(img, (160, 160))

def overlay_png(frame, img, cx, cy):
    ih, iw = img.shape[:2]
    x1, y1 = cx - iw//2, cy - ih//2
    x2, y2 = x1 + iw, y1 + ih
    x1c = max(x1, 0); y1c = max(y1, 0)
    x2c = min(x2, frame.shape[1]); y2c = min(y2, frame.shape[0])
    ix1 = x1c - x1; iy1 = y1c - y1
    ix2 = ix1 + (x2c - x1c); iy2 = iy1 + (y2c - y1c)
    if ix2 <= ix1 or iy2 <= iy1:
        return
    roi = frame[y1c:y2c, x1c:x2c]
    src = img[iy1:iy2, ix1:ix2]
    if img.shape[2] == 4:
        alpha = src[:,:,3:4] / 255.0
        rgb   = src[:,:,:3]
        roi[:] = (rgb * alpha + roi * (1 - alpha)).astype(np.uint8)
    else:
        roi[:] = src

def get_winner(player, computer):
    if player == computer:
        return "TIE!", (255, 220, 0)
    wins = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
    if wins[player] == computer:
        return "YOU WIN!", (0, 220, 80)
    return "AI WINS!", (60, 60, 255)

PLAYS_PER_ROUND = 5

# Per-round state
player_score = 0
computer_score = 0
plays_this_round = 0

# Overall round record
player_rounds = 0
ai_rounds = 0
round_number = 1

result_text = ""
result_color = (255, 255, 255)
computer_choice = ""
player_gesture = ""
show_result_until = 0
prediction_history = []

# States: "playing", "round_end"
state = "playing"
round_end_message = ""
round_end_color = (255, 255, 255)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cv2.namedWindow("Rock Paper Scissors AI", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Rock Paper Scissors AI", 1280, 720)
print("Press SPACE to play, Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    mid = w // 2

    # ── ROUND END SCREEN ──────────────────────────────────────────────────────
    if state == "round_end":
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Round result
        txt_size = cv2.getTextSize(round_end_message, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)[0]
        cv2.putText(frame, round_end_message,
                    ((w - txt_size[0]) // 2, h // 2 - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, round_end_color, 4)

        # Round record
        record = f"Rounds  You {player_rounds} - {ai_rounds} AI"
        rs = cv2.getTextSize(record, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        cv2.putText(frame, record,
                    ((w - rs[0]) // 2, h // 2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

        # Play again prompt
        prompt = f"SPACE = Play Round {round_number}    Q = Quit"
        ps = cv2.getTextSize(prompt, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0]
        cv2.putText(frame, prompt,
                    ((w - ps[0]) // 2, h // 2 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 220, 0), 2)

        cv2.imshow("Rock Paper Scissors AI", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            # Reset for next round
            player_score = 0
            computer_score = 0
            plays_this_round = 0
            result_text = ""
            computer_choice = ""
            show_result_until = 0
            prediction_history = []
            state = "playing"
        continue

    # ── PLAYING SCREEN ────────────────────────────────────────────────────────

    # Tint AI side
    overlay = frame.copy()
    cv2.rectangle(overlay, (mid, 0), (w, h), (25, 12, 12), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.line(frame, (mid, 0), (mid, h), (100, 100, 100), 2)
    cv2.putText(frame, "YOU", (mid//2-35, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 80), 2)
    cv2.putText(frame, "AI", (mid+mid//2-25, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60, 120, 255), 2)

    # Round + play counter (top center)
    round_info = f"Round {round_number}   Play {plays_this_round}/{PLAYS_PER_ROUND}"
    ri_size = cv2.getTextSize(round_info, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
    cv2.putText(frame, round_info,
                ((w - ri_size[0]) // 2, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

    # ROI
    roi_size = min(mid-60, h-320)
    roi_x = mid//2 - roi_size//2
    roi_y = 65
    cv2.rectangle(frame, (roi_x, roi_y),
                  (roi_x+roi_size, roi_y+roi_size), (0,220,80), 2)

    # Predict
    roi = frame[roi_y:roi_y+roi_size, roi_x:roi_x+roi_size].copy()
    proc = cv2.resize(roi, (64,64))
    proc = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
    proc = proc.astype("float32") / 255.0
    proc = np.expand_dims(proc, axis=0)
    raw_prediction = model.predict(proc, verbose=0)[0]

    prediction_history.append(raw_prediction)
    if len(prediction_history) > 15:
        prediction_history.pop(0)
    prediction = np.mean(prediction_history, axis=0)

    player_gesture = CLASSES[np.argmax(prediction)]

    # Probability bars
    bar_y = roi_y + roi_size + 15
    for i, cls in enumerate(CLASSES):
        prob = float(prediction[i])
        bar_w = int(prob * roi_size)
        is_top = (i == np.argmax(prediction))
        cv2.rectangle(frame,
                      (roi_x, bar_y+i*28),
                      (roi_x+bar_w, bar_y+i*28+18),
                      (0,220,80) if is_top else (70,70,70), -1)
        cv2.putText(frame, f"{cls}: {prob:.0%}",
                    (roi_x, bar_y+i*28+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255,255,255) if is_top else (150,150,150), 1)

    # AI side
    cpu_cx = mid + mid//2
    cpu_cy = h//2 - 10

    if time.time() < show_result_until and computer_choice:
        overlay_png(frame, GESTURES[computer_choice], cpu_cx, cpu_cy)
        cv2.putText(frame, computer_choice.upper(),
                    (cpu_cx-65, cpu_cy+120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60,120,255), 2)
    else:
        cv2.putText(frame, "?", (cpu_cx-35, cpu_cy+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.5, (80,80,110), 4)
        cv2.putText(frame, "press SPACE", (cpu_cx-80, cpu_cy+100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,100,130), 1)

    # Score bar
    table_h = 70
    cv2.rectangle(frame, (0,h-table_h), (w,h), (20,20,20), -1)
    cv2.line(frame, (0,h-table_h), (w,h-table_h), (80,80,80), 1)
    col_w = w // 3

    cv2.putText(frame, "PLAYER",
                (col_w//2-50, h-table_h+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150,150,150), 1)
    cv2.putText(frame, str(player_score),
                (col_w//2-15, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,220,80), 2)

    if time.time() < show_result_until:
        txt_size = cv2.getTextSize(result_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        tx = col_w + (col_w-txt_size[0])//2
        cv2.putText(frame, result_text, (tx, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, result_color, 2)
    else:
        cv2.putText(frame, "VS",
                    (col_w+col_w//2-22, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (150,150,150), 2)

    cv2.putText(frame, "AI",
                (col_w*2+col_w//2-15, h-table_h+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150,150,150), 1)
    cv2.putText(frame, str(computer_score),
                (col_w*2+col_w//2-15, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (60,120,255), 2)

    cv2.imshow("Rock Paper Scissors AI", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        computer_choice = random.choice(CLASSES)
        result_text, result_color = get_winner(player_gesture, computer_choice)
        show_result_until = time.time() + 3
        plays_this_round += 1

        if "YOU WIN" in result_text:
            player_score += 1
        elif "AI WINS" in result_text:
            computer_score += 1

        # Check if round is over
        if plays_this_round >= PLAYS_PER_ROUND:
            if player_score > computer_score:
                round_end_message = "YOU WIN THE ROUND!"
                round_end_color = (0, 220, 80)
                player_rounds += 1
            elif computer_score > player_score:
                round_end_message = "AI WINS THE ROUND!"
                round_end_color = (60, 60, 255)
                ai_rounds += 1
            else:
                round_end_message = "ROUND TIE!"
                round_end_color = (255, 220, 0)
            round_number += 1
            # Small delay so the last result is visible before switching
            time.sleep(2)
            state = "round_end"

cap.release()
cv2.destroyAllWindows()
