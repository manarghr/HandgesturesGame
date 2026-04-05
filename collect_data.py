import cv2
import os

CLASSES = ["paper", "rock", "scissors"]
SAVE_PATH = "dataset/my_data"
IMAGES_PER_CLASS = 200

for cls in CLASSES:
    os.makedirs(os.path.join(SAVE_PATH, cls), exist_ok=True)

cap = cv2.VideoCapture(0)

for cls in CLASSES:
    count = 0
    print(f"\nReady for: {cls.upper()} — press SPACE to capture, Q to quit")

    while count < IMAGES_PER_CLASS:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        roi_size = 280
        roi_x = w // 2 - roi_size // 2
        roi_y = h // 2 - roi_size // 2
        roi = frame[roi_y:roi_y+roi_size, roi_x:roi_x+roi_size]

        # Draw ROI box
        cv2.rectangle(frame, (roi_x, roi_y),
                      (roi_x+roi_size, roi_y+roi_size), (0,255,0), 3)

        # Info on screen
        cv2.putText(frame, f"Gesture: {cls.upper()}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 255), 2)
        cv2.putText(frame, f"Captured: {count}/{IMAGES_PER_CLASS}",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)
        cv2.putText(frame, "SPACE = capture   Q = quit",
                    (10, h-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (150, 150, 150), 1)

        # Flash green when captured
        cv2.imshow("Collecting Data", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()
        elif key == ord(' '):
            img_path = os.path.join(SAVE_PATH, cls, f"{count:04d}.jpg")
            cv2.imwrite(img_path, roi)
            count += 1
            print(f"  Captured {count}/{IMAGES_PER_CLASS}")

            # Flash the screen green briefly
            flash = frame.copy()
            cv2.rectangle(flash, (roi_x, roi_y),
                          (roi_x+roi_size, roi_y+roi_size), (0,255,0), -1)
            cv2.addWeighted(flash, 0.3, frame, 0.7, 0, frame)
            cv2.imshow("Collecting Data", frame)
            cv2.waitKey(100)

    print(f"Done with {cls}! Moving to next gesture...")
    cv2.waitKey(1000)

cap.release()
cv2.destroyAllWindows()
print("\nAll 600 images collected! Now retrain.")