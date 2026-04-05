import cv2
import numpy as np

def create_rock(size=200):
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size//2, size//2 + 20
    color = (255, 180, 50, 255)  # blue-ish solid
    # Main fist body
    cv2.ellipse(img, (cx, cy), (65, 58), 0, 0, 360, color, -1)
    # 4 finger tops
    for fx in [cx-30, cx-10, cx+10, cx+30]:
        cv2.ellipse(img, (fx, cy-45), (16, 22), 0, 180, 360, color, -1)
    # Thumb
    cv2.ellipse(img, (cx-68, cy+10), (20, 14), -20, 0, 360, color, -1)
    return img

def create_paper(size=200):
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size//2 + 10, size//2 + 30
    color = (255, 180, 50, 255)
    # Palm
    cv2.ellipse(img, (cx, cy), (52, 45), 0, 0, 360, color, -1)
    # 4 fingers
    for fx in [cx-36, cx-12, cx+12, cx+36]:
        cv2.ellipse(img, (fx, cy-55), (15, 40), 0, 0, 360, color, -1)
    # Thumb
    cv2.ellipse(img, (cx-65, cy-5), (22, 14), -30, 0, 360, color, -1)
    return img

def create_scissors(size=200):
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size//2, size//2 + 25
    color = (255, 180, 50, 255)
    # Palm
    cv2.ellipse(img, (cx, cy), (48, 40), 0, 0, 360, color, -1)
    # 2 folded fingers
    for fx in [cx+18, cx+36]:
        cv2.ellipse(img, (fx, cy-10), (12, 10), 0, 0, 360, color, -1)
    # Index finger angled left
    pts1 = np.array([[cx-5,cy-5],[cx-30,cy-80],[cx-12,cy-85],[cx+10,cy-5]], np.int32)
    cv2.fillPoly(img, [pts1], color)
    # Middle finger angled right
    pts2 = np.array([[cx+8,cy-5],[cx+22,cy-78],[cx+40,cy-75],[cx+25,cy-5]], np.int32)
    cv2.fillPoly(img, [pts2], color)
    # Thumb
    cv2.ellipse(img, (cx-58, cy+15), (18, 12), 20, 0, 360, color, -1)
    return img

# Save as PNG with transparency
cv2.imwrite("rock.png",    create_rock())
cv2.imwrite("paper.png",   create_paper())
cv2.imwrite("scissors.png",create_scissors())
print("Gesture images created!")