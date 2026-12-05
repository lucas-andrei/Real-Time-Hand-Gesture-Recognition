import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker
import joblib
model=joblib.load("hand_gesture_model.pkl")
encoder=joblib.load("label_encoder.pkl")
import numpy as np

def deseneaza_mana(frame, hand_landmarks):
    conexiuni = [
        (0,1),(1,2),(2,3),(3,4),           # police
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),      # mijlociu
        (0,13),(13,14),(14,15),(15,16),    # inelar
        (0,17),(17,18),(18,19),(19,20),    # mic
        (5,9),(9,13),(13,17)               # palma
    ]
    for lm in hand_landmarks:
        h, w, _ = frame.shape
        cx = int(lm.x * w)
        cy = int(lm.y * h)
        cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
    for start, end in conexiuni:
        x1=int(hand_landmarks[start].x * w)
        y1=int(hand_landmarks[start].y * h)
        x2=int(hand_landmarks[end].x * w)
        y2=int(hand_landmarks[end].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
    return frame

base_options=python.BaseOptions(model_asset_path="hand_landmarker.task")
options=vision.HandLandmarkerOptions(base_options=base_options, num_hands=1, running_mode=vision.RunningMode.IMAGE)
cam=cv2.VideoCapture(0)
detector=vision.HandLandmarker.create_from_options(options)
timestamp=0
while True:
    imagine=cam.read()[1]
    rgb=cv2.cvtColor(imagine, cv2.COLOR_BGR2RGB)
    mp_Image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results=detector.detect(mp_Image)
    timestamp+=1
    for hand_landmarks in results.hand_landmarks:
        deseneaza_mana(imagine, hand_landmarks)
    if results.hand_landmarks:
        landmarks=results.hand_landmarks[0]
        wrist_x=landmarks[0].x
        wrist_y=landmarks[0].y
        index_base=landmarks[9]
        ax=index_base.x-wrist_x
        ay=index_base.y-wrist_y
        magnitude=np.sqrt(ax**2 + ay**2)
        ax= ax/magnitude
        ay= ay/magnitude
        bx= ay
        by= -ax
        row=[]
        for lm in landmarks:
            x=lm.x-wrist_x
            y=lm.y-wrist_y
            new_x=x*ax+y*ay
            new_x=new_x/magnitude
            new_y=x*bx+y*by
            new_y=new_y/magnitude
            if results.handedness[0][0].category_name == "Left":
                new_x = -new_x
            lm.x=new_x
            lm.y=new_y
            row.extend([lm.x, lm.y])
        prediction=model.predict([row])
        gesture=encoder.inverse_transform(prediction)[0]
        cv2.putText(imagine, gesture, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
    cv2.imshow("imagine", imagine)
    if cv2.waitKey(1)&0xFF==ord('q'):
        break
cam.release()
cv2.destroyAllWindows()