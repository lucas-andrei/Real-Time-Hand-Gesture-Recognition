import pandas as pd
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker
import numpy as np
base_option=python.BaseOptions(model_asset_path="hand_landmarker.task")
options=vision.HandLandmarkerOptions(base_options=base_option, num_hands=1, running_mode=vision.RunningMode.IMAGE)
detector=vision.HandLandmarker.create_from_options(options)
gesturi=('fist', 'one', 'two', 'three', 'four', 'five', 'cool', 'ciocu mic', 'expand', 'like' , 'pinky', 'rock', 'spiderman')
for i in os.listdir("C:\\Users\\hancl\\OneDrive\\Desktop\\proiect1\\HG14\\HG14-Hand Gesture"):
    nume_fisier=gesturi[int(i[-1])]+".csv"
    columns=[f'lm.{coord}_{i}' for i in range(21) for coord in ['x', 'y']]
    rows=[]
    for j in os.listdir(os.path.join("C:\\Users\\hancl\\OneDrive\\Desktop\\proiect1\\HG14\\HG14-Hand Gesture", i)):
        img=cv2.imread(os.path.join("C:\\Users\\hancl\\OneDrive\\Desktop\\proiect1\\HG14\\HG14-Hand Gesture", i, j))
        img=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_Image=mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
        results=detector.detect(mp_Image)
        if not results.hand_landmarks:
            continue
        wrist_x=results.hand_landmarks[0][0].x
        wrist_y=results.hand_landmarks[0][0].y
        index_base=results.hand_landmarks[0][9]
        ax=index_base.x-wrist_x
        ay=index_base.y-wrist_y
        magnitude=np.sqrt(ax**2 + ay**2)
        ax= ax/magnitude
        ay= ay/magnitude
        bx= ay
        by= -ax
        row=[]
        for lm in results.hand_landmarks[0]:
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
        rows.append(row)
    df=pd.DataFrame(rows, columns=columns)
    df.to_csv(nume_fisier, index=False)
        