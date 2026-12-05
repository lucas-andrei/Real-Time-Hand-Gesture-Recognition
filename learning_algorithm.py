from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
encoder=LabelEncoder()
X=pd.read_csv("X.csv")
Y=np.load("Y.npy", allow_pickle=True)
Y=encoder.fit_transform(Y)
X_train, X_test, Y_train, Y_test=train_test_split(X, Y, test_size=0.2, random_state=42)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, Y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(Y_test, predictions)
print(f"Accuracy: {accuracy}")
cm=confusion_matrix(Y_test, predictions)
print(f"Confusion Matrix:\n{cm}")
print(encoder.classes_)
joblib.dump(model, "hand_gesture_model.pkl")
joblib.dump(encoder, "label_encoder.pkl")