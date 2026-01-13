import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load face detector and emotion model
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
emotion_model = load_model("emotions_model.hdf5", compile=False)

# Emotion labels
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]                 # crop face
        roi_gray = cv2.resize(roi_gray, (64, 64))     # resize to 64×64
        roi_gray = roi_gray.astype('float32') / 255.0 # normalize
        roi_gray = np.reshape(roi_gray, (1, 64, 64, 1))  # add batch+channel

        # Predict emotion
        prediction = emotion_model.predict(roi_gray)
        maxindex = int(np.argmax(prediction))
        emotion = emotions[maxindex]

        # Draw box and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

