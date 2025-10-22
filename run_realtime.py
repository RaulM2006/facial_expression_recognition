import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('models/emoji_model.h5')

class_labels = ['angry', 'fear', 'happy', 'neutral', 'sad', 'surprised']

emoji_images = {label : cv2.imread(f'assets/emojis/{label}.png', cv2.IMREAD_UNCHANGED) for label in class_labels}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        print("No frame captured")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48, 48))
        roi = roi.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=(0, -1))

        prediction = model.predict(roi, verbose=0)
        label_index = np.argmax(prediction)
        label = class_labels[label_index]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # show emoji next to face if available
        emoji = emoji_images.get(label)
        if emoji is not None:
            emoji_resized = cv2.resize(emoji, (100, 100))
            ex, ey = x + w + 10, y
            eh, ew = emoji_resized.shape[:2]
            frame[ey:ey+eh, ex:ex+ew] = emoji_resized[:, :, :3]

    cv2.imshow('Emoji App', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()