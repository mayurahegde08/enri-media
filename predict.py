import cv2
import mediapipe as mp
import numpy as np
import joblib

model = joblib.load("sign_model.pkl")
encoder = joblib.load("encoder.pkl")

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            features = []

            wrist_x = hand.landmark[0].x
            wrist_y = hand.landmark[0].y

            for lm in hand.landmark:

                features.extend([
                    lm.x - wrist_x,
                    lm.y - wrist_y,
                    lm.z
                ])

            prediction = model.predict(
                np.array(features).reshape(1, -1)
            )

            sign = encoder.inverse_transform(
                prediction
            )[0]

            cv2.putText(
                frame,
                f"Sign: {sign}",
                (20,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()