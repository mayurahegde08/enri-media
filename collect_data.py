import cv2
import mediapipe as mp
import csv
import os

label = input("Enter Sign Label: ")

file_exists = os.path.isfile("dataset.csv")

f = open("dataset.csv", "a", newline="")
writer = csv.writer(f)

if not file_exists:
    header = []
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")
    writer.writerow(header)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

cap = cv2.VideoCapture(0)

count = 0

while True:

    success, frame = cap.read()

    if not success:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            wrist_x = hand.landmark[0].x
            wrist_y = hand.landmark[0].y

            row = []

            for lm in hand.landmark:

                row.extend([
                    lm.x - wrist_x,
                    lm.y - wrist_y,
                    lm.z
                ])

            row.append(label)

            writer.writerow(row)

            count += 1

            cv2.putText(
                frame,
                f"Samples: {count}",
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

    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

f.close()
cap.release()
cv2.destroyAllWindows()