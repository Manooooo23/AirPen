import cv2
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles
import numpy as np
import math


def is_fist(hand_landmarks):
    tips = [8,12,16,20]
    pips = [6,10,14,18]
    closed = sum(1 for tip, pip in zip(tips, pips) if hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y)
    return closed >= 3

def run_hand_tracking():

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5

    ) as hands:
        
        points = []
        canvas = None

        while cam.isOpened():
            success, frame = cam.read()
            if not success:
                print("Empty Frame")
                continue

            if canvas is None:
                canvas = np.zeros_like(frame)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=hand_landmarks,
                        connections=mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec= mp_drawing_styles.get_default_hand_landmarks_style(),
                        connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    h, w, _ = frame.shape
                    index_tip = hand_landmarks.landmark[8]
                    wrist = hand_landmarks.landmark[0]
                    middle_tip = hand_landmarks.landmark[12]
                    dist_pixels = math.sqrt((wrist.x - middle_tip.x)**2 + (wrist.y - middle_tip.y)**2) * w
                    ix = int(index_tip.x * w)
                    iy = int(index_tip.y * h)

                    points.append((ix,iy))
                    fist = is_fist(hand_landmarks)
                    if not(fist):
                        if len(points) >= 2:
                            cv2.line(canvas, points[-2], points[-1], (0,255,0), max(1, int(dist_pixels / 25)), cv2.LINE_AA)
                    else:
                        cv2.circle(canvas, (ix,iy),50,(0,0,0),-1)
                        points.clear()

                    

            # Superposer le canvas sur la frame
            mask = canvas > 0
            frame[mask] = canvas[mask]

            cv2.imshow(" Hand Tracking ", cv2.flip(frame,1))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            
        cam.release()


if __name__ == "__main__":
    run_hand_tracking()
        