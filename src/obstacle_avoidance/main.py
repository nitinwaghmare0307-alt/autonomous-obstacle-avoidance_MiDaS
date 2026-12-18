
import cv2
import numpy as np
import torch
from collections import deque

device = torch.device("cpu")

print("Using device:", device)

model_type = "MiDaS_small"

midas = torch.hub.load(
    "intel-isl/MiDaS",
    model_type
)

midas.to(device)
midas.eval()

model_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

transform = model_transforms.small_transform

OBSTACLE_THRESHOLD = 0.65

HISTORY_SIZE = 3

decision_history = deque(maxlen=HISTORY_SIZE)

stable_decision = "STOP"

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Cannot open the camera!")

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame!")
            break

       
        frame = cv2.flip(frame, 1)

       
        img = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

      
        input_batch = transform(img).to(device)

        with torch.inference_mode():

            prediction = midas(input_batch)

            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False
            )

        depth_map = prediction.squeeze().cpu().numpy()

      
        depth_normalized = cv2.normalize(
            depth_map,
            None,
            0.0,
            1.0,
            cv2.NORM_MINMAX
        )

        height, width = depth_normalized.shape

        left = depth_normalized[:, :width // 3]

        center = depth_normalized[
            :, width // 3:2 * width // 3
        ]

        right = depth_normalized[:, 2 * width // 3:]

        left_depth = np.percentile(left, 75)

        center_depth = np.percentile(center, 75)

        right_depth = np.percentile(right, 75)

        left_blocked = (
            left_depth > OBSTACLE_THRESHOLD
        )

        center_blocked = (
            center_depth > OBSTACLE_THRESHOLD
        )

        right_blocked = (
            right_depth > OBSTACLE_THRESHOLD
        )

        left_status = (
            "LEFT BLOCKED" if left_blocked
            else "LEFT CLEAR"
        )

        center_status = (
            "CENTER BLOCKED" if center_blocked
            else "CENTER CLEAR"
        )

        right_status = (
            "RIGHT BLOCKED" if right_blocked
            else "RIGHT CLEAR"
        )


        if not center_blocked:

            decision = "FORWARD"

        elif left_blocked and right_blocked:

            decision = "STOP"

        elif left_blocked:

            decision = "TURN RIGHT"

        elif right_blocked:

            decision = "TURN LEFT"

        elif left_depth < right_depth:

            decision = "TURN LEFT"

        else:

            decision = "TURN RIGHT"


        if decision == "STOP":

            stable_decision = "STOP"

            decision_history.clear()

        else:

            decision_history.append(decision)

            if (
                len(decision_history) == HISTORY_SIZE
                and len(set(decision_history)) == 1
            ):

                stable_decision = decision

            else:

                

                stable_decision = "STOP"

   
        depth_visual = (
            depth_normalized * 255
        ).astype(np.uint8)

        depth_colored = cv2.applyColorMap(
            depth_visual,
            cv2.COLORMAP_INFERNO
        )


        cv2.line(
            depth_colored,
            (width // 3, 0),
            (width // 3, height),
            (0, 255, 0),
            1
        )

        cv2.line(
            depth_colored,
            (2 * width // 3, 0),
            (2 * width // 3, height),
            (0, 255, 0),
            1
        )

      

        cv2.putText(
            depth_colored,
            left_status,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        cv2.putText(
            depth_colored,
            center_status,
            (width // 3 + 5, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        cv2.putText(
            depth_colored,
            right_status,
            (2 * width // 3 + 5, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

      
        cv2.putText(
            depth_colored,
            "DECISION: " + stable_decision,
            (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        
        print(
            f"\rRAW: {decision:<12} | "
            f"STABLE: {stable_decision:<12} | "
            f"L: {left_depth:.2f} "
            f"C: {center_depth:.2f} "
            f"R: {right_depth:.2f}",
            end=""
        )

       
        cv2.imshow(
            "MiDaS - Obstacle Detection",
            depth_colored
        )

        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("\nCamera released.")
    print("MiDaS detection stopped.")
