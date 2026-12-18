"""Run real-time monocular depth analysis from a camera."""

import argparse
import sys

import cv2
import numpy as np
import torch

from obstacle_avoidance.decision import (
    DecisionStabilizer,
    calculate_region_scores,
    choose_decision,
    classify_regions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Camera-based obstacle analysis using MiDaS Small."
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device. 'auto' selects CUDA when available.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    if args.history_size < 1:
        parser.error("--history-size must be at least 1.")
    return args


def select_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but CUDA is not available in this PyTorch environment."
            )
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_depth_model(device: torch.device):
    print(f"Using device: {device}")
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    model.to(device)
    model.eval()

    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    return model, transforms.small_transform


def estimate_depth(model, transform, frame: np.ndarray, device: torch.device):
    """Return a normalized relative-depth map for one BGR camera frame."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(rgb).to(device)

    with torch.inference_mode():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        )

    depth_map = prediction.squeeze(0).squeeze(0).cpu().numpy()
    normalized = cv2.normalize(
        depth_map,
        None,
        0.0,
        1.0,
        cv2.NORM_MINMAX,
    )
    return normalized


def build_visualization(
    normalized_depth: np.ndarray,
    scores,
    blocked,
    stable_decision: str,
) -> np.ndarray:
    height, width = normalized_depth.shape
    depth_visual = (normalized_depth * 255).astype(np.uint8)
    display = cv2.applyColorMap(depth_visual, cv2.COLORMAP_INFERNO)

    cv2.line(display, (width // 3, 0), (width // 3, height), (0, 255, 0), 1)
    cv2.line(
        display,
        (2 * width // 3, 0),
        (2 * width // 3, height),
        (0, 255, 0),
        1,
    )

    labels = [
        ("LEFT BLOCKED" if blocked["left"] else "LEFT CLEAR", 10),
        (
            "CENTER BLOCKED" if blocked["center"] else "CENTER CLEAR",
            width // 3 + 5,
        ),
        (
            "RIGHT BLOCKED" if blocked["right"] else "RIGHT CLEAR",
            2 * width // 3 + 5,
        ),
    ]
    for label, x_position in labels:
        cv2.putText(
            display,
            label,
            (x_position, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    cv2.putText(
        display,
        f"DECISION: {stable_decision}",
        (10, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    return display


def run() -> int:
    args = parse_args()

    try:
        device = select_device(args.device)
        model, transform = load_depth_model(device)
    except Exception as exc:
        print(f"Model initialization failed: {exc}", file=sys.stderr)
        return 1

    stabilizer = DecisionStabilizer(args.history_size)
    camera = cv2.VideoCapture(args.camera_index)

    if not camera.isOpened():
        print(
            f"Unable to open camera index {args.camera_index}.",
            file=sys.stderr,
        )
        return 1

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Unable to read a camera frame.", file=sys.stderr)
                break

            # Preserve the horizontal orientation used during development.
            frame = cv2.flip(frame, 1)

            try:
                normalized_depth = estimate_depth(
                    model, transform, frame, device
                )
            except Exception as exc:
                print(f"Depth estimation failed: {exc}", file=sys.stderr)
                break

            scores = calculate_region_scores(normalized_depth)
            blocked = classify_regions(scores, args.threshold)
            raw_decision = choose_decision(scores, blocked)
            stable_decision = stabilizer.update(raw_decision)

            visualization = build_visualization(
                normalized_depth,
                scores,
                blocked,
                stable_decision,
            )

            print(
                f"\rRAW: {raw_decision:<12} | "
                f"STABLE: {stable_decision:<12} | "
                f"L: {scores.left:.2f} "
                f"C: {scores.center:.2f} "
                f"R: {scores.right:.2f}",
                end="",
                flush=True,
            )

            cv2.imshow("Obstacle Analysis", visualization)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nCamera released.")

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
