import argparse
import csv
import logging
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from gaze_core import get_gaze_measurements, get_head_pose


def load_optional_profile(calibration_path, pose_path):
    calibration_path = Path(calibration_path) if calibration_path else None
    pose_path = Path(pose_path) if pose_path else None
    if calibration_path is None or pose_path is None:
        return None, None

    calibration = np.load(calibration_path, allow_pickle=False)
    coefficients = None
    if calibration.shape[1] >= 4:
        targets = calibration[:, 0:2]
        measurements = calibration[:, 2:4]
        features = np.column_stack((np.ones(len(measurements)), measurements))
        coefficients, _, rank, _ = np.linalg.lstsq(features, targets, rcond=None)
        if rank < 3:
            coefficients = None

    import json
    with open(pose_path, "r", encoding="utf-8") as profile_file:
        pose_profile = json.load(profile_file)
    return coefficients, pose_profile


def main():
    parser = argparse.ArgumentParser(description="Replay Eye-Controlled XO gaze tracking")
    parser.add_argument("--video", required=True, help="Recorded mp4/avi file")
    parser.add_argument("--calibration", help="Optional personal calibration npy")
    parser.add_argument("--pose", help="Optional personal pose json")
    parser.add_argument("--csv", help="Optional per-frame debug CSV")
    parser.add_argument("--model", default="face_landmarker.task")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    logger = logging.getLogger("gaze_replay")

    coefficients, pose_profile = load_optional_profile(args.calibration, args.pose)
    if coefficients is None:
        logger.warning("No usable calibration profile supplied; replay will show landmarks only.")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        logger.error("Could not open replay video: %s", args.video)
        return 1

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
    )

    csv_file = None
    csv_writer = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame", "timestamp_ms", "face_detected", "eye_x", "eye_y",
            "yaw", "pitch", "roll", "predicted_x", "predicted_y"
        ])

    frame_index = 0
    timestamp_ms = 0

    try:
        with FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(timestamp_ms + 1, int(frame_index * 33.333))
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                eye_x = eye_y = yaw = pitch = roll = None
                predicted_x = predicted_y = None
                face_detected = bool(result.face_landmarks)

                if face_detected:
                    face = result.face_landmarks[0]
                    measurements = get_gaze_measurements(face, width, height)
                    pose = get_head_pose(face, width, height)
                    if measurements is not None:
                        eye_x, eye_y = measurements
                        if coefficients is not None:
                            feature = np.array([1.0, eye_x, eye_y])
                            prediction = feature @ coefficients
                            predicted_x = np.clip(prediction[0] * width, 0, width - 1)
                            predicted_y = np.clip(prediction[1] * height, 0, height - 1)
                            cv2.circle(frame, (int(predicted_x), int(predicted_y)), 10, (0, 140, 230), 3)
                    if pose is not None:
                        yaw, pitch, roll = pose

                    for iris_indices in ([469,470,471,472], [474,475,476,477]):
                        points = [(int(face[index].x * width), int(face[index].y * height)) for index in iris_indices]
                        center = np.mean(points, axis=0).astype(int)
                        cv2.circle(frame, tuple(center), 5, (40, 255, 80), -1)

                if csv_writer is not None:
                    csv_writer.writerow([
                        frame_index,
                        timestamp_ms,
                        int(face_detected),
                        "" if eye_x is None else f"{eye_x:.6f}",
                        "" if eye_y is None else f"{eye_y:.6f}",
                        "" if yaw is None else f"{yaw:.3f}",
                        "" if pitch is None else f"{pitch:.3f}",
                        "" if roll is None else f"{roll:.3f}",
                        "" if predicted_x is None else f"{predicted_x:.1f}",
                        "" if predicted_y is None else f"{predicted_y:.1f}",
                    ])

                cv2.putText(frame, f"Frame {frame_index}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("Eye-Controlled XO Replay", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                frame_index += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if csv_file is not None:
            csv_file.close()

    logger.info("Replay complete: %d frames", frame_index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
