"""Optional MediaPipe Tasks pose and face detector with graceful fallback."""

from __future__ import annotations

import os
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("FASHION_DEMO_MODEL_DIR", PROJECT_ROOT / "models"))
POSE_MODEL = MODEL_DIR / "pose_landmarker_lite.task"
FACE_MODEL = MODEL_DIR / "blaze_face_short_range.tflite"

# MediaPipe BlazePose landmark indices used by the curriculum parser.
KEYPOINT_INDEX = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}


def _fallback_result(reason: str | None = None) -> dict[str, Any]:
    return {
        "pose_available": False,
        "face_available": False,
        "keypoints": {},
        "face_boxes": [],
        "face_scores": [],
        "backend": "mediapipe tasks (pose_landmarker_lite + blaze_face_short_range)",
        "error": reason,
    }


class PoseFaceEstimator:
    """Wrap MediaPipe Tasks; if anything is missing, return an empty result."""

    def __init__(self, model_dir: Path | str | None = None):
        self._lock = threading.Lock()
        self._pose = None
        self._face = None
        self._mp = None
        self._error: str | None = None
        self._face_error: str | None = None
        self._model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self._init()

    def _init(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
        except Exception as exc:  # pragma: no cover - optional dependency
            self._error = f"mediapipe import failed: {exc}"
            return

        pose_path = self._model_dir / POSE_MODEL.name
        face_path = self._model_dir / FACE_MODEL.name
        try:
            if not pose_path.exists():
                raise FileNotFoundError(f"missing pose model: {pose_path}")
            pose_options = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(pose_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.3,
                min_pose_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
            self._pose = vision.PoseLandmarker.create_from_options(pose_options)
            self._mp = mp
        except Exception as exc:  # pragma: no cover - model/runtime dependent
            self._error = f"pose landmarker unavailable: {exc}"
            self._pose = None
            return

        try:
            if not face_path.exists():
                raise FileNotFoundError(f"missing face model: {face_path}")
            face_options = vision.FaceDetectorOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(face_path)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=0.3,
                min_suppression_threshold=0.3,
            )
            self._face = vision.FaceDetector.create_from_options(face_options)
        except Exception as exc:  # pragma: no cover - optional face model
            self._face_error = f"face detector unavailable: {exc}"
            self._face = None

    def detect(self, rgb_image: np.ndarray) -> dict[str, Any]:
        """Return pixel-space pose landmarks and face boxes for an RGB array."""
        if self._pose is None or self._mp is None:
            return _fallback_result(self._error or "pose landmarker unavailable")

        height, width = rgb_image.shape[:2]
        result = _fallback_result(self._error)
        try:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_image)
            )
            with self._lock:
                pose_result = self._pose.detect(mp_image)
                face_result = self._face.detect(mp_image) if self._face is not None else None
        except Exception as exc:  # pragma: no cover - runtime dependent
            result["error"] = f"mediapipe detection failed: {exc}"
            return result

        keypoints: dict[str, dict[str, float]] = {}
        pose_landmarks = getattr(pose_result, "pose_landmarks", None) or []
        if pose_landmarks:
            landmarks = pose_landmarks[0]
            for index, name in KEYPOINT_INDEX.items():
                if index >= len(landmarks):
                    continue
                landmark = landmarks[index]
                keypoints[name] = {
                    "x": round(float(landmark.x) * width, 2),
                    "y": round(float(landmark.y) * height, 2),
                    "z": round(float(landmark.z), 4),
                    "visibility": round(float(getattr(landmark, "visibility", 0.0) or 0.0), 4),
                    "presence": round(float(getattr(landmark, "presence", 0.0) or 0.0), 4),
                }

        face_boxes: list[list[float]] = []
        face_scores: list[float] = []
        detections = getattr(face_result, "detections", None) or []
        for detection in detections:
            box = getattr(detection, "bounding_box", None)
            if box is None:
                continue
            x0 = max(0.0, float(box.origin_x))
            y0 = max(0.0, float(box.origin_y))
            x1 = min(float(width), float(box.origin_x + box.width))
            y1 = min(float(height), float(box.origin_y + box.height))
            if x1 <= x0 or y1 <= y0:
                continue
            face_boxes.append([round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)])
            categories = getattr(detection, "categories", None) or []
            score = float(categories[0].score) if categories else 0.0
            face_scores.append(round(score, 4))

        result.update(
            {
                "pose_available": bool(keypoints),
                "face_available": bool(face_boxes),
                "keypoints": keypoints,
                "face_boxes": face_boxes,
                "face_scores": face_scores,
                "error": self._error,
                "face_error": self._face_error,
            }
        )
        return result


_ESTIMATOR: PoseFaceEstimator | None = None
_ESTIMATOR_LOCK = threading.Lock()


def get_pose_estimator() -> PoseFaceEstimator:
    """Create the MediaPipe wrapper once per process."""
    global _ESTIMATOR
    if _ESTIMATOR is None:
        with _ESTIMATOR_LOCK:
            if _ESTIMATOR is None:
                _ESTIMATOR = PoseFaceEstimator()
                if _ESTIMATOR._error:
                    warnings.warn(
                        f"Pose/face model unavailable; geometric fallback will be used: {_ESTIMATOR._error}"
                    )
    return _ESTIMATOR


def detect_pose_and_face(rgb_image: np.ndarray) -> dict[str, Any]:
    """Public helper: run MediaPipe pose + face detection."""
    return get_pose_estimator().detect(rgb_image)
