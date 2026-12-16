# Auxiliary model attribution

The following MediaPipe Task models are bundled so that the demo can run offline:

- `pose_landmarker_lite.task` — MediaPipe Pose Landmarker (Lite), downloaded from
  <https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task>
- `blaze_face_short_range.tflite` — MediaPipe BlazeFace short-range face detector, downloaded from
  <https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite>

Both upstream models are distributed under the Apache License 2.0. They are
used only for pose/face inference on-device; images are never sent to Google.
MediaPipe Tasks itself may send anonymous performance/utilization telemetry
(see the MediaPipe privacy notice). Use `--no-pose` to avoid loading the
MediaPipe runtime entirely.

Pose landmark indices and the general inference setup follow the official
MediaPipe Tasks Python examples:
<https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python>
<https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector/python>