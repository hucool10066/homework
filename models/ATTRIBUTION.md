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

## Fashionpedia garment detector (`fashionpedia_yolo11s.pt`)

- `fashionpedia_yolo11s.pt` is a YOLO11s model fine-tuned on the main apparel
  categories of the [Fashionpedia](https://fashionpedia.github.io/home/index.html)
  dataset (27 classes).
- The 1000-image held-out test split comes from the official Fashionpedia
  validation split; official test annotations are not public. The dataset
  annotations and ontology are licensed CC BY 4.0; images retain the licenses
  of their original sources (Flickr, Unsplash, Pexels, etc.).
- Training data for the model used the Hugging Face
  `detection-datasets/fashionpedia` parquet export; training code, metrics and
  preprocessing details are in `training/`.
- Held-out 1000-image test metrics from the current checkpoint: mAP50 0.581,
  mAP50-95 0.468. See `training/results/` for the full report.
- The model is built with Ultralytics YOLO11, which is distributed under the
  AGPL-3.0 license. The fine-tuned checkpoint is provided for this course demo;
  check the AGPL terms before redistributing or using it commercially.
