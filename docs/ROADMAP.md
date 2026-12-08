# Roadmap

Release 0.1 delivers the first complete workflow: projects → upload & trim two videos → select the
dancer → real MediaPipe (CPU) pose analysis → movement alignment → 2D comparison with
coverage-gated, confidence-rated findings → synchronized Comparison Studio → everything persisted.

Planned next (contracts and storage formats already anticipate them; see docs/ARCHITECTURE.md):

1. **Webcam recording / Practice Studio** — record a take while the reference section plays (with
   countdown, mirrored preview, speed control). Recording metadata then gives a timing baseline even
   without audio.
2. **Hardware acceleration** — validate MediaPipe's GPU delegate on macOS, Core ML for ONNX models,
   MPS for PyTorch models; per-model device selection with CPU fallback (the registry already only
   uses devices that pass a real warm-up inference).
3. **Depth-aware (3D) analysis and 3D viewer** — use MediaPipe's estimated 3D world landmarks for
   forward/backward movement, torso rotation, chest extension/contraction proxies, isolations and
   body rolls (methods specified in docs/ANALYSIS_METHODS.md), clearly labelled as estimates.
4. **Group footage** — SAM 2 dancer segmentation with propagation and corrections, RTMPose top-down
   pose on SAM 2 / detector boxes, multi-person identity tracking.
5. **Beats and counts** — beat tracking to label findings by count and phrase.
6. **Progress history** — trends across repeated takes of the same section.
7. **SAM 3D Body** — optional mesh reconstruction on NVIDIA GPUs (adapter design in docs/MODELS.md).
