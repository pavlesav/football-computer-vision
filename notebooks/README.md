# Notebooks

Interactive companions to the `src/` pipeline, used for labeling, visual QC and
rendering. They need the match videos and model weights, which are not in the
repository, so most cells are committed without outputs. The pipeline itself
runs from the command line (see the main [README](../README.md#running-it)).

| Notebook | What it is for |
|---|---|
| [detection_training.ipynb](detection_training.ipynb) | Fine-tuning YOLOv8m on the 971 hand-labeled frames (two classes, person and ball) and validating it on held-out matches. Metrics and curves are in [models/detection/](../models/detection/). |
| [01_team_classification.ipynb](01_team_classification.ipynb) | The original per-match team labeling widget (ResNet18 embeddings, PCA, KNN). Later superseded by unsupervised OSNet clustering in [src/team_cluster.py](../src/team_cluster.py); kept for reference. |
| [02_homography.ipynb](02_homography.ipynb) | Camera calibration inspection: PnLCalib projections, sanity gates, optical-flow carry-over and manual keypoint seeding for matches where the model rarely fires. |
| [03_event_detection.ipynb](03_event_detection.ipynb) | Visual QC of the ball track and the detected events on one half, read from the persisted game state. |
| [04_demo_video.ipynb](04_demo_video.ipynb) | Rendering the demo clip shown at the top of the main README. |
