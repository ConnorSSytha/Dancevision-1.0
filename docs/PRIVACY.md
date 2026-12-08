# Privacy

* **Local only.** The server binds to `127.0.0.1` by default; the UI and API are reachable only from
  this computer. Videos, recordings, pose data and results are stored in `data/` and never uploaded.
* **No telemetry from DanceVision.** The application code makes no network requests.
* **The only network access** is downloading model files when you run `./scripts/setup.sh`,
  `make models`, or click Download on the System page. Downloads use pinned URLs and are verified
  against SHA-256 hashes (`backend/app/vision/assets.py`). Test fixtures (`scripts/fetch_samples.py`,
  `scripts/bench_data.py`) are fetched only when you run those scripts.
* **Third-party note.** The MediaPipe library binary contains Google usage-logging code paths
  (strings referencing `play.googleapis.com/log` and MediaPipe analytics protos were found in
  `libmediapipe.dylib`). DanceVision does not send video, pose or usage data anywhere itself; whether
  the MediaPipe binary attempts usage logging on desktop was not established for this release. If
  this matters to you, block outbound connections for the Python process with a firewall — DanceVision
  works fully offline once the models are downloaded.
* **Deleting data.** Delete a video, a comparison or a whole project in the UI; rows and files are
  removed. `DELETE /api/system/data?confirm=DELETE` removes all projects (models and preferences are
  kept). You can also stop DanceVision and delete the `data/projects` folder.
