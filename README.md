# FallGuard AI — trained LSTM video analysis demo (local)

**Upload a recorded video from the website.** The backend uses `yolo11n-pose.pt` to obtain body keypoints and the LSTM in `fallguard_best.pth` to flag **possible falls**. It renders an annotated MP4 at the original playback FPS and offers a CSV event report.

**Research demonstration only — not a medical device or reliable emergency alert.** False positives, missed falls, and tracking mistakes are possible. Use consented or staged clips; do not upload sensitive patient videos to a public server.

## 1. Add the two model files

Unzip the project, then place your trained weights (from Kaggle) and pose model in **`backend/`**:

```text
fallguard_ai_starter/
  backend/
    main.py
    fallguard_best.pth        <-- Kaggle LSTM (required)
    yolo11n-pose.pt           <-- Ultralytics pose weights (required)
    requirements.txt
  frontend/
    package.json
    src/App.jsx
    src/App.css
```

If you currently have an older FallGuard starter, **replace its `backend/main.py` and `frontend/src/App.jsx`** with the included updated versions (keep your `.pth` and `.pt` files).

## 2. Start backend (Windows PowerShell)

Open a terminal at your actual extracted folder. For example, if you unzipped to Downloads:

```powershell
cd "$env:USERPROFILE\Downloads\fallguard_ai_starter\backend"
python -m pip install -r requirements.txt
python main.py
```

Check `http://127.0.0.1:8000/api/health` — `classifier_loaded` and `pose_model_loaded` should both be `true`.

## 3. Start the website (a SECOND terminal)

```powershell
cd "$env:USERPROFILE\Downloads\fallguard_ai_starter\frontend"
npm install
npm run dev
```

Open **http://127.0.0.1:5173/**.

## 4. Show the fall-detection demo ON THE SITE

1. Choose **Clinical observer** or **Research engineer** (demo-only access).
2. Click **Upload footage** and select a short staged fall MP4 from your PC.
3. Click **Run analysis**. The progress bar tracks the offline processing.
4. When finished, the video plays **inside the website**, with skeletons, boxes, IDs and possible-fall scores. See **Possible fall events** and the event log on the right.
5. Click **Export MP4** or **CSV** for your manager presentation.

You do **not** need `sample_fall.mp4` or the command `python fallguard_video_test.py` for this site workflow.

## Notes

- The LSTM is trained on ten normalized poses sampled at ~5 frames/sec; the new backend uses exactly this same preprocessing.
- Each ByteTrack ID has a separate history. High fall probability in **two consecutive samples** (default 0.80) triggers a **possible-fall review flag**. This threshold is not validated.
- Analysis may be slower than video duration on a CPU. It runs offline and exports a smoothly playable H.264 MP4 afterward.
- The backend holds session metadata in memory, writes session videos under `backend/sessions/`, and runs only on localhost by default. Do not deploy publicly without real authentication, secure storage, and privacy safeguards.
- To evaluate detection quality, test staged falls and normal activities from **unseen subjects**. A positive score is not a clinical fall probability.

## API

- `GET /api/health` — report whether model files exist
- `POST /api/upload-video` — form fields `file`, `confidence`
- `GET /api/sessions/{id}` — processing progress and events
- `GET /api/sessions/{id}/video` — inline annotated MP4 playback
- `GET /api/sessions/{id}/download` — download annotated MP4
- `GET /api/sessions/{id}/events.csv` — download event CSV
- `POST /api/sessions/{id}/stop` — stop processing
