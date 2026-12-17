"""FallGuard AI: Smooth Full-FPS Playback & Live Stream Backend.

- Streams live MJPEG immediately on upload so there is zero waiting
- Simultaneously renders a locked-FPS H.264 MP4 for silky-smooth screen recording
- Triggers Fall Alert whenever LSTM probability crosses 50% (0.50)
"""
from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from torch import nn

BASE = Path(__file__).resolve().parent
STORAGE = BASE / "sessions"
STORAGE.mkdir(exist_ok=True)

POSE_WEIGHTS = Path(os.environ.get("FALLGUARD_POSE_WEIGHTS", str(BASE / "yolo11n-pose.pt")))
FALL_WEIGHTS = Path(os.environ.get("FALLGUARD_LSTM_WEIGHTS", str(BASE / "fallguard_best.pth")))

ALERT_THRESHOLD = 0.50  # Triggers Fall Alert when fall risk > 50%
ALERT_HITS = 1          # Immediate trigger once > 50%
ALERT_COOLDOWN_SEC = 4.0

TRAINING_DATASETS = [
    "UR Fall Detection Dataset (URFD)",
    "Le2i Fall Detection Dataset",
    "NTU RGB+D Fall & Daily Activity Subset",
]

sessions: dict[str, dict] = {}
lock = threading.Lock()
MODEL_CACHE: dict = {}


class FallDetectionLSTM(nn.Module):
    def __init__(self, hidden_size: int = 64, input_size: int = 51):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.classifier(output[:, -1, :])


def init_models_once():
    from ultralytics import YOLO

    if not FALL_WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing trained classifier: {FALL_WEIGHTS}. Place fallguard_best.pth in {BASE}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[FallGuard AI] Loading models onto {device.upper()}...")

    checkpoint = torch.load(FALL_WEIGHTS, map_location="cpu", weights_only=True)
    seq_len = int(checkpoint.get("sequence_length", 10))
    sample_fps = float(checkpoint.get("sample_fps", 5))
    if sample_fps <= 0:
        sample_fps = 5.0

    classifier = FallDetectionLSTM(
        hidden_size=int(checkpoint.get("hidden_size", 64)),
        input_size=int(checkpoint.get("input_size", 51)),
    ).to(device)
    classifier.load_state_dict(checkpoint["model_state_dict"], strict=True)
    classifier.eval()

    pose_target = str(POSE_WEIGHTS) if POSE_WEIGHTS.is_file() else "yolo11n-pose.pt"
    pose_model = YOLO(pose_target)

    # Warm-up inference for instant first-frame response
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    pose_model.predict(dummy, imgsz=320, device=device, verbose=False)
    with torch.inference_mode():
        classifier(torch.zeros((1, seq_len, 51), device=device))

    MODEL_CACHE.update({
        "pose_model": pose_model,
        "classifier": classifier,
        "device": device,
        "seq_len": seq_len,
        "sample_fps": sample_fps,
    })
    print("[FallGuard AI] Ready for smooth video & live CCTV streaming!")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_models_once()
    yield


app = FastAPI(title="FallGuard AI - Smooth Demo Streamer", version="4.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def normalize_pose_sequence(keypoints: np.ndarray) -> np.ndarray:
    output = np.zeros_like(keypoints, dtype=np.float32)
    for i, pose in enumerate(keypoints):
        xy, confidence = pose[:, :2], pose[:, 2]
        visible = confidence > 0.2
        if visible.sum() < 4:
            continue
        center = np.median(xy[visible], axis=0)
        span = np.ptp(xy[visible], axis=0)
        scale = max(float(span.max()), 1e-6)
        output[i, visible, :2] = (xy[visible] - center) / scale
        output[i, :, 2] = confidence
    return output.reshape(len(output), -1)


def format_timestamp(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def draw_glass_panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.50, border_color=(235, 200, 56)):
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    dark = np.full(roi.shape, (10, 16, 26), dtype=np.uint8)
    cv2.addWeighted(dark, alpha, roi, 1.0 - alpha, 0, roi)
    if border_color is not None:
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 1, cv2.LINE_AA)


def render_embedded_hud(
    canvas: np.ndarray,
    video_time_sec: float,
    people_count: int,
    max_fall_score: float,
    events: list[dict],
    any_alert_active: bool,
) -> None:
    """Viewfinder corner brackets + subtle status watermark (clean for screen recording)."""
    h, w = canvas.shape[:2]
    accent = (60, 76, 255) if any_alert_active else (235, 200, 56)

    b_len = 22
    pad = 14
    corners = [
        ((pad, pad), (pad + b_len, pad), (pad, pad + b_len)),
        ((w - pad, pad), (w - pad - b_len, pad), (w - pad, pad + b_len)),
        ((pad, h - pad), (pad + b_len, h - pad), (pad, h - pad - b_len)),
        ((w - pad, h - pad), (w - pad - b_len, h - pad), (w - pad, h - pad - b_len)),
    ]
    for pt, h_end, v_end in corners:
        cv2.line(canvas, pt, h_end, accent, 2, cv2.LINE_AA)
        cv2.line(canvas, pt, v_end, accent, 2, cv2.LINE_AA)

    if any_alert_active:
        cv2.rectangle(canvas, (3, 3), (w - 4, h - 4), (60, 76, 255), 3)


def find_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


def encode_smooth_mp4(raw_mp4: Path, final_mp4: Path) -> bool:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    cmd = [
        str(ffmpeg), "-y", "-loglevel", "error", "-i", str(raw_mp4),
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode == 0 and final_mp4.exists()


def snapshot(session_id: str) -> dict:
    with lock:
        s = sessions.get(session_id)
        if s is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return {
            k: v for k, v in s.items()
            if k not in ("video_source", "output_path", "stop_event", "latest_jpeg")
        }


def patch(session_id: str, **changes) -> None:
    with lock:
        if session_id in sessions:
            sessions[session_id].update(changes)


def run_video_pipeline(session_id: str):
    """Processes EVERY frame at original FPS for silky-smooth MP4 playback while feeding live preview."""
    with lock:
        s = sessions.get(session_id)
        if s is None:
            return
        source = Path(s["video_source"])
        output_mp4 = Path(s["output_path"])
        stop_event = s["stop_event"]
        confidence = float(s["confidence"])

    raw_mp4 = output_mp4.parent / "raw_render.mp4"

    if not MODEL_CACHE:
        init_models_once()

    pose_model = MODEL_CACHE["pose_model"]
    classifier = MODEL_CACHE["classifier"]
    device = MODEL_CACHE["device"]
    seq_len = MODEL_CACHE["seq_len"]
    sample_fps = MODEL_CACHE["sample_fps"]

    if getattr(pose_model, "predictor", None) is not None:
        pose_model.predictor.trackers = []

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or not 1 <= fps <= 120:
        fps = 30.0

    total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = max(2, (min(sw, 960) // 2) * 2)
    height = max(2, (int(round(sh * width / sw)) // 2) * 2)

    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    person_states = {}
    events = []
    next_sample_time = 0.0
    frame_index = 0
    peak_people = 0
    started_wall = time.perf_counter()
    last_score = 0.0

    try:
        while cap.isOpened() and not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

            t = frame_index / fps

            result = pose_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                imgsz=416,
                device=device,
                verbose=False,
            )[0]

            canvas = result.plot(boxes=False, labels=False, conf=False)

            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else []
            else:
                boxes, ids = np.empty((0, 4), dtype=np.float32), []

            kp_xy = result.keypoints.xyn.cpu().numpy() if result.keypoints is not None else np.empty((0, 17, 2))
            kp_conf = (
                result.keypoints.conf.cpu().numpy()
                if result.keypoints is not None and result.keypoints.conf is not None
                else None
            )

            count = int(len(boxes))
            peak_people = max(peak_people, count)

            sample_now = t + 1e-6 >= next_sample_time
            if sample_now:
                while next_sample_time <= t + 1e-6:
                    next_sample_time += 1.0 / sample_fps

            live_ids = set()
            pending_tracks = []
            pending_features = []

            for i, tid in enumerate(ids):
                tid = int(tid)
                live_ids.add(tid)
                st = person_states.setdefault(
                    tid,
                    {
                        "history": deque(maxlen=seq_len),
                        "hits": 0,
                        "score": 0.0,
                        "alert_until": -1.0,
                        "last_event": -1e6,
                        "last_seen": t,
                    },
                )
                st["last_seen"] = t
                if not sample_now:
                    continue

                pose = np.zeros((17, 3), dtype=np.float32)
                if i < len(kp_xy) and kp_xy[i].shape == (17, 2):
                    pose[:, :2] = kp_xy[i]
                    if kp_conf is not None and i < len(kp_conf):
                        pose[:, 2] = kp_conf[i]
                    else:
                        pose[:, 2] = 1.0

                st["history"].append(pose)
                if len(st["history"]) == seq_len:
                    features = normalize_pose_sequence(np.stack(st["history"]))
                    pending_tracks.append(tid)
                    pending_features.append(features)

            if pending_features:
                feature_batch = torch.from_numpy(np.stack(pending_features)).to(device)
                with torch.inference_mode():
                    scores = torch.softmax(classifier(feature_batch), dim=1)[:, 1].cpu().numpy()

                for tid, score in zip(pending_tracks, scores):
                    st = person_states[tid]
                    st["score"] = float(score)
                    st["hits"] = st["hits"] + 1 if score > ALERT_THRESHOLD else 0
                    if st["hits"] >= ALERT_HITS and (t - st["last_event"]) >= ALERT_COOLDOWN_SEC:
                        st["last_event"] = t
                        st["alert_until"] = t + 3.0
                        st["hits"] = 0
                        events.append(
                            {
                                "time_sec": round(t, 2),
                                "person_id": f"P-{tid:03d}",
                                "event": "FALL_RISK_ALERT",
                                "confidence": round(float(score), 3),
                            }
                        )

            if sample_now:
                for tid, st in list(person_states.items()):
                    if tid not in live_ids and (t - st["last_seen"]) > 1.0:
                        person_states.pop(tid, None)

            any_alert_active = False
            last_score = max((person_states[tid]["score"] for tid in live_ids), default=0.0)

            for i, tid in enumerate(ids):
                if i >= len(boxes):
                    continue
                st = person_states[int(tid)]
                alert_active = (t < st["alert_until"]) or (st["score"] > ALERT_THRESHOLD)
                any_alert_active |= alert_active

                x1, y1, x2, y2 = [int(z) for z in boxes[i]]
                x1, x2 = max(0, x1), min(width - 1, x2)
                y1, y2 = max(0, y1), min(height - 1, y2)

                color = (60, 76, 255) if alert_active else (235, 200, 56)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

                label = f"P-{int(tid):03d}  {'FALL ALERT' if alert_active else 'SAFE'}  {int(st['score'] * 100)}%"
                label_x = max(2, min(x1, width - 220))
                label_top = max(3, y1 - 26)
                cv2.rectangle(canvas, (label_x, label_top), (min(width - 1, label_x + 215), label_top + 24), (10, 16, 26), -1)
                cv2.putText(canvas, label, (label_x + 6, label_top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)

            render_embedded_hud(
                canvas=canvas,
                video_time_sec=t,
                people_count=count,
                max_fall_score=last_score,
                events=events,
                any_alert_active=any_alert_active,
            )

            writer.write(canvas)
            frame_index += 1

            # Push live preview JPEG & telemetry every 2 frames
            if frame_index % 2 == 0:
                ok_jpg, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 75])
                prog = round(min(96.0, 96.0 * frame_index / total_frames), 1) if total_frames else 50.0
                patch(
                    session_id,
                    processed_frames=frame_index,
                    progress=prog,
                    elapsed_sec=round(time.perf_counter() - started_wall, 1),
                    people_current=count,
                    people_peak=peak_people,
                    alert_count=len(events),
                    fall_score=round(last_score, 3),
                    events=list(events),
                    latest_jpeg=buf.tobytes() if ok_jpg else None,
                    connection_status=f"RENDERING SMOOTH PLAYBACK ({int(prog)}%)",
                )

        cap.release()
        writer.release()

        if stop_event.is_set():
            return

        patch(session_id, connection_status="ENCODING 60FPS H.264...", progress=98.0)
        if encode_smooth_mp4(raw_mp4, output_mp4):
            raw_mp4.unlink(missing_ok=True)
            patch(
                session_id,
                status="smooth_ready",
                smooth_video_ready=True,
                smooth_video_url=f"http://127.0.0.1:8000/api/sessions/{session_id}/smooth-video",
                progress=100.0,
                connection_status="SMOOTH PLAYBACK READY",
            )
        else:
            patch(session_id, status="done", is_finished=True, connection_status="COMPLETE")

    except Exception as exc:
        patch(session_id, status="error", connection_status=f"ERROR: {exc}")
    finally:
        if cap.isOpened():
            cap.release()


def generate_live_camera_stream(session_id: str):
    """Live RTSP / HTTP / USB Webcam real-time stream."""
    with lock:
        s = sessions.get(session_id)
        if s is None:
            return
        source = s["video_source"]
        stop_event = s["stop_event"]
        confidence = float(s["confidence"])

    pose_model = MODEL_CACHE["pose_model"]
    classifier = MODEL_CACHE["classifier"]
    device = MODEL_CACHE["device"]
    seq_len = MODEL_CACHE["seq_len"]
    sample_fps = MODEL_CACHE["sample_fps"]

    if getattr(pose_model, "predictor", None) is not None:
        pose_model.predictor.trackers = []

    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    person_states = {}
    events = []
    next_sample_time = 0.0
    frame_index = 0
    peak_people = 0
    started_wall = time.perf_counter()

    try:
        while cap.isOpened() and not stop_event.is_set():
            ret, raw_frame = cap.read()
            if not ret:
                time.sleep(0.2)
                continue

            frame_index += 1
            if frame_index % 2 != 0:
                continue

            h, w = raw_frame.shape[:2]
            if w > 854:
                scale = 854 / float(w)
                frame = cv2.resize(raw_frame, (854, int(h * scale)), interpolation=cv2.INTER_LINEAR)
            else:
                frame = raw_frame
            fh, fw = frame.shape[:2]
            t = time.perf_counter() - started_wall

            result = pose_model.track(
                frame, persist=True, tracker="bytetrack.yaml", conf=confidence,
                imgsz=384, device=device, verbose=False
            )[0]
            canvas = result.plot(boxes=False, labels=False, conf=False)

            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
            ids = result.boxes.id.int().cpu().tolist() if (result.boxes is not None and result.boxes.id is not None) else []
            kp_xy = result.keypoints.xyn.cpu().numpy() if result.keypoints is not None else np.empty((0, 17, 2))
            kp_conf = result.keypoints.conf.cpu().numpy() if (result.keypoints is not None and result.keypoints.conf is not None) else None

            count = int(len(boxes))
            peak_people = max(peak_people, count)

            sample_now = t + 1e-6 >= next_sample_time
            if sample_now:
                while next_sample_time <= t + 1e-6:
                    next_sample_time += 1.0 / sample_fps

            live_ids = set()
            pending_tracks, pending_features = [], []

            for i, tid in enumerate(ids):
                tid = int(tid)
                live_ids.add(tid)
                st = person_states.setdefault(tid, {
                    "history": deque(maxlen=seq_len), "hits": 0, "score": 0.0,
                    "alert_until": -1.0, "last_event": -1e6, "last_seen": t,
                })
                st["last_seen"] = t
                if not sample_now:
                    continue
                pose = np.zeros((17, 3), dtype=np.float32)
                if i < len(kp_xy) and kp_xy[i].shape == (17, 2):
                    pose[:, :2] = kp_xy[i]
                    pose[:, 2] = kp_conf[i] if (kp_conf is not None and i < len(kp_conf)) else 1.0
                st["history"].append(pose)
                if len(st["history"]) == seq_len:
                    pending_tracks.append(tid)
                    pending_features.append(normalize_pose_sequence(np.stack(st["history"])))

            if pending_features:
                feature_batch = torch.from_numpy(np.stack(pending_features)).to(device)
                with torch.inference_mode():
                    scores = torch.softmax(classifier(feature_batch), dim=1)[:, 1].cpu().numpy()
                for tid, score in zip(pending_tracks, scores):
                    st = person_states[tid]
                    st["score"] = float(score)
                    st["hits"] = st["hits"] + 1 if score > ALERT_THRESHOLD else 0
                    if st["hits"] >= ALERT_HITS and (t - st["last_event"]) >= ALERT_COOLDOWN_SEC:
                        st["last_event"] = t
                        st["alert_until"] = t + 3.0
                        st["hits"] = 0
                        events.append({
                            "time_sec": round(t, 2), "person_id": f"P-{tid:03d}",
                            "event": "FALL_RISK_ALERT", "confidence": round(float(score), 3),
                        })

            any_alert = False
            last_score = max((person_states[tid]["score"] for tid in live_ids), default=0.0)
            for i, tid in enumerate(ids):
                if i >= len(boxes):
                    continue
                st = person_states[int(tid)]
                alert_active = (t < st["alert_until"]) or (st["score"] > ALERT_THRESHOLD)
                any_alert |= alert_active
                x1, y1, x2, y2 = map(int, boxes[i])
                col = (60, 76, 255) if alert_active else (235, 200, 56)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"P-{int(tid):03d} {int(st['score']*100)}%", (x1, max(16, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

            render_embedded_hud(canvas, t, count, last_score, events, any_alert)
            patch(session_id, processed_frames=frame_index, elapsed_sec=round(t, 1),
                  people_current=count, people_peak=peak_people, alert_count=len(events),
                  fall_score=round(last_score, 3), events=list(events))

            ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
    finally:
        cap.release()


@app.post("/api/upload-video")
async def upload_video(file: UploadFile = File(...), confidence: float = Form(0.35)):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    sid = uuid.uuid4().hex[:12]
    folder = STORAGE / sid
    folder.mkdir(parents=True)
    source = folder / f"source{suffix}"

    with source.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)
    await file.close()

    with lock:
        sessions[sid] = {
            "session_id": sid,
            "source_type": "video",
            "video_source": str(source),
            "output_path": str(folder / "smooth_annotated.mp4"),
            "filename": file.filename,
            "status": "streaming",
            "connection_status": "LIVE ANALYSIS + RENDERING",
            "stream_url": f"http://127.0.0.1:8000/api/sessions/{sid}/stream",
            "smooth_video_ready": False,
            "smooth_video_url": None,
            "progress": 1.0,
            "people_current": 0,
            "people_peak": 0,
            "fall_score": 0.0,
            "alert_count": 0,
            "processed_frames": 0,
            "elapsed_sec": 0,
            "events": [],
            "is_finished": False,
            "stop_event": threading.Event(),
            "confidence": confidence,
            "latest_jpeg": None,
        }

    threading.Thread(target=run_video_pipeline, args=(sid,), daemon=True).start()
    return snapshot(sid)


@app.post("/api/connect-live-camera")
async def connect_live_camera(camera_url: str = Form(...), confidence: float = Form(0.35)):
    clean = camera_url.strip()
    source = int(clean) if clean.isdigit() else clean
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise HTTPException(400, "Could not connect to camera stream.")
    cap.release()

    sid = uuid.uuid4().hex[:12]
    with lock:
        sessions[sid] = {
            "session_id": sid,
            "source_type": "live",
            "video_source": source,
            "output_path": "",
            "filename": clean,
            "status": "streaming",
            "connection_status": "LIVE CCTV STREAM",
            "stream_url": f"http://127.0.0.1:8000/api/sessions/{sid}/stream",
            "smooth_video_ready": False,
            "smooth_video_url": None,
            "progress": 100.0,
            "people_current": 0,
            "people_peak": 0,
            "fall_score": 0.0,
            "alert_count": 0,
            "processed_frames": 0,
            "elapsed_sec": 0,
            "events": [],
            "is_finished": False,
            "stop_event": threading.Event(),
            "confidence": confidence,
            "latest_jpeg": None,
        }
    return snapshot(sid)


@app.get("/api/sessions/{sid}/stream")
def stream_session(sid: str):
    with lock:
        s = sessions.get(sid)
        if not s:
            raise HTTPException(404, "Session not found")
        is_live = s["source_type"] == "live"

    if is_live:
        return StreamingResponse(generate_live_camera_stream(sid), media_type="multipart/x-mixed-replace; boundary=frame")

    def live_preview_gen():
        last_jpg = None
        while True:
            with lock:
                cur = sessions.get(sid)
                if not cur:
                    break
                jpg = cur.get("latest_jpeg")
                done = cur.get("smooth_video_ready") or cur.get("is_finished")
            if jpg and jpg != last_jpg:
                last_jpg = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            if done:
                break
            time.sleep(0.03)

    return StreamingResponse(live_preview_gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/sessions/{sid}/smooth-video")
def get_smooth_video(sid: str):
    with lock:
        s = sessions.get(sid)
        if not s or not s.get("smooth_video_ready"):
            raise HTTPException(409, "Smooth video still encoding")
        path = Path(s["output_path"])
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    return snapshot(sid)


@app.get("/api/sessions/{sid}/events.csv")
def download_events(sid: str):
    s = snapshot(sid)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["time_sec", "person_id", "event", "confidence"])
    writer.writeheader()
    writer.writerows(s["events"])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="fallguard_{sid}_events.csv"'})


@app.post("/api/sessions/{sid}/stop")
def stop_session(sid: str):
    with lock:
        s = sessions.get(sid)
        if s:
            s["stop_event"].set()
            s["is_finished"] = True
    return {"status": "stopped"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)