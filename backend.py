import json, os, tempfile, threading, time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from model import FaceNet

WEIGHTS = "models/facenet_final.pt"
YUNET = "face_detection_yunet_2023mar.onnx"
GALLERY = Path("gallery.json")
REF = np.float32([[38.3, 51.7], [73.5, 51.5], [56, 71.7], [41.5, 92.4], [70.7, 92.2]])

# Loaded once, when the server starts
ckpt = torch.load(WEIGHTS, map_location="cpu")
model = FaceNet(ckpt["dim"]).eval()
model.load_state_dict(ckpt["model"])
detector = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.9, 0.3, 5000)
lock = threading.Lock()
gallery = {}
if GALLERY.exists():
    gallery = {n: np.float32(e) for n, e in json.loads(GALLERY.read_text()).items()}

app = FastAPI(title="Face Recognition")


@torch.no_grad()
def detect(img):
    """Return a list of (box, embedding) for every face in a BGR image."""
    scale = min(1.0, 640 / max(img.shape[:2]))     # shrink large photos
    img = cv2.resize(img, None, fx=scale, fy=scale)
    with lock:
        detector.setInputSize((img.shape[1], img.shape[0]))
        _, faces = detector.detect(img)
        if faces is None:
            return []
        boxes, crops = [], []
        for f in faces:
            M, _ = cv2.estimateAffinePartial2D(f[4:14].reshape(5, 2), REF, method=cv2.LMEDS)
            if M is None:
                continue
            crop = cv2.warpAffine(img, M, (112, 112))
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            boxes.append(f[:4] / scale)     # back to original image coordinates
        if not crops:
            return []
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255
        emb = model((x - ckpt["mean"]) / ckpt["std"]).numpy()
    return list(zip(boxes, emb))


def identify(emb):
    people = list(gallery.items())
    if not people:
        return "Unknown", None
    dist = [float(np.linalg.norm(emb - e)) for _, e in people]
    i = int(np.argmin(dist))
    name = people[i][0] if dist[i] <= ckpt["id_threshold"] else "Unknown"
    return name, round(dist[i], 3)


def iou(a, b):
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h + 1e-9)


def analyse(img, previous=()):
    """Recognise faces, smoothing boxes and embeddings against the previous result."""
    results, tracks = [], []
    for box, emb in detect(img):
        old = max(previous, key=lambda t: iou(box, t[0]), default=None)
        if old is not None and iou(box, old[0]) > 0.3:
            box = 0.7 * box + 0.3 * old[0]
            emb = 0.5 * emb + 0.5 * old[1]
            emb = emb / np.linalg.norm(emb)
        tracks.append((box, emb))
        name, dist = identify(emb)
        results.append({"box": [int(v) for v in box], "name": name, "distance": dist})
    return results, tracks


def decode(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(400, "Could not read the image")
    return img


def save_gallery():
    GALLERY.write_text(json.dumps({n: e.tolist() for n, e in gallery.items()}))


@app.get("/health")
def health():
    return {"status": "ok", "people": len(gallery)}


@app.get("/gallery")
def list_gallery():
    return {"people": sorted(gallery)}


@app.post("/enrol")
def enrol(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = name.strip()
    if not name or name.lower() == "unknown":
        raise HTTPException(400, "Enter a valid name")
    embeddings = []
    for file in files:
        found = detect(decode(file.file.read()))
        if found:  # use the largest face in each photo
            embeddings.append(max(found, key=lambda f: f[0][2] * f[0][3])[1])
    if not embeddings:
        raise HTTPException(400, "No face found in the photos")
    mean = np.mean(embeddings, axis=0)
    gallery[name] = mean / np.linalg.norm(mean)
    save_gallery()
    return {"name": name, "photos_used": len(embeddings)}


@app.delete("/gallery/{name}")
def remove(name: str):
    if gallery.pop(name, None) is None:
        raise HTTPException(404, "Name not found")
    save_gallery()
    return {"removed": name}


@app.post("/image")
def image(file: UploadFile = File(...)):
    img = decode(file.file.read())
    start = time.perf_counter()
    faces, _ = analyse(img)
    return {"faces": faces, "width": img.shape[1], "height": img.shape[0],
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "message": None if faces else "No face found"}


@app.post("/video")
def video(file: UploadFile = File(...), skip: int = Query(3, ge=2, le=4)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename or "v.mp4").suffix) as tmp:
        tmp.write(file.file.read())
    cap = cv2.VideoCapture(tmp.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames, faces, tracks, size = [], [], [], None
    start = time.perf_counter()
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            size = img.shape
            if len(frames) % skip == 0:
                faces, tracks = analyse(img, tracks)
            frames.append(faces)  # frames in between reuse the last result
    finally:
        cap.release()
        os.remove(tmp.name)
    if not frames:
        raise HTTPException(400, "Could not read the video")
    return {"fps": fps, "width": size[1], "height": size[0], "frames": frames,
            "processing_fps": round(len(frames) / (time.perf_counter() - start), 1)}


@app.websocket("/webcam")
async def webcam(ws: WebSocket, skip: int = Query(3, ge=2, le=4)):
    """The browser sends one JPEG frame, waits for the reply, then sends the next."""
    await ws.accept()
    count, faces, tracks, latency = 0, [], [], 0.0
    try:
        while True:
            data = await ws.receive_bytes()
            try:
                img = decode(data)
            except HTTPException as e:
                await ws.send_json({"error": e.detail})
                continue
            if count % skip == 0:
                start = time.perf_counter()
                faces, tracks = await run_in_threadpool(analyse, img, tracks)
                latency = round((time.perf_counter() - start) * 1000, 1)
            count += 1
            await ws.send_json({"faces": faces, "latency_ms": latency})
    except WebSocketDisconnect:
        pass


# Part E: put index.html in a "frontend" folder and it is served at http://127.0.0.1:8000
if Path("frontend").is_dir():
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")