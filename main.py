import os

# Harus di-set SEBELUM import cv2 agar berlaku.
# stimeout=8000000 → timeout RTSP 8 detik (bukan 30 detik default).
# rtsp_transport=tcp → gunakan TCP untuk semua koneksi RTSP (lebih stabil).
# fflags=nobuffer + flags=low_delay → kurangi latency stream.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp"
    "|fflags;nobuffer"
    "|flags;low_delay"
    "|stimeout;8000000"
)
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import time
import requests
import cv2
import numpy as np
import base64
import threading
from datetime import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI, Body, Header, HTTPException
from config import BACKEND_URL, CAMERA_REFRESH_INTERVAL, PROCESSING_INTERVAL, INTERNAL_API_KEY
from rtsp.manager import RTSPManager
import uvicorn


# =============================================================================
# Engine Runtime — Mengelola model AI secara thread-safe
# =============================================================================

class EngineRuntime:
    def __init__(self):
        self._engine = None
        self._pending_embeddings = None
        self._loading = False
        self._error = None
        self._lock = threading.Lock()
        self.ready = threading.Event()

    def start(self):
        with self._lock:
            if self._engine is not None or self._loading:
                return
            self._loading = True
        threading.Thread(target=self._load, daemon=True, name="engine-loader").start()

    def _load(self):
        try:
            from recognition.engine import RecognitionEngine
            engine = RecognitionEngine()
            with self._lock:
                self._engine = engine
                pending = self._pending_embeddings
                self._pending_embeddings = None
                self._error = None
                self._loading = False
            if pending is not None:
                engine.update_embeddings(pending)
            self.ready.set()
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._loading = False
            print(f"[ERROR] Recognition engine gagal dimuat: {exc}")

    def get(self, timeout=0):
        if timeout and not self.ready.wait(timeout=timeout):
            return None
        with self._lock:
            return self._engine

    def update_embeddings(self, embeddings):
        engine = self.get()
        if engine is None:
            with self._lock:
                self._pending_embeddings = embeddings
            return
        engine.update_embeddings(embeddings)

    def status(self):
        with self._lock:
            return {
                "ready": self._engine is not None,
                "loading": self._loading,
                "error": self._error,
            }


# =============================================================================
# AI Worker — Mengelola siklus data kamera dan embedding
# =============================================================================

class AIWorker:
    def __init__(self):
        self.cameras = []
        self.last_camera_refresh = 0
        self.last_embedding_refresh = 0
        self.embedding_refresh_running = False
        self.lock = threading.Lock()
        self.session = requests.Session()

    def get_camera(self, camera_id):
        with self.lock:
            return next((c for c in self.cameras if str(c.get("id")) == str(camera_id)), None)

    def fetch_cameras(self):
        headers = {"X-API-KEY": INTERNAL_API_KEY}
        try:
            cam_resp = self.session.get(f"{BACKEND_URL}/api/monitoring/cameras", headers=headers, timeout=5)
            cam_resp.raise_for_status()
            cameras = cam_resp.json()
            with self.lock:
                self.cameras = cameras
            rtsp.prime_cameras(cameras)
            self.last_camera_refresh = time.time()
            print(f"[INFO] Berhasil mengambil {len(cameras)} kamera dari backend")
            return True
        except Exception as e:
            print(f"[ERROR] Gagal mengambil kamera dari backend: {e}")
            self.last_camera_refresh = time.time() - CAMERA_REFRESH_INTERVAL + 10
            return False

    def fetch_embeddings(self):
        headers = {"X-API-KEY": INTERNAL_API_KEY}
        try:
            emb_resp = self.session.get(f"{BACKEND_URL}/api/monitoring/embeddings", headers=headers, timeout=30)
            emb_resp.raise_for_status()
            engine_runtime.update_embeddings(emb_resp.json())
            self.last_embedding_refresh = time.time()
        except Exception as e:
            print(f"[ERROR] Gagal mengambil embedding dari backend: {e}")
            self.last_embedding_refresh = time.time() - CAMERA_REFRESH_INTERVAL + 30
        finally:
            with self.lock:
                self.embedding_refresh_running = False

    def refresh_embeddings_async(self):
        with self.lock:
            if self.embedding_refresh_running:
                return
            self.embedding_refresh_running = True
        threading.Thread(target=self.fetch_embeddings, daemon=True, name="emb-refresher").start()

    def fetch_data(self):
        """Refresh kamera dan embedding dari backend."""
        self.fetch_cameras()
        if time.time() - self.last_embedding_refresh > CAMERA_REFRESH_INTERVAL:
            self.refresh_embeddings_async()

    def run_loop(self):
        print("[INFO] Loop pemantauan AI Worker dimulai...")
        while True:
            try:
                if time.time() - self.last_camera_refresh > CAMERA_REFRESH_INTERVAL:
                    self.fetch_data()

                engine = engine_runtime.get()
                if engine is None:
                    engine_runtime.start()
                    time.sleep(1)
                    continue

                with self.lock:
                    cameras = list(self.cameras)

                if not cameras:
                    time.sleep(5)
                    continue

                time.sleep(min(PROCESSING_INTERVAL, 0.5))
            except Exception as e:
                print(f"[ERROR] Loop error: {e}")
                time.sleep(5)

    def send_to_backend(self, camera_id, result, frame):
        try:
            _, buffer = cv2.imencode('.jpg', frame)
            frame_b64 = base64.b64encode(buffer).decode('utf-8')
            payload = {
                "camera_id": camera_id,
                "user_id": result["user_id"],
                "confidence_score": result["confidence"],
                "bbox": result["bbox"],
                "frame": frame_b64,
                "detected_at": datetime.utcnow().isoformat()
            }
            headers = {"X-API-KEY": INTERNAL_API_KEY}
            self.session.post(
                f"{BACKEND_URL}/api/monitoring/recognition",
                json=payload,
                headers=headers,
                timeout=15
            )
        except Exception as e:
            print(f"[ERROR] Pengiriman ke backend gagal: {e}")


# =============================================================================
# Inisialisasi Global — Semua objek didefinisikan sebelum lifespan & app
# =============================================================================

rtsp = RTSPManager()
engine_runtime = EngineRuntime()
worker = AIWorker()

rtsp.set_engine_provider(lambda: engine_runtime.get())
rtsp.set_event_callback(lambda cid, res, frm: worker.send_to_backend(cid, res, frm))


# =============================================================================
# Lifespan & App FastAPI
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    engine_runtime.start()
    threading.Thread(target=worker.run_loop, daemon=True, name="worker-loop").start()
    yield
    # Shutdown
    rtsp.release_all()


app = FastAPI(title="MonitorCCTV AI Worker", lifespan=lifespan)


# =============================================================================
# Endpoint API
# =============================================================================

@app.get("/health")
def health():
    """Status keseluruhan layanan AI Worker."""
    return {"status": "ok", "engine": engine_runtime.status()}


@app.get("/health/cameras")
def health_cameras(x_api_key: str = Header(...)):
    """Status diagnostik detail setiap pipeline kamera yang aktif."""
    if x_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=401, detail="API Key tidak valid")
    return {
        "cameras": rtsp.get_all_status(),
        "total": len(rtsp.pipelines),
    }


@app.post("/analyze-liveness")
def analyze_liveness(data: dict = Body(...), x_api_key: str = Header(...)):
    """Analisis liveness untuk pendaftaran pengguna."""
    if x_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=401, detail="API Key tidak valid")

    frame_b64 = data.get("frame")
    challenge = data.get("challenge")

    if "," in frame_b64:
        frame_b64 = frame_b64.split(",")[1]

    img_data = base64.b64decode(frame_b64)
    nparr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"success": False, "message": "Gambar tidak valid"}

    engine = engine_runtime.get(timeout=30)
    if engine is None:
        raise HTTPException(status_code=503, detail="Recognition engine masih dalam proses pemuatan")

    is_passed, msg, embedding, quality = engine.analyze_liveness(frame, challenge)
    return {
        "success": is_passed,
        "message": msg,
        "embedding": embedding,
        "quality": quality
    }


@app.post("/extract-embeddings")
def extract_embeddings(data: dict = Body(...), x_api_key: str = Header(...)):
    """Ekstrak embedding biometrik dari gambar."""
    if x_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=401, detail="API Key tidak valid")

    frame_b64 = data.get("frame")

    if "," in frame_b64:
        frame_b64 = frame_b64.split(",")[1]

    img_data = base64.b64decode(frame_b64)
    nparr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"success": False, "message": "Gambar tidak valid"}

    engine = engine_runtime.get(timeout=30)
    if engine is None:
        raise HTTPException(status_code=503, detail="Recognition engine masih dalam proses pemuatan")

    results = engine.detect_and_recognize(frame)
    return {
        "success": True,
        "faces": [
            {
                "embedding": r["embedding"],
                "confidence": r["confidence"],
                "bbox": r["bbox"]
            } for r in results
        ]
    }


@app.get("/check-camera")
def check_camera_ai(rtsp_url: str, x_api_key: str = Header(...)):
    """Periksa apakah URL RTSP dapat dijangkau."""
    if x_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=401, detail="API Key tidak valid")
    if rtsp.check_camera(rtsp_url):
        return {"success": True, "message": "Kamera terhubung"}
    return {"success": False, "message": "Gagal terhubung ke kamera"}


@app.get("/stream/{camera_id}")
def stream_camera_ai(camera_id: str, rtsp_url: str = None, detect: bool = False, x_api_key: str = Header(...)):
    """Streaming proxy kamera sebagai MJPEG."""
    if x_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=401, detail="API Key tidak valid")
    from fastapi.responses import StreamingResponse

    cam = worker.get_camera(camera_id)
    source_url = rtsp_url or (cam.get("rtsp_url") if cam else None)
    if not source_url:
        raise HTTPException(status_code=404, detail="Sumber stream kamera tidak tersedia")

    rtsp.ensure_reader(camera_id, source_url)

    def generate():
        last_seq = -1
        rtsp.set_viewer_mode(camera_id, active=True)
        try:
            while True:
                ret, jpeg, seq = rtsp.wait_jpeg(
                    camera_id,
                    source_url,
                    after_seq=last_seq,
                    timeout=2,
                )
                if not ret:
                    continue
                last_seq = seq
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n'
                    b'Content-Length: ' + str(len(jpeg)).encode("ascii") + b'\r\n\r\n' +
                    jpeg + b'\r\n'
                )
        finally:
            rtsp.set_viewer_mode(camera_id, active=False)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
