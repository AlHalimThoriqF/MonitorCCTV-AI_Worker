# ai_worker/rtsp/pipeline.py
import threading
import time
import cv2
import numpy as np
from collections import deque
from datetime import datetime
from tracking.tracker import FaceTracker

from .config import (
    AI_DETECT_EVERY_FRAMES, AI_WIDTH, MOTION_THRESHOLD,
    RECOGNITION_COOLDOWN, STREAM_FPS, JPEG_QUALITY,
    MAX_BACKOFF, INITIAL_BACKOFF
)
from .utils import _candidate_urls

# Batas waktu event sebelum dianggap kedaluwarsa (detik)
EVENT_EXPIRY_SECONDS = 60
# Maksimum percobaan ulang pengiriman event
MAX_EVENT_RETRIES = 3
# Interval AI saat tidak ada viewer (lebih jarang untuk hemat CPU)
BACKGROUND_DETECT_INTERVAL = 10.0
# Interval baca reader (30ms = ~33 FPS drain rate, selalu ambil frame terbaru)
READER_SLEEP_MS = 0.030


class CameraPipeline:
    def __init__(self, camera_id, rtsp_url, engine_provider=None, event_callback=None):
        self.camera_id = str(camera_id)
        self.rtsp_url = rtsp_url
        self.engine_provider = engine_provider
        self.event_callback = event_callback

        # Frame Storage — hanya frame terbaru yang disimpan
        self.raw_frame = None
        self.raw_frame_at = 0.0
        self.raw_seq = 0
        self._last_processed_seq = -1  # Untuk skip frame duplikat

        # MJPEG Storage
        self.processed_jpeg = None
        self.processed_seq = -1

        # Status & Diagnostik
        self.error = None
        self.frames_processed = 0
        self.connected_at = None

        # Sinkronisasi
        self.ready = threading.Event()
        self.stop_event = threading.Event()
        self.reconnect_requested = threading.Event()
        self.lock = threading.Lock()

        # Events dengan timestamp & retry
        self.events = deque(maxlen=100)

        # Tracker wajah
        self.tracker = FaceTracker(max_missed=15, iou_threshold=0.3, smooth=0.6)

        # --- Non-Blocking AI State ---
        # AI inference berjalan di thread terpisah, tidak memblokir encoding
        self._ai_tracks = []             # Hasil terakhir dari AI (dipakai oleh processor)
        self._ai_tracks_lock = threading.Lock()
        self._ai_busy = False            # Flag: sedang inference atau tidak
        self._ai_frame_pending = None    # Frame yang akan diinference
        self._ai_trigger = threading.Event()  # Sinyal ke AI thread untuk mulai kerja

        # Counter terpisah untuk dua jenis kegagalan
        self._grab_failures = 0      # Kegagalan baca frame (toleransi kecil)
        self._connect_failures = 0   # Kegagalan koneksi (backoff eksponensial)

        # Viewer counter
        self.viewers = 0

        # Thread dengan nama deskriptif untuk debugging
        self.reader_thread = threading.Thread(
            target=self._reader_loop, daemon=True, name=f"reader-{camera_id}"
        )
        self.processor_thread = threading.Thread(
            target=self._processor_loop, daemon=True, name=f"processor-{camera_id}"
        )
        self.ai_thread = threading.Thread(
            target=self._ai_loop, daemon=True, name=f"ai-{camera_id}"
        )
        self.reporter_thread = threading.Thread(
            target=self._reporter_loop, daemon=True, name=f"reporter-{camera_id}"
        )

        self.reader_thread.start()
        self.processor_thread.start()
        self.ai_thread.start()
        self.reporter_thread.start()

    # -------------------------------------------------------------------------
    # Kontrol Publik
    # -------------------------------------------------------------------------

    def update(self, rtsp_url, engine_provider=None):
        if engine_provider is not None:
            self.engine_provider = engine_provider
        if rtsp_url == self.rtsp_url:
            return
        self.rtsp_url = rtsp_url
        self.reconnect_requested.set()
        self.ready.clear()
        self.error = "URL stream berubah. Menyambung ulang..."

    def stop(self):
        self.stop_event.set()
        self._ai_trigger.set()  # Bangunkan AI thread agar bisa berhenti

    def get_status(self):
        """Status diagnostik pipeline ini untuk endpoint /health/cameras."""
        with self.lock:
            return {
                "camera_id": self.camera_id,
                "connected": self.ready.is_set(),
                "error": self.error,
                "frames_processed": self.frames_processed,
                "viewers": self.viewers,
                "pending_events": len(self.events),
                "ai_busy": self._ai_busy,
                "connected_at": self.connected_at,
            }

    def wait_jpeg(self, after_seq=-1, timeout=2):
        """Tunggu frame MJPEG baru yang sudah diproses."""
        deadline = time.time() + timeout
        while time.time() < deadline and not self.stop_event.is_set():
            with self.lock:
                if self.processed_jpeg is not None and self.processed_seq > after_seq:
                    return True, self.processed_jpeg, self.processed_seq
            time.sleep(0.008)  # Polling ringan (8ms)
        return False, None, after_seq

    def set_viewer_mode(self, detect=False, active=True):
        """Lacak jumlah viewer aktif."""
        with self.lock:
            self.viewers = max(0, self.viewers + (1 if active else -1))

    # -------------------------------------------------------------------------
    # Koneksi Kamera
    # -------------------------------------------------------------------------

    def _build_capture(self, url: str) -> cv2.VideoCapture:
        import os
        os_opts = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000"
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = os_opts
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _open_capture(self):
        candidates = _candidate_urls(self.rtsp_url)
        for i, candidate_url in enumerate(candidates):
            try:
                cap = self._build_capture(candidate_url)
                if cap.isOpened():
                    labels = ["TCP", "UDP", "default"]
                    label = labels[i] if i < len(labels) else f"kandidat-{i}"
                    print(f"[INFO] Kamera {self.camera_id}: terhubung via {label}")
                    return cap
                cap.release()
            except Exception as exc:
                print(f"[WARN] Kamera {self.camera_id}: gagal {candidate_url!r}: {exc}")
        return cv2.VideoCapture()

    # -------------------------------------------------------------------------
    # Thread 1: Reader Loop — Baca frame dari kamera
    # -------------------------------------------------------------------------

    def _reader_loop(self):
        """
        Draining loop: baca frame secepat mungkin agar `raw_frame` selalu berisi
        frame terbaru dari kamera. Hanya frame TERAKHIR yang disimpan.
        """
        cap = None

        while not self.stop_event.is_set():
            # Manajemen koneksi
            if self.reconnect_requested.is_set() or cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                    cap = None
                self.reconnect_requested.clear()
                self.ready.clear()
                self._grab_failures = 0

                cap = self._open_capture()
                if not cap.isOpened():
                    self._connect_failures += 1
                    wait = min(INITIAL_BACKOFF * (2 ** min(self._connect_failures - 1, 4)), MAX_BACKOFF)
                    with self.lock:
                        self.error = f"Gagal koneksi. Coba lagi dalam {wait:.0f}s..."
                        self.connected_at = None
                    time.sleep(wait)
                    continue

                self._connect_failures = 0
                with self.lock:
                    self.connected_at = datetime.now().isoformat()

            # Baca frame — gunakan grab() untuk drain buffer, retrieve() hanya jika grab berhasil
            if not cap.grab():
                self._grab_failures += 1
                if self._grab_failures > 20:
                    print(f"[WARN] Kamera {self.camera_id}: grab gagal >20x, reconnect...")
                    cap.release()
                    cap = None
                    self._grab_failures = 0
                    time.sleep(0.5)
                continue

            self._grab_failures = 0

            ret, frame = cap.retrieve()
            if not ret or frame is None:
                continue

            now = time.time()
            with self.lock:
                self.raw_frame = frame      # Selalu timpa dengan frame terbaru
                self.raw_frame_at = now
                self.raw_seq += 1
                self.error = None
                self.ready.set()

            # Sleep singkat: drain di ~33fps untuk balance antara CPU & kesegaran frame
            time.sleep(READER_SLEEP_MS)

        if cap is not None:
            cap.release()

    # -------------------------------------------------------------------------
    # Thread 2: AI Loop — Inference wajah (non-blocking)
    # -------------------------------------------------------------------------

    def _ai_loop(self):
        """
        Thread khusus untuk AI inference. Berjalan di background dan hanya
        aktif saat ada trigger dari processor loop. TIDAK memblokir encoding JPEG.
        """
        while not self.stop_event.is_set():
            # Tunggu sinyal dari processor; timeout 1 detik agar bisa cek stop_event
            if not self._ai_trigger.wait(timeout=1.0):
                continue
            self._ai_trigger.clear()

            if self.stop_event.is_set():
                break

            frame = self._ai_frame_pending
            if frame is None:
                self._ai_busy = False
                continue

            # Jalankan inference
            try:
                now = time.time()
                tracks = self._run_inference(frame, now)
                with self._ai_tracks_lock:
                    self._ai_tracks = tracks
            except Exception as e:
                print(f"[ERROR] Kamera {self.camera_id}: AI inference gagal: {e}")
            finally:
                self._ai_busy = False

    def _run_inference(self, frame_small, now):
        """Deteksi, tracking, dan pengenalan wajah — hanya dipanggil dari _ai_loop."""
        engine = self.engine_provider() if self.engine_provider else None
        if engine is None:
            return [t.to_result() for t in self.tracker.tracks]

        detections = engine.detect_faces(frame_small, target_w=AI_WIDTH)
        self.tracker.update(detections)

        for det in detections:
            track = det.get("track")
            embedding = det.get("embedding")
            if track is None or embedding is None:
                continue

            # Cache: skip jika identitas sudah dikenali baru-baru ini
            if track.identity_id and (now - track.last_recognized_at < RECOGNITION_COOLDOWN):
                continue

            user_id, full_name, score = engine.recognize_embedding(embedding)
            track.last_recognized_at = now
            if user_id:
                track.identity_id = user_id
                track.identity_name = full_name
                track.identity_score = score

                self.events.append({
                    "camera_id": self.camera_id,
                    "user_id": user_id,
                    "full_name": full_name,
                    "confidence": float(score),
                    "bbox": track.bbox.astype(int).tolist(),
                    "frame": frame_small.copy(),
                    "created_at": now,
                    "retries": 0,
                })

        return [t.to_result() for t in self.tracker.tracks]

    # -------------------------------------------------------------------------
    # Thread 3: Processor Loop — Encode & kirim MJPEG ke viewer
    # -------------------------------------------------------------------------

    def _processor_loop(self):
        """
        Loop utama yang berjalan pada 8 FPS tetap.

        Kunci optimasi:
        - TIDAK pernah menunggu AI inference selesai.
        - Selalu menggunakan hasil AI terakhir yang tersedia (asinkron).
        - Skip jika frame tidak berubah (seq sama).
        - Skip encoding JPEG jika tidak ada viewer.
        """
        frame_interval = 1.0 / STREAM_FPS
        last_gray = None
        last_bg_detect_at = 0.0

        while not self.stop_event.is_set():
            start_time = time.perf_counter()

            # 1. Ambil frame terbaru
            with self.lock:
                frame = self.raw_frame
                seq = self.raw_seq
                viewers = self.viewers

            # Skip jika tidak ada frame atau frame belum berubah
            if frame is None:
                time.sleep(0.02)
                continue

            if seq == self._last_processed_seq:
                # Frame sama seperti proses sebelumnya, tunggu frame baru
                elapsed = time.perf_counter() - start_time
                time.sleep(max(0, frame_interval - elapsed))
                continue

            self._last_processed_seq = seq

            # 2. Resize untuk performa AI & overlay
            h, w = frame.shape[:2]
            scale = AI_WIDTH / w
            target_h = int(h * scale)
            frame_resized = cv2.resize(frame, (AI_WIDTH, target_h), interpolation=cv2.INTER_LINEAR)

            # 3. Deteksi Gerak (ringan, hanya numpy)
            gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            if last_gray is None:
                last_gray = gray
            motion_score = float(np.mean(cv2.absdiff(gray, last_gray)))
            last_gray = gray

            # 4. Tentukan apakah perlu trigger AI inference
            now = time.time()
            if viewers > 0:
                should_detect = (
                    seq % AI_DETECT_EVERY_FRAMES == 0
                    or not self.tracker.tracks
                    or motion_score > MOTION_THRESHOLD
                )
            else:
                should_detect = (now - last_bg_detect_at) >= BACKGROUND_DETECT_INTERVAL

            # 5. Trigger AI di background jika perlu dan AI tidak sedang sibuk
            if should_detect and not self._ai_busy:
                self._ai_busy = True
                self._ai_frame_pending = frame_resized.copy()
                self._ai_trigger.set()
                if viewers == 0:
                    last_bg_detect_at = now

            # 6. Ambil hasil AI terakhir (NON-BLOCKING — tidak perlu tunggu)
            with self._ai_tracks_lock:
                tracks = list(self._ai_tracks)

            # Jika AI belum pernah memberikan hasil, gunakan prediksi tracker
            if not tracks:
                for track in self.tracker.tracks:
                    track.predict()
                tracks = [t.to_result() for t in self.tracker.tracks]

            # 7. Encode & simpan JPEG (hanya jika ada viewer)
            if viewers > 0:
                frame_out = frame_resized.copy()
                self._draw_overlay(frame_out, tracks)
                ok, jpeg = cv2.imencode(
                    ".jpg", frame_out,
                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
                )
                if ok:
                    with self.lock:
                        self.processed_jpeg = jpeg.tobytes()
                        self.processed_seq = seq
                        self.frames_processed += 1

            # 8. Tidur untuk menjaga FPS tetap 8
            elapsed = time.perf_counter() - start_time
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    # -------------------------------------------------------------------------
    # Overlay Gambar
    # -------------------------------------------------------------------------

    def _draw_overlay(self, frame, tracks):
        """Gambar bounding box dan timestamp pada frame."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(
            frame, f"LIVE | {timestamp} | {STREAM_FPS} FPS",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
        )

        for track in tracks:
            user_id = track.get("user_id")
            if not user_id:
                continue
            bbox = track.get("bbox", [])
            if len(bbox) != 4:
                continue

            x1, y1, x2, y2 = [int(v) for v in bbox]
            name = track.get("full_name") or "Unknown"
            score = float(track.get("confidence") or 0.0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, f"{name} {score:.2f}",
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA
            )

    # -------------------------------------------------------------------------
    # Thread 4: Reporter Loop — Kirim event deteksi ke backend
    # -------------------------------------------------------------------------

    def _reporter_loop(self):
        """
        Mengirim event ke backend secara asinkron.
        - Event kedaluwarsa (>60 detik) dibuang dengan log peringatan.
        - Gagal kirim diretry hingga MAX_EVENT_RETRIES kali.
        """
        while not self.stop_event.is_set():
            event = None
            with self.lock:
                if self.events:
                    event = self.events.popleft()

            if event is None:
                time.sleep(0.1)
                continue

            # Periksa kedaluwarsa
            age = time.time() - event.get("created_at", time.time())
            if age > EVENT_EXPIRY_SECONDS:
                print(
                    f"[WARN] Kamera {self.camera_id}: event '{event.get('user_id')}' "
                    f"dibuang, kedaluwarsa {age:.0f}s"
                )
                continue

            # Kirim event ke backend
            if self.event_callback:
                try:
                    self.event_callback(event["camera_id"], event, event["frame"])
                except Exception as e:
                    retries = event.get("retries", 0)
                    if retries < MAX_EVENT_RETRIES:
                        event["retries"] = retries + 1
                        with self.lock:
                            self.events.appendleft(event)  # Kembalikan ke depan antrian
                        print(
                            f"[WARN] Kamera {self.camera_id}: kirim event gagal "
                            f"(percobaan {retries + 1}/{MAX_EVENT_RETRIES}): {e}"
                        )
                        time.sleep(1.0)
                    else:
                        print(
                            f"[ERROR] Kamera {self.camera_id}: event dibuang setelah "
                            f"{MAX_EVENT_RETRIES}x gagal: {e}"
                        )
