# ai_worker/rtsp/manager.py
import threading
import cv2
from .pipeline import CameraPipeline
from .utils import _candidate_urls


class RTSPManager:
    def __init__(self):
        self.pipelines = {}
        self.engine_provider = None
        self.event_callback = None
        self.lock = threading.Lock()

    def set_event_callback(self, event_callback):
        self.event_callback = event_callback
        with self.lock:
            for pipeline in self.pipelines.values():
                pipeline.event_callback = event_callback

    def set_engine_provider(self, engine_provider):
        self.engine_provider = engine_provider
        with self.lock:
            for pipeline in self.pipelines.values():
                pipeline.engine_provider = engine_provider

    def ensure_reader(self, camera_id, rtsp_url):
        camera_id = str(camera_id)
        with self.lock:
            pipeline = self.pipelines.get(camera_id)
            if pipeline is None:
                pipeline = CameraPipeline(camera_id, rtsp_url, self.engine_provider, self.event_callback)
                self.pipelines[camera_id] = pipeline
            else:
                pipeline.update(rtsp_url, self.engine_provider)
            return pipeline

    def prime_cameras(self, cameras):
        active_ids = set()
        for cam in cameras:
            camera_id = cam.get("id")
            rtsp_url = cam.get("rtsp_url")
            if camera_id is None or not rtsp_url:
                continue
            active_ids.add(str(camera_id))
            self.ensure_reader(camera_id, rtsp_url)

        with self.lock:
            stale_ids = [cid for cid in self.pipelines if cid not in active_ids]
            for cid in stale_ids:
                self.pipelines.pop(cid).stop()

    def get_frame(self, camera_id, rtsp_url=None):
        pipeline = self.ensure_reader(camera_id, rtsp_url) if rtsp_url else self._get_pipeline(camera_id)
        if pipeline is None:
            return False, None
        return pipeline.get_latest_frame()

    def wait_frame(self, camera_id, rtsp_url, timeout=2):
        pipeline = self.ensure_reader(camera_id, rtsp_url)
        return pipeline.get_latest_frame()

    def wait_jpeg(self, camera_id, rtsp_url, detect=False, after_seq=-1, timeout=2):
        """Menunggu frame MJPEG yang sudah diproses."""
        pipeline = self.ensure_reader(camera_id, rtsp_url)
        return pipeline.wait_jpeg(after_seq=after_seq, timeout=timeout)

    def set_viewer_mode(self, camera_id, detect=False, active=True):
        pipeline = self._get_pipeline(camera_id)
        if pipeline is not None:
            pipeline.set_viewer_mode(active=active)

    def check_camera(self, rtsp_url, timeout=10):
        """
        Memeriksa apakah URL RTSP dapat dijangkau.
        Menggunakan flag untuk mencegah thread leak — thread lama yang
        masih berjalan tidak akan mengganggu karena `cap` akan dirilis
        setelah timeout oleh thread pemantau.
        """
        for candidate_url in _candidate_urls(rtsp_url):
            result = {"opened": False}
            cap = cv2.VideoCapture()
            done_ev = threading.Event()

            def _try_open(cap=cap, result=result, done_ev=done_ev):
                try:
                    cap.open(candidate_url, cv2.CAP_FFMPEG)
                    result["opened"] = cap.isOpened()
                except Exception:
                    result["opened"] = False
                finally:
                    done_ev.set()

            t = threading.Thread(target=_try_open, daemon=True)
            t.start()

            if done_ev.wait(timeout=timeout):
                # Thread selesai dalam waktu normal
                if result["opened"]:
                    cap.release()
                    return True
                else:
                    try:
                        cap.release()
                    except Exception:
                        pass
            else:
                # Timeout: lepaskan cap dari thread utama untuk menghindari resource leak
                print(f"[WARN] check_camera timeout untuk URL: {candidate_url}")
                try:
                    cap.release()
                except Exception:
                    pass

        return False

    def get_all_status(self):
        """Mengembalikan status diagnostik semua pipeline kamera yang aktif."""
        with self.lock:
            pipelines = list(self.pipelines.values())
        return [p.get_status() for p in pipelines]

    def release_all(self):
        with self.lock:
            pipelines = list(self.pipelines.values())
            self.pipelines = {}
        for pipeline in pipelines:
            pipeline.stop()

    def _get_pipeline(self, camera_id):
        with self.lock:
            return self.pipelines.get(str(camera_id))
