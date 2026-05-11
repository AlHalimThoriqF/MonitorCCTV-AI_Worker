# ai_worker/rtsp/utils.py
from urllib.parse import urlparse, urlunparse

def _candidate_urls(rtsp_url: str):
    """
    Hasilkan URL RTSP dengan transport TCP.

    Hanya mengembalikan 1 URL agar setiap percobaan koneksi
    tidak membutuhkan 90 detik (3 kandidat × 30s timeout FFMPEG).
    Jika gagal, exponential backoff di _reader_loop akan menangani retry.
    """
    parsed = urlparse(rtsp_url)
    if parsed.scheme not in ("rtsp", "rtsps"):
        return [rtsp_url]

    # Khusus kamera SDP (seperti IP Webcam Android)
    # Gunakan port 8080 hanya jika port tidak ditentukan
    if parsed.path.endswith(".sdp") and not parsed.port:
        netloc = parsed.hostname or parsed.netloc
        if parsed.username:
            auth = parsed.username
            if parsed.password:
                auth = f"{auth}:{parsed.password}"
            netloc = f"{auth}@{netloc}"
        return [urlunparse(parsed._replace(netloc=f"{netloc}:8080"))]

    # Hanya TCP — paling stabil dan kompatibel dengan firewall
    return [rtsp_url]
