# ai_worker/rtsp/config.py

# Konfigurasi Deteksi & AI
AI_DETECT_EVERY_FRAMES = 4   # AI berjalan ~2x/detik pada 8 FPS (hemat CPU)
AI_WIDTH = 480               # Sedikit lebih kecil dari 512 untuk inference lebih cepat
MOTION_THRESHOLD = 3.5       # Lebih sensitif = deteksi lebih cepat saat ada gerak
RECOGNITION_COOLDOWN = 10.0  # Cache identitas 10 detik untuk drastis hemat CPU

# Konfigurasi Streaming
STREAM_FPS = 8
JPEG_QUALITY = 50            # Lebih rendah = encoding lebih cepat, bandwidth lebih kecil

# Konfigurasi Koneksi Kamera
CONNECT_TIMEOUT_MS = 5000   # timeout membuka koneksi (ms)
READ_TIMEOUT_MS   = 5000    # timeout membaca frame (ms)
MAX_BACKOFF        = 20.0   # maksimum jeda sebelum reconnect (detik)
INITIAL_BACKOFF    = 1.0    # jeda awal sebelum reconnect (detik)
