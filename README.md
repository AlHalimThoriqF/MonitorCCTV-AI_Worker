# MonitorCCTV AI Worker

**AI Worker** adalah komponen kecerdasan inti dari sistem MonitorCCTV. Layanan ini merupakan servis Python berperforma tinggi yang dirancang untuk menangani pengambilan stream RTSP secara real-time, pengenalan wajah biometrik, dan deteksi keaktifan (liveness detection).

---

## Fitur Utama

- **Optimasi Ingesti RTSP**: Penanganan stream dengan latensi rendah menggunakan OpenCV dengan opsi penangkapan FFmpeg khusus (transport TCP, flag no-buffer).
- **Pengenalan Wajah**: Didukung oleh **InsightFace** (model Buffalo_SC) untuk verifikasi identitas yang cukup akurat dan cepat.
- **Deteksi Keaktifan (Liveness)**: Analisis liveness challenge-response terintegrasi untuk pendaftaran dan verifikasi pengguna yang aman.
- **Streaming Proxy MJPEG**: Mengalirkan ulang stream RTSP sebagai MJPEG untuk integrasi mudah dengan frontend berbasis web.
- **Sinkronisasi Otomatis**: Secara berkala mensinkronkan konfigurasi kamera dan embedding identitas yang dikenal dari API Backend.
- **Pelaporan Real-time**: Secara otomatis melaporkan identitas yang terdeteksi dan snapshot ke backend pusat untuk log dan peringatan.

---

## Stack Teknis

- **Framework**: [FastAPI](https://fastapi.tiangolo.com/) (API Asinkron)
- **Computer Vision**: [OpenCV](https://opencv.org/) (FFmpeg backend)
- **AI Engine**: [InsightFace](https://github.com/deepinsight/insightface) / [ONNX Runtime](https://onnxruntime.ai/)
- **Penanganan Data**: [NumPy](https://numpy.org/)
- **Komunikasi**: [Requests](https://requests.readthedocs.io/) (Interaksi Backend)

---

## Prasyarat

- **Python**: 3.10 atau lebih tinggi
- **FFmpeg**: Terinstal dan tersedia dalam PATH sistem
- **Jaringan**: Akses ke API Backend dan URL kamera RTSP

---

## Instalasi & Persiapan

1. **Masuk ke direktori**:
   ```bash
   cd ai_worker
   ```

2. **Buat virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

3. **Instal dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Konfigurasi Lingkungan**:
   Buat file `.env` di direktori `ai_worker` (lihat bagian [Konfigurasi](#konfigurasi)).

5. **Jalankan layanan**:
   ```bash
   python main.py
   ```

---

## Konfigurasi

AI Worker menggunakan variabel lingkungan untuk konfigurasi. Anda dapat mengaturnya di file `.env`:

| Variabel | Deskripsi | Default |
| :--- | :--- | :--- |
| `BACKEND_URL` | URL dari API Backend pusat | `http://127.0.0.1:8000` |
| `INTERNAL_API_KEY` | Kunci rahasia bersama untuk autentikasi worker-ke-backend | `secret_worker_key_123` |
| `FACE_SIMILARITY_THRESHOLD` | Ambang batas kepercayaan untuk pengenalan wajah | `0.45` |
| `CAMERA_REFRESH_INTERVAL` | Interval sinkronisasi daftar kamera (detik) | `300` |
| `PROCESSING_INTERVAL` | Interval tidur loop pemantauan utama | `5` |

---

## Referensi API

### Kesehatan & Status
- **`GET /health`**: Mengembalikan status layanan dan status pemuatan mesin AI.

### Pendaftaran & Biometrik
- **`POST /analyze-liveness`**: Menganalisis frame untuk liveness selama pendaftaran.
  - **Payload**: `{"frame": "base64...", "challenge": "head_up/down/etc"}`
- **`POST /extract-embeddings`**: Mengekstrak embedding biometrik dari gambar.
  - **Payload**: `{"frame": "base64..."}`

### Kamera & Streaming
- **`GET /check-camera`**: Memvalidasi apakah URL RTSP dapat dijangkau.
  - **Params**: `rtsp_url`
- **`GET /stream/{camera_id}`**: Melakukan proxy stream kamera sebagai MJPEG.
  - **Params**: `rtsp_url` (opsional), `detect` (boolean)

---

## Ikhtisar Arsitektur

AI Worker beroperasi menggunakan arsitektur **Multi-Threaded Pipeline**:

1.  **Main Loop**: Mengelola siklus hidup pipeline kamera dan memperbarui data dari backend secara berkala.
2.  **Engine Runtime**: Singleton yang dimuat secara lazy untuk mengelola model InsightFace dan embedding wajah.
3.  **Camera Pipelines**: Setiap kamera berjalan di thread khususnya sendiri untuk:
    -   Terus menangkap frame terbaru (membuang frame lama).
    -   Memproses frame untuk deteksi dan pengenalan wajah.
    -   Mengelola buffer JPEG internal untuk streaming proxy.
4.  **Event Reporter**: Callback asinkron yang mengirimkan hasil pengenalan ke API Backend tanpa memblokir loop penangkapan.

---

## Keamanan

Komunikasi antara AI Worker dan Backend diamankan melalui header `X-API-KEY` menggunakan `INTERNAL_API_KEY`. Pastikan kunci ini konsisten di kedua layanan.

---

## Struktur File dan Detail Komponen

Berikut adalah rincian fungsi dan peran setiap file dalam sistem AI Worker:

### 1. main.py
*   **Fungsi**: Titik masuk utama aplikasi yang menjalankan API server menggunakan FastAPI.
*   **Peran dalam Sistem**: Menghubungkan Backend API dengan mesin AI internal dan menyediakan endpoint untuk pendaftaran, verifikasi, serta streaming.
*   **Dependensi**: `fastapi`, `uvicorn`, `requests`, `cv2`, `threading`.
*   **Hubungan dengan File Lain**: Menggunakan `RTSPManager` dari `rtsp/manager.py` dan `RecognitionEngine` dari `recognition/engine.py`.
*   **Data Diterima**: Konfigurasi dari `config.py`, data kamera/embedding dari Backend API, frame base64 dari client.
*   **Data Dikirim**: JSON status, hasil ekstraksi embedding, stream MJPEG, dan hasil deteksi ke Backend API.

### 2. config.py
*   **Fungsi**: Pusat konfigurasi global yang membaca variabel lingkungan (.env).
*   **Peran dalam Sistem**: Mengatur alamat backend, kunci API, dan parameter dasar mesin AI.
*   **Dependensi**: `os`, `python-dotenv`.
*   **Hubungan dengan File Lain**: Diimpor oleh hampir seluruh modul untuk mendapatkan konfigurasi.
*   **Data Diterima**: Environment variables (.env).
*   **Data Dikirim**: Nilai konfigurasi ke modul lain.

### 3. recognition/engine.py
*   **Fungsi**: Implementasi AI untuk deteksi wajah, pengenalan wajah, dan deteksi keaktifan (liveness).
*   **Peran dalam Sistem**: Melakukan komputasi berat (inference) menggunakan model InsightFace.
*   **Dependensi**: `insightface`, `numpy`, `opencv-python`.
*   **Hubungan dengan File Lain**: Dipanggil oleh `main.py` dan `rtsp/pipeline.py`.
*   **Data Diterima**: Frame gambar (numpy array), challenge string, daftar embedding wajah.
*   **Data Dikirim**: Koordinat wajah (bbox), ID pengguna, skor kepercayaan, dan hasil analisis liveness.

### 4. rtsp/manager.py
*   **Fungsi**: Pengelola siklus hidup banyak kamera secara bersamaan.
*   **Peran dalam Sistem**: Mengatur inisialisasi dan penghentian `CameraPipeline` untuk setiap kamera yang aktif.
*   **Dependensi**: `threading`.
*   **Hubungan dengan File Lain**: Menginisialisasi `CameraPipeline` di `rtsp/pipeline.py`.
*   **Data Diterima**: Daftar kamera dari backend via `main.py`.
*   **Data Dikirim**: Objek pipeline atau frame terbaru ke modul pemanggil.

### 5. rtsp/pipeline.py
*   **Fungsi**: Pengelola alur data satu kamera tertentu, dari penangkapan frame hingga pemrosesan AI.
*   **Peran dalam Sistem**: Menjalankan thread terpisah (Reader, Processor, Reporter) untuk memastikan performa real-time.
*   **Dependensi**: `cv2`, `numpy`, `threading`.
*   **Hubungan dengan File Lain**: Menggunakan `FaceTracker` dari `tracking/tracker.py` dan `RecognitionEngine` untuk analisis frame.
*   **Data Diterima**: URL RTSP dan fungsi callback pelaporan.
*   **Data Dikirim**: Frame teranotasi (MJPEG) dan event deteksi wajah ke backend.

### 6. rtsp/config.py
*   **Fungsi**: Parameter teknis khusus untuk pipeline video.
*   **Peran dalam Sistem**: Mengatur FPS streaming, resolusi pemrosesan, dan timeout koneksi RTSP.
*   **Dependensi**: Tidak ada.
*   **Hubungan dengan File Lain**: Digunakan oleh `rtsp/pipeline.py` dan `rtsp/manager.py`.
*   **Data Diterima**: Nilai statis atau variabel lingkungan.
*   **Data Dikirim**: Parameter numerik teknis ke modul pipeline.

### 7. rtsp/utils.py
*   **Fungsi**: Utilitas pembantu untuk manipulasi URL RTSP.
*   **Peran dalam Sistem**: Menyediakan variasi URL (TCP/UDP) jika koneksi utama gagal.
*   **Dependensi**: Tidak ada.
*   **Hubungan dengan File Lain**: Digunakan oleh `rtsp/manager.py` dan `rtsp/pipeline.py`.
*   **Data Diterima**: String URL RTSP mentah.
*   **Data Dikirim**: List kandidat URL RTSP.

### 8. tracking/tracker.py
*   **Fungsi**: Melacak wajah antar frame menggunakan algoritma IoU (Intersection over Union).
*   **Peran dalam Sistem**: Menstabilkan ID wajah dan mencegah hasil pengenalan yang terputus-putus pada video.
*   **Dependensi**: `numpy`.
*   **Hubungan dengan File Lain**: Digunakan di dalam `rtsp/pipeline.py`.
*   **Data Diterima**: Daftar bounding box hasil deteksi AI.
*   **Data Dikirim**: Daftar objek pelacakan (Track) yang berisi identitas yang stabil.

---
