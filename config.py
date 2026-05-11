import os
from dotenv import load_dotenv

load_dotenv()

# Backend Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "secret_worker_key_123")
API_KEY = os.getenv("API_KEY", "") # For future auth

# AI Configuration
FACE_MODEL_NAME = os.getenv("FACE_MODEL_NAME", "buffalo_sc") # Using small model for speed
FACE_SIMILARITY_THRESHOLD = float(os.getenv("FACE_SIMILARITY_THRESHOLD", 0.45))

# Camera refresh interval (seconds)
# Default is 300 seconds (5 minutes)
CAMERA_REFRESH_INTERVAL = int(os.getenv("CAMERA_REFRESH_INTERVAL", 300))

# Processing interval (seconds)
# Default is 5 seconds (interval between processing loops)
PROCESSING_INTERVAL = float(os.getenv("PROCESSING_INTERVAL", 5.0))
