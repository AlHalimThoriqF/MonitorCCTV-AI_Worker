# Pastikan venv ada
if (!(Test-Path "venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
}

# Aktifkan venv
.\venv\Scripts\Activate.ps1

# Install requirements jika belum
Write-Host "Checking requirements..."
pip install -r requirements.txt

# Jalankan worker
Write-Host "Starting AI Worker..."
python main.py
