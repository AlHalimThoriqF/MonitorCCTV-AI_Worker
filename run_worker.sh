#!/bin/bash

# Pastikan venv ada
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Aktifkan venv
source venv/bin/activate

# Install requirements jika belum
echo "Checking requirements..."
pip install -r requirements.txt

# Jalankan worker
echo "Starting AI Worker..."
python3 main.py
