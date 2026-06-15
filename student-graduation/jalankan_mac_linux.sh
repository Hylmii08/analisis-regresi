#!/bin/bash
echo "============================================================"
echo "  SETUP OTOMATIS - Prediksi Kelulusan Siswa SMA"
echo "============================================================"

# Cek Python
echo "[1] Mengecek Python..."
if command -v python3 &>/dev/null; then
    python3 --version
    PYTHON=python3
elif command -v python &>/dev/null; then
    python --version
    PYTHON=python
else
    echo "[ERROR] Python belum terinstall!"
    echo "Mac: brew install python3"
    echo "Ubuntu: sudo apt install python3 python3-pip"
    exit 1
fi
echo "[OK] Python ditemukan!"

# Install library
echo ""
echo "[2] Install library..."
$PYTHON -m pip install pandas numpy matplotlib seaborn scikit-learn scipy openpyxl tabulate -q
echo "[OK] Library terinstall!"

# Jalankan
echo ""
echo "[3] Menjalankan program..."
echo "============================================================"
$PYTHON main.py

echo ""
echo "============================================================"
echo "  SELESAI! Cek folder output/ untuk melihat grafik."
echo "============================================================"
