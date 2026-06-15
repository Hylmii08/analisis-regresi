@echo off
title Setup - Prediksi Kelulusan Siswa SMA
color 0A

echo ============================================================
echo   SETUP OTOMATIS
echo   Prediksi Tingkat Kelulusan Siswa SMA
echo ============================================================
echo.

:: Cek Python
echo [1] Mengecek Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Python belum terinstall!
    echo Silakan download di: https://www.python.org/downloads/
    echo PENTING: Centang "Add Python to PATH" saat install
    echo.
    pause
    exit /b 1
)

python --version
echo [OK] Python ditemukan!
echo.

:: Install library
echo [2] Menginstall library yang diperlukan...
echo     (Proses ini butuh koneksi internet, mohon tunggu...)
echo.
pip install pandas numpy matplotlib seaborn scikit-learn scipy openpyxl tabulate -q

if %errorlevel% neq 0 (
    echo [ERROR] Gagal install library. Cek koneksi internet!
    pause
    exit /b 1
)

echo [OK] Semua library berhasil diinstall!
echo.

:: Jalankan program
echo [3] Menjalankan program analisis...
echo ============================================================
echo.
python -X utf8 main.py

echo.
echo ============================================================
echo   SELESAI! Cek folder OUTPUT untuk melihat hasil grafik.
echo ============================================================
pause
