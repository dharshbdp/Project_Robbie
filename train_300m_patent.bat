@echo off
cd /d "%~dp0"
echo ===================================================================
echo   Project Robbie - Robbie-300M Patent & Novelty SFT Fine-Tuning
echo   Hardware Guard: <= 4.8 GB VRAM (PyTorch Adafactor + FP16 AMP)
echo ===================================================================
.venv\Scripts\python.exe -u scripts\train_300m_patent.py %*
