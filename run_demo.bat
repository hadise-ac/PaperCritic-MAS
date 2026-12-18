@echo off
chcp 65001 >nul
if not exist "venv\Scripts\activate.bat" (
    python -m venv venv
    call venv\Scripts\activate.bat
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate.bat
)
if not exist ".env" copy .env.example .env >nul
streamlit run app.py
pause
