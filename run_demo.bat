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

if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    echo [general]> "%USERPROFILE%\.streamlit\credentials.toml"
    echo email="" >> "%USERPROFILE%\.streamlit\credentials.toml"
)

python -m streamlit run app.py --server.headless true
pause