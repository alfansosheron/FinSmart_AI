@echo off
cd /d "%~dp0"

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m streamlit run app.py
) else if exist "C:\Users\Lenovo\.gemini\antigravity\scratch\finsmart-ai\.venv\Scripts\python.exe" (
    "C:\Users\Lenovo\.gemini\antigravity\scratch\finsmart-ai\.venv\Scripts\python.exe" -m streamlit run app.py
) else (
    python -m streamlit run app.py
)

pause
