@echo off
rem Starts Astrix in the background with a tray icon (bottom-right, near the clock).
cd /d "%~dp0"
start "" "venv-voice\Scripts\pythonw.exe" -m astrix.tray
