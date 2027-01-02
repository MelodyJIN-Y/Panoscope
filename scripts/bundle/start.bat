@echo off
cd /d "%~dp0"
set "PANOSCOPE_DATA_ROOT=%CD%\data"
set "PANOSCOPE_CONTEXT_DIR=%CD%\my_notes_and_decisions"
set "PANOSCOPE_REFERENCE_DIR=%CD%\downloaded_lists"
.venv\Scripts\panoscope run
pause
