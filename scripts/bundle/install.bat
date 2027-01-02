@echo off
rem Installs Panoscope into this folder and nowhere else. To remove it, delete the folder.
cd /d "%~dp0"
py -3 -c "import sys; sys.exit(sys.version_info < (3, 12))" || (echo Panoscope needs Python 3.12 or newer, from https://www.python.org/downloads/ & pause & exit /b 1)
echo Installing. This downloads other open-source packages and can take some minutes.
py -3 -m venv .venv || (pause & exit /b 1)
for %%f in (program\panoscope-*.whl) do .venv\Scripts\python -m pip install -q "%%f[app,agent,export,spatial]" || (echo It did not install. The lines above say why. & pause & exit /b 1)
echo Installed. To talk with the AI, make a file called .env in this folder with the line ANTHROPIC_API_KEY=your-key
echo For faster paper searches, add the line NCBI_API_KEY=your-key. The guide says more.
type program\start.bat > "Open Panoscope.bat"
echo Next time, double-click "Open Panoscope" in this folder. It opens now.
call "Open Panoscope.bat"
