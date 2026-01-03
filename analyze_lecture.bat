@echo off
REM Windows batch file to easily run lecture analysis
REM Usage: analyze_lecture.bat <audio_file> [model_size]

if "%1"=="" (
    echo Usage: analyze_lecture.bat ^<audio_file^> [model_size]
    echo Example: analyze_lecture.bat lecture.mp4 base
    echo.
    echo Model sizes: tiny, base, small, medium, large
    exit /b 1
)

set AUDIO_FILE=%1
set MODEL_SIZE=%2

if "%MODEL_SIZE%"=="" set MODEL_SIZE=base

echo Running Lecture Speech Analysis...
echo Audio File: %AUDIO_FILE%
echo Model Size: %MODEL_SIZE%
echo.

python lecture_analyzer.py "%AUDIO_FILE%" %MODEL_SIZE%

if %ERRORLEVEL% EQU 0 (
    echo.
    echo Analysis completed successfully!
) else (
    echo.
    echo Analysis failed. Please check the error messages above.
)

pause


