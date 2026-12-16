@echo off
cd /d "%~dp0"
if not exist "artifacts\best_convnext_leafsignal_v5.pth" (
    if exist "%USERPROFILE%\Downloads\best_convnext_leafsignal_v5.pth" (
        echo Copying your downloaded V5 model into artifacts...
        copy /Y "%USERPROFILE%\Downloads\best_convnext_leafsignal_v5.pth" "artifacts\best_convnext_leafsignal_v5.pth" >nul
    )
)
if not exist "artifacts\best_convnext_leafsignal_v5.pth" (
    echo Copy best_convnext_leafsignal_v5.pth into the artifacts folder, then try again.
    pause
    exit /b 1
)
if not exist "artifacts\best_v7_crop_efficientnet_b0.pth" (
    echo Missing V7 crop checkpoint. Re-extract the V8 ZIP.
    pause
    exit /b 1
)
if not exist "artifacts\best_v8_disease_efficientnet_b0.pth" (
    echo Missing V8 disease checkpoint. Re-extract the V8 ZIP.
    pause
    exit /b 1
)
if not exist "%LocalAppData%\LeafSignal_venv\Scripts\python.exe" (
    echo LeafSignal environment not found. Follow setup in README.md.
    pause
    exit /b 1
)
echo Open http://127.0.0.1:5000 after the server starts.
echo Keep this window open. Press Ctrl+C to stop the server.
"%LocalAppData%\LeafSignal_venv\Scripts\python.exe" app.py
pause
