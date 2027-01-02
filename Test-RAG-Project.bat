@echo off
setlocal
cd /d "%~dp0"
title RAG Document Assistant - Test It Yourself

echo ============================================================
echo  RAG Document Assistant - one-file test and demo for Ragnar
echo ============================================================
echo.
echo This file will:
echo   1. Create a Python virtual environment (.venv) if needed
echo   2. Install the project requirements into it
echo   3. Run all automated tests
echo   4. Run the evaluation (TF-IDF vs embeddings vs hybrid)
echo   5. Ask 3 sample questions (including one refusal)
echo   6. Start the demo website for you to try in your browser
echo.
echo Nothing is uploaded, posted, or paid for. Everything is local.
echo.
pause

where py >nul 2>nul
if %errorlevel%==0 (
    set "PY=py"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PY=python"
    ) else (
        echo.
        echo ERROR: Python was not found on this laptop.
        echo Install Python 3.10 or newer from https://www.python.org/downloads/
        echo Tick "Add python.exe to PATH" during install, then run this file again.
        echo.
        pause
        exit /b 1
    )
)

echo.
echo Using Python:
%PY% --version
if errorlevel 1 goto :failed

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Creating virtual environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :failed
) else (
    echo.
    echo Virtual environment .venv already exists. Reusing it.
)

set "VPY=.venv\Scripts\python.exe"

echo.
echo Installing requirements (first run can take a few minutes) ...
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto :failed
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
"%VPY%" -m pip install -e .
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo  STEP 1 of 3: Automated tests
echo  Correct result: "37 passed"
echo ============================================================
"%VPY%" -m pytest -q
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo  STEP 2 of 3: Evaluation - 60 questions, 3 retrievers
echo  Correct result: 3 lines (tfidf / lsa / hybrid), then
echo  "(60 questions: 54 answerable + 6 refusal checks)"
echo ============================================================
"%VPY%" -m rag_assistant.cli evaluate
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo  STEP 3 of 3: Sample questions
echo ============================================================
echo.
echo Question 1: How many credit points is the RMIT Master of AI?
echo Look for: 192 credit points, citation [rmit_master_ai_structure.md#0],
echo           refused: False
echo.
"%VPY%" -m rag_assistant.cli ask "How many credit points is the RMIT Master of Artificial Intelligence?" --top-k 2
if errorlevel 1 goto :failed

echo.
echo Question 2: Can I use AI to complete an RMIT assessment?
echo Look for: citation [rmit_academic_integrity_ai.md#0], refused: False
echo.
"%VPY%" -m rag_assistant.cli ask "Can I use AI to complete an RMIT assessment?" --top-k 2
if errorlevel 1 goto :failed

echo.
echo Question 3: What is the best recipe for sourdough bread?
echo Look for: "Insufficient evidence" and refused: True
echo           (this is CORRECT - it must refuse, not guess)
echo.
"%VPY%" -m rag_assistant.cli ask "What is the best recipe for sourdough bread?"
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo  ALL CHECKS DONE. Now starting the demo website.
echo  Your browser should open http://127.0.0.1:8000/
echo  Try the sample question buttons there.
echo  To stop the demo: come back to this window and press Ctrl+C
echo ============================================================
echo.
pause
start "" http://127.0.0.1:8000/
"%VPY%" -m uvicorn rag_assistant.api:app --host 127.0.0.1 --port 8000
echo.
echo Demo stopped. You can close this window.
pause
exit /b 0

:failed
echo.
echo ============================================================
echo  SOMETHING FAILED above. Do not worry, nothing is broken.
echo  Take a screenshot of the error text and send it to Broski.
echo ============================================================
echo.
pause
exit /b 1
