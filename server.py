# speech_disfluency_app/server.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import tempfile
import shutil

from pipeline import process_audio
from disfluency_model import t5_disfluency_service

app = FastAPI()

@app.post("/analyze_text")
async def analyze_text_endpoint(text: str):
    """
    텍스트 입력 → 이상발화 분석
    """
    res = t5_disfluency_service(text)
    return JSONResponse(res)

@app.post("/analyze_audio")
async def analyze_audio_endpoint(file: UploadFile = File(...)):
    """
    오디오 업로드 → STT → 이상발화 분석
    """
    # 업로드 파일을 임시 wav 파일로 저장
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    result = process_audio(tmp_path, language="en")
    return JSONResponse(result)
