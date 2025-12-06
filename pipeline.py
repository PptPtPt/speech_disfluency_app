# speech_disfluency_app/pipeline.py
from stt_whisper import speech_to_text
from disfluency_model import t5_disfluency_service


def process_audio(audio_path: str, language: str = "en"):
    """
    1) 음성 파일을 STT로 텍스트로 변환
    2) T5 이상발화 모델로 분석

    return:
      {
        "raw_text": STT 출력,
        "corrected": 정제된 문장,
        "disfluencies": 이상발화 토큰 목록,
        "substitutions": (원래 → 추천표현) 목록
      }
    """
    raw_text = speech_to_text(audio_path, language=language)
    analysis = t5_disfluency_service(raw_text)

    return {
        "raw_text": raw_text,
        "corrected": analysis["corrected"],
        "disfluencies": analysis["disfluencies"],
        "substitutions": analysis["substitutions"],
    }
