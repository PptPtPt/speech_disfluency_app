# speech_disfluency_app/stt_whisper.py
import whisper

# tiny / base / small / medium / large 중 택1
# 처음엔 small 정도 추천 (속도/성능 중간)
_WHISPER_MODEL = whisper.load_model("small")


def speech_to_text(audio_path: str, language: str = "en") -> str:
    """
    audio_path: .wav / .mp3 파일 경로
    language: 음성 언어 (영어면 "en")
    """
    result = _WHISPER_MODEL.transcribe(audio_path, language=language)
    return result["text"]
