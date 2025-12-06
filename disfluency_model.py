# speech_disfluency_app/disfluency_model.py
import torch
import difflib
from transformers import T5ForConditionalGeneration, T5Tokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# DISCO 폴더 안에 있는 모델 경로
MODEL_PATH = "models/final"

# 모델 / 토크나이저 로드 (프로세스 시작 시 1번만)
_t5_model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
_t5_tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)


def correct(text: str) -> str:
    """디플루언트 문장을 플루언트 문장으로 정제"""
    inp = f"disfluency_correction: {text}"
    inputs = _t5_tokenizer(
        inp,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(DEVICE)
    outputs = _t5_model.generate(
        **inputs,
        max_length=128,
        num_beams=4,
    )
    return _t5_tokenizer.decode(outputs[0], skip_special_tokens=True)


def token_diff(orig: str, clean: str):
    """원문 vs 정제문 토큰 차이 계산"""
    orig_tokens = orig.split()
    clean_tokens = clean.split()

    sm = difflib.SequenceMatcher(a=orig_tokens, b=clean_tokens)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        diffs.append({
            "tag": tag,
            "orig_tokens": orig_tokens[i1:i2],
            "clean_tokens": clean_tokens[j1:j2],
            "orig_idx": (i1, i2),
            "clean_idx": (j1, j2),
        })
    return diffs


def analyze_disfluency(text: str):
    """탐지 + 대체어 추천 결과 반환"""
    clean = correct(text)
    diffs = token_diff(text, clean)

    disfluencies = []
    substitutions = []

    for d in diffs:
        if d["tag"] == "delete" and d["orig_tokens"]:
            disfluencies.append(" ".join(d["orig_tokens"]))
        elif d["tag"] == "replace" and (d["orig_tokens"] or d["clean_tokens"]):
            substitutions.append((
                " ".join(d["orig_tokens"]),
                " ".join(d["clean_tokens"]),
            ))

    return {
        "original": text,
        "corrected": clean,
        "disfluencies": disfluencies,
        "substitutions": substitutions,
        "raw_diffs": diffs,
    }


def t5_disfluency_service(text: str):
    """앱에서 바로 호출할 입구 함수"""
    return analyze_disfluency(text)