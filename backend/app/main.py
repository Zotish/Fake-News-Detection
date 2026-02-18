import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .schemas import PredictRequest, PredictResponse
from .model_loader import FakeNewsPredictor
from .kb import KnowledgeBase
from .verify import word_by_word_match

app = FastAPI(title="Fake News Detector API", version="3.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor: FakeNewsPredictor | None = None
kb: KnowledgeBase | None = None

KB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "knowledge_base.csv")
MATCH_THRESHOLD = 0.72  # tune 0.65-0.85

# IMPORTANT:
# If your model output actually means probability(TRUE), set this to "TRUE"
# If it means probability(FAKE), set to "FAKE"
MODEL_PROB_MEANS = "TRUE"   # change to "TRUE" if needed


def model_to_label(prob: float):
    """
    Returns: model_label, model_confidence, probability_fake
    """
    p = float(prob)

    if MODEL_PROB_MEANS == "TRUE":
        p_true = p
        model_label = "TRUE" if p_true >= 0.5 else "FALSE"
        model_confidence = p_true if model_label == "TRUE" else 1.0 - p_true
        probability_fake = 1.0 - p_true
        return model_label, float(model_confidence), float(probability_fake)

    # default: model prob means FAKE
    p_fake = p
    model_label = "FALSE" if p_fake >= 0.5 else "TRUE"
    model_confidence = p_fake if model_label == "FALSE" else 1.0 - p_fake
    probability_fake = p_fake
    return model_label, float(model_confidence), float(probability_fake)


@app.on_event("startup")
def load_assets():
    global predictor, kb
    predictor = FakeNewsPredictor()
    kb = KnowledgeBase(KB_PATH)


@app.get("/health")
def health():
    return {"ok": True, "kb_loaded": kb is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    global predictor, kb

    text = req.text.strip()

    # 1) Model prediction
    p_model = float(predictor.predict_prob(text))
    model_label, model_conf, probability_fake = model_to_label(p_model)

    # 2) KB match (NOT_DETECTED rule stays same)
    m = kb.match(text)
    score = float(m["score"])
    matched_text = m["text"]
    matched_label = m["label"]  # kept for display only

    detected = score >= MATCH_THRESHOLD
    if not detected:
        return PredictResponse(
            label="NOT_DETECTED",
            confidence=round(score, 4),
            model_label=model_label,
            model_confidence=round(model_conf, 4),
            probability_fake=round(probability_fake, 4),
            detected_in_kb=False,
            match_score=round(score, 4),
            matched_text=None,
            matched_label=None,
            word_by_word_match=False,
            verified=False,
            reason=f"No close-enough match in knowledge_base.csv (threshold={MATCH_THRESHOLD}).",
            analysis={
                "best_match_preview": matched_text[:180] + ("..." if len(matched_text) > 180 else ""),
                "match_threshold": MATCH_THRESHOLD,
            },
        )

    # 3) Strict word-by-word match (input vs matched claim)
    wmatch = word_by_word_match(text, matched_text)

    # 4) FINAL = AND(model_label_is_true, wmatch)
    model_is_true = (model_label == "TRUE")
    final_is_true = bool(model_is_true and wmatch)

    final_label = "TRUE" if final_is_true else "FALSE"

    # confidence (simple): if true, combine kb score & model confidence; if false, still provide a number
    combined = max(0.0, min(1.0, score * model_conf))

    return PredictResponse(
        label=final_label,
        confidence=round(combined, 4),
        model_label=model_label,
        model_confidence=round(model_conf, 4),
        probability_fake=round(probability_fake, 4),
        detected_in_kb=True,
        match_score=round(score, 4),
        matched_text=matched_text,
        matched_label=matched_label,
        word_by_word_match=bool(wmatch),
        verified=bool(final_is_true),
        reason=None if final_is_true else "Final = AND(model_label==TRUE, word_by_word_match==True) => FALSE",
        analysis={
            "final_rule": "FINAL_TRUE = (model_label == TRUE) AND (word_by_word_match == True)",
            "model_is_true": model_is_true,
            "word_by_word_match": bool(wmatch),
            "final_is_true": final_is_true,
        },
    )
