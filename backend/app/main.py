import os
import ssl
# pyrefly: ignore [missing-import]
import nltk
# pyrefly: ignore [missing-import]
from fastapi import FastAPI, HTTPException
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware

from .schemas import PredictRequest, PredictResponse
from .model_loader import FakeNewsPredictor
from .kb import KnowledgeBase
from .verify import word_by_word_match, semantic_match, load_sentence_model

app = FastAPI(title="Fake News Detector API", version="3.2.0")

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
    
    # Ensure NLTK data exists for semantic matching
    try:
        # Bypass SSL for Mac environments
        ssl._create_default_https_context = ssl._create_unverified_context
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        nltk.download('averaged_perceptron_tagger_eng', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('punkt', quiet=True)
    except Exception as e:
        print(f"Warning: NLTK download failed: {e}")

    predictor = FakeNewsPredictor()
    kb = KnowledgeBase(KB_PATH)

    # Preload sentence transformer model (avoids cold-start on first request)
    try:
        print("Loading sentence embedding model...")
        load_sentence_model()
        print("Sentence model loaded successfully.")
    except Exception as e:
        print(f"Warning: Sentence model load failed: {e}")



@app.get("/health")
def health():
    return {"ok": True, "kb_loaded": kb is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    global predictor, kb

    if predictor is None or kb is None:
        raise HTTPException(status_code=500, detail="Backend assets not initialized.")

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

    # 3) Verification: Strict Match + Semantic Match (Synonyms)
    wmatch = word_by_word_match(text, matched_text)
    smatch = semantic_match(text, matched_text, threshold=0.78) # Meaning check

    # 4) FINAL LOGIC (MEANING BASED)
    # If it's an EXACT match OR the meaning is significantly similar (synonyms), trust the KB label
    if wmatch or smatch:
        final_label = matched_label
        final_is_true = (final_label == "TRUE")
        reason = f"{'Exact' if wmatch else 'Semantic'} match found in Knowledge Base (Label: {matched_label})."
    else:
        # High similarity in KB but meaning or entities differ => Manipulation
        final_label = "FALSE"
        final_is_true = False
        reason = "Meaning mismatch or manipulation detected (important entities like names or context differ)."

    # confidence: if exact match, trust score; if partial, combine with model disagreement
    if wmatch:
        combined = round(score, 4)
    else:
        # If it's a partial match, we are confident it's fake if it deviates from a known true fact
        combined = round(max(score, model_conf), 4)

    return PredictResponse(
        label=final_label,
        confidence=combined,
        model_label=model_label,
        model_confidence=round(model_conf, 4),
        probability_fake=round(probability_fake, 4),
        detected_in_kb=True,
        match_score=round(score, 4),
        matched_text=matched_text,
        matched_label=matched_label,
        word_by_word_match=bool(wmatch),
        verified=bool(final_is_true),
        reason=reason,
        analysis={
            "final_rule": "IF (wmatch OR smatch) THEN KB_LABEL ELSE FALSE",
            "model_is_true": (model_label == "TRUE"),
            "word_by_word_match": bool(wmatch),
            "semantic_match": bool(smatch),
            "final_is_true": final_is_true,
        },
    )
