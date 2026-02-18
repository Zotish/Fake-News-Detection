from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)

class PredictResponse(BaseModel):
    # final decision shown to user
    label: str                    # "TRUE" / "FALSE" / "NOT_DETECTED"
    confidence: float            # 0..1 (combined confidence)

    # model side
    model_label: str             # "TRUE"/"FALSE"
    model_confidence: float      # 0..1
    probability_fake: float      # 0..1 (informational)

    # KB matching
    detected_in_kb: bool
    match_score: float
    matched_text: Optional[str] = None
    matched_label: Optional[str] = None

    # verification
    word_by_word_match: bool
    verified: bool               # word match + model agrees with KB
    reason: Optional[str] = None

    # optional analysis/debug
    analysis: Dict[str, Any] = {}
