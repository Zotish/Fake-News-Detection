# pyrefly: ignore [missing-import]
import numpy as np

def sigmoid_to_probs(yhat) -> float:
    """
    Handles model outputs that might be:
    - scalar
    - [[p]] shape
    - logits or probabilities
    Assumes binary classification.
    """
    arr = np.array(yhat).astype("float32")

    # squeeze to scalar if possible
    val = float(np.squeeze(arr))

    # If model outputs logits (can be <0 or >1), convert using sigmoid heuristic.
    # If it's already in [0,1], keep it.
    if val < 0.0 or val > 1.0:
        # sigmoid
        val = 1.0 / (1.0 + np.exp(-val))

    # clamp
    val = max(0.0, min(1.0, val))
    return val

