import os
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import LSTM as KerasLSTM

from .utils import sigmoid_to_probs

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # backend/app -> backend
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "fake_news_model.h5")
TOKENIZER_PATH = os.path.join(MODELS_DIR, "tokenizer.pkl")

MAX_LEN = 300  # তোমার training seq len আলাদা হলে বদলাবে


class LSTMCompat(KerasLSTM):
    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)
        super().__init__(*args, **kwargs)


class FakeNewsPredictor:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        if not os.path.exists(TOKENIZER_PATH):
            raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")

        self.model = load_model(
            MODEL_PATH,
            custom_objects={"LSTM": LSTMCompat},
            compile=False
        )

        with open(TOKENIZER_PATH, "rb") as f:
            self.tokenizer = pickle.load(f)

    def preprocess(self, text: str) -> np.ndarray:
        text = (text or "").strip()
        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
        return padded

    def predict_prob(self, text: str) -> float:
        x = self.preprocess(text)
        yhat = self.model.predict(x, verbose=0)
        p = sigmoid_to_probs(yhat)
        return float(p)
