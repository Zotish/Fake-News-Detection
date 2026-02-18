import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ALIAS_TEXT = {"text", "sentence", "claim", "news", "content", "statement"}
ALIAS_LABEL = {"label", "truth", "is_true", "target", "class"}

class KnowledgeBase:
    def __init__(self, csv_path: str):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"knowledge_base.csv not found at: {csv_path}")

        # Try normal read first
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            # Fallback: no header
            df = pd.read_csv(csv_path, header=None)

        # If header=None resulted in integer columns, assume 2 columns: text,label
        if all(isinstance(c, int) for c in df.columns):
            if df.shape[1] < 2:
                raise ValueError("knowledge_base.csv must have at least 2 columns (text,label)")
            df = df.iloc[:, :2].copy()
            df.columns = ["text", "label"]

        # Normalize headers: lowercase + strip spaces
        df.columns = [str(c).strip().lower() for c in df.columns]

        # Find best matching columns by alias sets
        text_col = None
        label_col = None

        for c in df.columns:
            if c in ALIAS_TEXT:
                text_col = c
            if c in ALIAS_LABEL:
                label_col = c

        # Extra: common variants like " text " or "Label "
        if text_col is None:
            for c in df.columns:
                if c.replace(" ", "") in ALIAS_TEXT:
                    text_col = c
                    break

        if label_col is None:
            for c in df.columns:
                if c.replace(" ", "") in ALIAS_LABEL:
                    label_col = c
                    break

        if text_col is None or label_col is None:
            # Show helpful preview
            preview = df.head(2).to_dict(orient="records")
            raise ValueError(
                "knowledge_base.csv must have columns: text,label (or aliases like sentence/claim + label).\n"
                f"Found columns: {list(df.columns)}\n"
                f"Preview rows: {preview}"
            )

        df = df[[text_col, label_col]].copy()
        df.columns = ["text", "label"]

        # Clean
        df["text"] = df["text"].astype(str).fillna("")
        df["label"] = df["label"].astype(str).fillna("").str.upper().str.strip()

        # Normalize label values (accept many formats)
        # TRUE/FALSE expected
        def norm_label(x: str) -> str:
            x = (x or "").strip().upper()
            if x in {"1", "TRUE", "REAL", "YES", "CORRECT"}:
                return "TRUE"
            if x in {"0", "FALSE", "FAKE", "NO", "WRONG"}:
                return "FALSE"
            return x

        df["label"] = df["label"].apply(norm_label)

        # Remove empty texts
        df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
        if df.empty:
            raise ValueError("knowledge_base.csv has no valid rows (empty after cleaning).")

        self.df = df
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=50000
        )
        self.matrix = self.vectorizer.fit_transform(self.df["text"].tolist())

    def match(self, query: str):
        q = (query or "").strip()
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])

        row = self.df.iloc[best_idx]
        return {
            "score": best_score,
            "text": str(row["text"]),
            "label": str(row["label"]),
        }
