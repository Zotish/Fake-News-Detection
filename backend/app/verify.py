import re
from typing import List
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

STOPWORDS = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were",
    "to", "of", "in", "on", "at", "for", "it", "he", "she",
    "they", "his", "her", "their", "that", "this"
}

# =========================
# 1️⃣ STRICT WORD MATCH (OLD BEHAVIOUR - DO NOT CHANGE)
# =========================

def strict_tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    return words

def word_by_word_match(a: str, b: str) -> bool:
    """
    STRICT MATCH (unchanged behaviour)
    Same words, same order.
    """
    wa = strict_tokenize(a)
    wb = strict_tokenize(b)
    return wa == wb


# =========================
# 2️⃣ EXTRA SEMANTIC MATCH (NEW FUNCTION)
# =========================

def semantic_tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    words = [w for w in words if w not in STOPWORDS]
    words = [lemmatizer.lemmatize(w) for w in words]
    return words

def get_synonyms(word: str):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name().lower().replace("_", " "))
    return synonyms

def words_similar(w1: str, w2: str):
    if w1 == w2:
        return True
    syn1 = get_synonyms(w1)
    syn2 = get_synonyms(w2)
    if w1 in syn2 or w2 in syn1:
        return True
    if syn1.intersection(syn2):
        return True
    return False

def semantic_match(a: str, b: str, threshold: float = 0.80) -> bool:
    """
    Extra meaning-based similarity (does NOT affect final result)
    """
    wa = semantic_tokenize(a)
    wb = semantic_tokenize(b)

    if not wa or not wb:
        return False

    match_count = 0
    for w in wa:
        for w2 in wb:
            if words_similar(w, w2):
                match_count += 1
                break

    similarity = match_count / max(len(wa), len(wb))
    return similarity >= threshold
