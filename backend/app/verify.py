import re
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import nltk
from typing import List, Optional
# pyrefly: ignore [missing-import]
from nltk.corpus import wordnet
# pyrefly: ignore [missing-import]
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

# =========================
# SENTENCE EMBEDDING MODEL
# =========================
_sentence_model = None

def load_sentence_model():
    """Load the sentence transformer model (called once at startup)"""
    global _sentence_model
    if _sentence_model is None:
        # pyrefly: ignore [missing-import]
        from sentence_transformers import SentenceTransformer
        _sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    return _sentence_model

def sentence_similarity(a: str, b: str) -> float:
    """
    Compute cosine similarity between two sentences using sentence embeddings.
    Returns a float between -1.0 and 1.0 (higher = more similar).
    """
    model = load_sentence_model()
    if model is None:
        return 1.0  # Fallback: assume similar if model not loaded
    embeddings = model.encode([a, b], convert_to_numpy=True)
    # Cosine similarity
    cos_sim = float(np.dot(embeddings[0], embeddings[1]) / 
                    (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])))
    return cos_sim

STOPWORDS = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were",
    "to", "of", "in", "on", "at", "for", "it", "he", "she",
    "they", "his", "her", "their", "that", "this"
}

# Time-related words grouped by meaning (words in SAME group are synonyms)
TIME_GROUPS = [
    {"current", "present", "now", "existing"},    # বর্তমান
    {"future", "upcoming", "next", "forthcoming"}, # ভবিষ্যৎ
    {"past", "former", "previous", "earlier"},     # অতীত
]
# Flat set of all time words (for quick lookup)
TIME_WORDS = set()
for _g in TIME_GROUPS:
    TIME_WORDS.update(_g)

# Days of the week (lowercase - matches CSV format)
DAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "mon", "tue", "wed", "thu", "fri", "sat", "sun"}

# Yes/No and Negation
POLARITY = {"yes", "no", "never", "not"}

# Number words (CSV has no digits, all numbers are written as words)
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
    "billion", "trillion", "half", "quarter", "dozen", "couple",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth",
}

# Title words that precede person names in news text
TITLE_WORDS = {
    "president", "senator", "governor", "secretary", "chairman", "chairwoman",
    "director", "minister", "representative", "mayor", "chancellor", "general",
    "admiral", "colonel", "judge", "justice", "chief", "ambassador", "king",
    "queen", "prince", "princess", "pope", "speaker", "leader", "commander",
    "attorney", "prosecutor", "sheriff", "officer", "adviser", "advisor",
    "economist", "analyst", "spokesman", "spokeswoman", "reporter",
}

# Known common words that should NOT be treated as names even after titles
NOT_NAMES = {
    "said", "told", "the", "a", "an", "of", "and", "or", "in", "on", "at",
    "for", "to", "is", "are", "was", "were", "has", "have", "had", "will",
    "would", "could", "should", "may", "might", "can", "shall", "that",
    "this", "with", "from", "by", "but", "if", "not", "no", "yes", "also",
    "s", "re", "ve", "t", "d", "ll", "elect", "office",
}


def extract_names_by_context(text: str) -> set:
    """
    Extract person/org names from lowercase text using title-based context.
    Since all text is lowercase, NNP POS tagging won't work.
    Instead, we look for words that follow title words like 'president', 'senator', etc.
    e.g., 'president donald trump' -> {'donald', 'trump'}
    """
    words = text.lower().split()
    names = set()

    for i, w in enumerate(words):
        if w in TITLE_WORDS:
            # Grab 1-3 words after the title as potential name parts
            for j in range(1, 4):
                if i + j < len(words):
                    candidate = re.sub(r"[^\w]", "", words[i + j])
                    if candidate and candidate not in NOT_NAMES and candidate not in TITLE_WORDS \
                       and candidate not in STOPWORDS and candidate not in DAYS \
                       and candidate not in NUMBER_WORDS and candidate not in POLARITY \
                       and candidate not in TIME_WORDS and len(candidate) > 1:
                        names.add(candidate)
                    else:
                        break  # Stop if we hit a non-name word

    return names


def extract_entities(text: str):
    """
    Extracts critical entities from news text.
    Designed for lowercase, no-digit, no-punctuation CSV data.
    """
    text_lower = (text or "").lower()
    words = re.findall(r"[^\W_]+", text_lower, flags=re.UNICODE)

    # 1. Number words (CSV has no digits - numbers written as words)
    numbers = sorted(w for w in words if w in NUMBER_WORDS)

    # 2. Days of the week
    days = sorted(w for w in words if w in DAYS)

    # 3. Yes/No / Negation polarity
    polarity = sorted(w for w in words if w in POLARITY)

    # 4. Person / Org names (context-based, since text is all lowercase)
    names = extract_names_by_context(text_lower)

    return {
        "numbers": numbers,
        "days": days,
        "polarity": polarity,
        "names": names,
    }


def fact_mismatch(a_entities, b_entities) -> bool:
    """
    Returns True if there is a factual mismatch in critical entities.
    Works with lowercase, no-digit CSV data.
    """
    # 1. Amount / Quantity change (number words differ)
    if a_entities["numbers"] != b_entities["numbers"]:
        return True

    # 2. Day change (friday -> saturday)
    if a_entities["days"] != b_entities["days"]:
        return True

    # 3. Yes/No polarity change
    if a_entities["polarity"] != b_entities["polarity"]:
        return True

    # 4. Person / Name change (trump -> obama)
    if a_entities["names"] != b_entities["names"]:
        return True

    return False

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

def get_wordnet_pos(word):
    """Map POS tag to first character lemmatize() accepts"""
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ,
                "N": wordnet.NOUN,
                "V": wordnet.VERB,
                "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def semantic_tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    words = [w for w in words if w not in STOPWORDS]
    # Lemmatize with POS tagging
    words = [lemmatizer.lemmatize(w, get_wordnet_pos(w)) for w in words]
    return words

def get_synonyms(word: str):
    synonyms = set()
    # Check all possible POS for synonyms
    for pos in [wordnet.NOUN, wordnet.VERB, wordnet.ADJ, wordnet.ADV]:
        for syn in wordnet.synsets(word, pos=pos):
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().lower().replace("_", " "))
    return synonyms

def words_similar(w1: str, w2: str):
    if w1 == w2:
        return True
    
    # 1. Simple synonym check
    syn1 = get_synonyms(w1)
    if w2 in syn1: return True
    
    syn2 = get_synonyms(w2)
    if w1 in syn2: return True
    
    # 2. Overlap check
    if syn1.intersection(syn2):
        return True
        
    return False

def get_antonyms(word: str):
    """Get all antonyms of a word from WordNet"""
    antonyms = set()
    for pos in [wordnet.NOUN, wordnet.VERB, wordnet.ADJ, wordnet.ADV]:
        for syn in wordnet.synsets(word, pos=pos):
            for lemma in syn.lemmas():
                for antonym in lemma.antonyms():
                    antonyms.add(antonym.name().lower().replace("_", " "))
    return antonyms

def _same_time_group(w1: str, w2: str) -> bool:
    """Check if two time words belong to the same synonym group"""
    for group in TIME_GROUPS:
        if w1 in group and w2 in group:
            return True
    return False

def words_opposite(w1: str, w2: str):
    """Check if two words are antonyms or incompatible time words"""
    if w1 == w2: return False
    
    # 1. Timeline Check: If both are time words but from DIFFERENT groups, they are incompatible
    #    e.g., current vs future = incompatible (different groups)
    #    e.g., current vs present = compatible (same group = synonyms)
    if w1 in TIME_WORDS and w2 in TIME_WORDS:
        return not _same_time_group(w1, w2)
    
    # 2. Antonym Check
    ant1 = get_antonyms(w1)
    if w2 in ant1: return True
    ant2 = get_antonyms(w2)
    if w1 in ant2: return True
    return False

def semantic_match(a: str, b: str, threshold: float = 0.70) -> bool:
    """
    3-Layer Verification:
      Layer 1: Fact Check (Names, Numbers, Days, Yes/No)
      Layer 2: Word-level antonym/synonym check
      Layer 3: Sentence-level meaning similarity (Sentence Embeddings)
    Returns FALSE if ANY layer detects a manipulation.
    """
    # ===== LAYER 1: FACT CHECK (Critical Entities) =====
    # Catches: Person change, Amount change, Day change, Yes/No change
    a_ents = extract_entities(a)
    b_ents = extract_entities(b)

    if fact_mismatch(a_ents, b_ents):
        return False

    # ===== LAYER 2: WORD-LEVEL CHECK (Antonyms & Synonyms) =====
    wa = semantic_tokenize(a)
    wb = semantic_tokenize(b)

    if not wa or not wb:
        return False

    match_count = 0
    antonym_found = False
    used_indices = set()

    for w in wa:
        for i, w2 in enumerate(wb):
            if i in used_indices: continue

            # Check for direct antonyms (Meaning Reversal)
            # Catches: Timeline change (current vs future) and word opposites (hard vs easy)
            if words_opposite(w, w2):
                antonym_found = True
                break

            if words_similar(w, w2):
                match_count += 1
                used_indices.add(i)
                break

        if antonym_found: break

    if antonym_found:
        return False

    word_similarity = match_count / max(len(wa), len(wb))
    if word_similarity < threshold:
        return False

    # ===== LAYER 2b: STRICT SUBSTITUTION CHECK =====
    # If ANY non-stopword word was changed to a non-synonym, it's manipulation.
    # This catches: "governor" -> "manager", "bank" -> "bunk", any letter change, etc.
    # Compare the raw word lists side by side
    a_raw = strict_tokenize(a)
    b_raw = strict_tokenize(b)

    # Walk through both word lists and find substitutions
    # (words at same position that differ and are not synonyms)
    if len(a_raw) == len(b_raw):
        for aw, bw in zip(a_raw, b_raw):
            if aw != bw:
                # This word was substituted - check if it's a valid synonym
                if not words_similar(aw, bw) and not _same_time_group(aw, bw):
                    return False  # Non-synonym substitution = manipulation
    else:
        # Different lengths: words were added or removed
        # Check each word in 'a' exists somewhere in 'b' (as itself or synonym)
        for aw in a_raw:
            if aw in STOPWORDS:
                continue
            found = False
            for bw in b_raw:
                if aw == bw or words_similar(aw, bw):
                    found = True
                    break
            if not found:
                return False  # Word from original not found at all = manipulation


    # ===== LAYER 3: WORD ORDER & CONTEXT CHECK =====
    # Catches: Word order swaps where same words appear but meaning changes
    #   e.g., "trump defeated clinton" vs "clinton defeated trump"
    #   Also catches critical verb changes like "decided to" vs "failed to"

    # 3a. Check if known entities swapped positions around verbs
    a_words = strict_tokenize(a)
    b_words = strict_tokenize(b)

    # If texts have the exact same set of words but different order,
    # check if entity positions relative to action verbs changed
    if sorted(a_words) == sorted(b_words) and a_words != b_words:
        return False  # Same words, different order = manipulation

    # 3b. Critical action verbs that reverse meaning when swapped
    CRITICAL_VERBS = {
        "decided": {"failed", "refused", "declined", "rejected"},
        "approved": {"rejected", "denied", "blocked", "vetoed"},
        "accepted": {"rejected", "denied", "refused", "declined"},
        "won": {"lost", "forfeited"},
        "passed": {"failed", "rejected", "blocked", "vetoed"},
        "supported": {"opposed", "rejected", "blocked"},
        "confirmed": {"denied", "rejected", "refuted"},
        "increased": {"decreased", "reduced", "cut", "lowered"},
        "succeeded": {"failed"},
        "allowed": {"banned", "prohibited", "blocked", "forbidden"},
        "agreed": {"disagreed", "refused", "rejected"},
    }
    for a_w, b_w in zip(a_words, b_words):
        if a_w != b_w:
            # Check if this is a critical verb swap
            if a_w in CRITICAL_VERBS and b_w in CRITICAL_VERBS[a_w]:
                return False
            if b_w in CRITICAL_VERBS and a_w in CRITICAL_VERBS[b_w]:
                return False

    # ===== LAYER 4: SENTENCE-LEVEL MEANING CHECK =====
    # Additional deep check using sentence embeddings
    # Catches subtle negation and context shifts
    try:
        sent_sim = sentence_similarity(a, b)
        if sent_sim < 0.85:
            return False
    except Exception:
        pass  # If sentence model fails, rely on earlier layers

    return True
