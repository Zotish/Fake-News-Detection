import re
from typing import Dict, Any, List, Tuple
import dateparser

YES_NO_PATTERNS = [
    r"\b(yes|no)\b",
    r"\b(true|false)\b",
    r"\b(confirm|confirmed|deny|denied|refute|refuted)\b",
]

# naive "person/entity" extractor (lightweight heuristic)
# tries: two-word capitalized names (e.g. Elon Musk), plus single capitalized tokens.
PERSON_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b")

# numbers: 1, 10, 12.5, 1,000, 2k, 3m, 5bn, ১০ (bangla digits won't be perfect here)
NUM_RE = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b|\b\d+(?:\.\d+)?\s?(?:k|m|bn|billion|million|thousand)\b", re.IGNORECASE)

# rough "day words"
DAY_WORDS = re.compile(r"\b(today|yesterday|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.IGNORECASE)

def extract_people(text: str) -> List[str]:
    candidates = PERSON_RE.findall(text or "")
    # cleanup common false positives
    bad = {"The", "A", "An", "This", "That", "Breaking", "News", "Government"}
    out = []
    for c in candidates:
        c2 = c.strip()
        if c2 in bad:
            continue
        if len(c2) <= 2:
            continue
        out.append(c2)
    # unique preserve order
    seen = set()
    uniq = []
    for x in out:
        if x.lower() not in seen:
            uniq.append(x)
            seen.add(x.lower())
    return uniq[:15]

def extract_numbers(text: str) -> List[str]:
    nums = NUM_RE.findall(text or "")
    # flatten tuples if any
    flat = []
    for n in nums:
        if isinstance(n, tuple):
            flat.append("".join(n))
        else:
            flat.append(n)
    # unique
    seen = set()
    uniq = []
    for x in flat:
        x2 = x.strip()
        if not x2:
            continue
        if x2 not in seen:
            uniq.append(x2)
            seen.add(x2)
    return uniq[:20]

def extract_dates(text: str) -> List[str]:
    # very lightweight: find date-like snippets then parse
    # examples: "Feb 9 2026", "2026-02-09", "yesterday"
    candidates = []
    # ISO-like
    candidates += re.findall(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", text or "")
    # month name
    candidates += re.findall(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\b", text or "", flags=re.IGNORECASE)
    # day words
    candidates += DAY_WORDS.findall(text or "")

    parsed = []
    for c in candidates:
        dt = dateparser.parse(c)
        if dt:
            parsed.append(dt.date().isoformat())
        else:
            parsed.append(str(c))
    # unique
    seen = set()
    uniq = []
    for x in parsed:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq[:10]

def detect_yes_no(text: str) -> bool:
    t = text or ""
    return any(re.search(p, t, flags=re.IGNORECASE) for p in YES_NO_PATTERNS)

def compare_lists(a: List[str], b: List[str]) -> Tuple[bool, Dict[str, Any]]:
    sa = set([x.lower() for x in a])
    sb = set([x.lower() for x in b])
    added = [x for x in b if x.lower() not in sa]
    removed = [x for x in a if x.lower() not in sb]
    changed = bool(added or removed)
    return changed, {"added": added, "removed": removed}

def build_analysis(input_text: str, matched_text: str) -> Dict[str, Any]:
    people_in = extract_people(input_text)
    people_kb = extract_people(matched_text)

    nums_in = extract_numbers(input_text)
    nums_kb = extract_numbers(matched_text)

    dates_in = extract_dates(input_text)
    dates_kb = extract_dates(matched_text)

    person_changed, person_diff = compare_lists(people_kb, people_in)
    quantity_changed, quantity_diff = compare_lists(nums_kb, nums_in)
    time_changed, time_diff = compare_lists(dates_kb, dates_in)

    return {
        "fact_checking_granularity": "sentence/claim-based (KB match first)",
        "person_entities": {
            "input": people_in,
            "kb": people_kb,
            "changed": person_changed,
            "diff": person_diff,
        },
        "time_date": {
            "input": dates_in,
            "kb": dates_kb,
            "changed": time_changed,
            "diff": time_diff,
            "day_word_present": bool(DAY_WORDS.search(input_text or "")),
        },
        "quantity_amount": {
            "input": nums_in,
            "kb": nums_kb,
            "changed": quantity_changed,
            "diff": quantity_diff,
        },
        "yes_no_detected": detect_yes_no(input_text),
        "meaning_similarity": "TF-IDF cosine similarity used for claim match (paraphrase-ish, not perfect).",
    }
