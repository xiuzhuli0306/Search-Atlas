"""Answer string utilities shared by the agent and the evaluator."""
from __future__ import annotations

import os
import re
import string
import unicodedata

_LABEL_RE = re.compile(r"^\s*(?:final\s+answer|answer|the\s+answer\s+is)\s*[:\-]\s*", re.IGNORECASE)
_CITATION_RE = re.compile(r"\s*(?:\[\s*\d+\s*\]|\(\s*(?:doc|docid|document)[^)]*\))\s*$", re.IGNORECASE)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# The task sheet lists "English articles (a, an, and the)" -- read naturally,
# "and" is the list conjunction, and the upstream BrowseComp / SQuAD
# normalisation removes only a/an/the.  The switch exists so the other reading
# can be measured on the validation set if the grading script ever disagrees.
_REMOVE_AND = _env_bool("EM_REMOVE_AND", False)
_ARTICLES = r"a|an|and|the" if _REMOVE_AND else r"a|an|the"


def clean_answer(text: str) -> str:
    answer = (text or "").strip()
    if not answer:
        return ""
    answer = answer.replace("’", "'").replace("‘", "'")
    answer = re.sub(r"^```[a-zA-Z]*\s*", "", answer)
    answer = re.sub(r"\s*```$", "", answer)
    answer = _LABEL_RE.sub("", answer)
    answer = answer.strip().strip("\"'`“”‘’ ")
    answer = _CITATION_RE.sub("", answer)
    # A compact answer field: keep the first paragraph if the model produced an
    # explanation after a blank line.
    if "\n\n" in answer:
        answer = answer.split("\n\n", 1)[0]
    answer = re.sub(r"\s+", " ", answer).strip()
    return answer


def normalize_for_em(text: str) -> str:
    """BrowseComp normalised exact match.

    Lowercase, remove punctuation, remove English articles (a/an/the, matching
    the official BrowseComp/SQuAD normalisation), collapse whitespace.  Set
    ``EM_REMOVE_AND=1`` to also drop "and" (the alternative reading of the
    task sheet's parenthetical) for validation-side comparison only.
    """
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(rf"\b({_ARTICLES})\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_for_em(prediction) == normalize_for_em(gold)


# Round-2 surface fixes: a whitelist of typography characters that the EM
# normaliser (ASCII string.punctuation) does not strip, so they survive into
# the comparison (e.g. the em-dash in "Legion — Season 1").  Accented letters
# are deliberately absent: gold answers contain them verbatim.
_TYPO_MAP = str.maketrans(
    {
        "\u2014": " ", "\u2013": " ", "\u2012": " ", "\u2015": " ",  # dashes -> space
        "\u201c": "", "\u201d": "", "\u2018": "",  # curly quotes -> delete
        "\u00ab": "", "\u00bb": "", "\u2026": "",
    }
)
_UNIT_RE = re.compile(r"^(\d+(?:[.,]\d+)?)\s+(kg|g|mg|lb|lbs|km|m|cm|mm|ml|l|%)$", re.IGNORECASE)


def surface_polish(answer: str, verified_texts, settings) -> str:
    """Deterministic typography alignment applied after snapping.

    Each rule is gated by its own settings flag and never guesses: the joined
    unit form must occur verbatim in one of the verified (opened or quoted)
    texts, otherwise the answer is returned unchanged.
    """
    answer = answer or ""
    if getattr(settings, "snap_typo_map", False):
        polished = re.sub(r"\s+", " ", answer.translate(_TYPO_MAP)).strip()
        if polished:
            answer = polished
    if getattr(settings, "snap_unit_join", False):
        match = _UNIT_RE.match(answer)
        if match:
            joined = f"{match.group(1)}{match.group(2).lower()}"
            if any(joined.lower() in (text or "").lower() for text in verified_texts or []):
                answer = joined
    if getattr(settings, "snap_curly_apos", False):
        answer = re.sub(r"(\w)'(\w)", "\\1\u2019\\2", answer)
    return answer
