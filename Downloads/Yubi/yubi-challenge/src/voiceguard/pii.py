"""PII detection for Indian identifiers in ASR text.

ASR writes numbers the way people say them ("nine eight double four ..."),
so text is normalised to digits first. Checksums (Verhoeff for Aadhaar,
Luhn for cards) cut false positives from random digit runs such as
loan account numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_UNITS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # common Hindi number words heard on Hinglish calls
    "ek": "1", "do": "2", "teen": "3", "char": "4", "paanch": "5", "chhe": "6",
    "saat": "7", "aath": "8", "nau": "9", "shunya": "0",
}
_MULT = {"double": 2, "triple": 3}

_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_DIGITS = re.compile(r"\d{10,19}")

# Verhoeff tables
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
      [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
      [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
      [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
      [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
      [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 9, 6, 7, 3, 5, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_digit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_ok(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def normalise(text: str) -> str:
    """Turn spoken digit sequences into digit runs and drop separators
    between digits ("9876 5432" -> "98765432")."""
    out: list[str] = []
    pending = 1
    for tok in re.split(r"[\s,.\-]+", text.strip()):
        low = tok.lower()
        if low in _MULT:
            pending = _MULT[low]
            continue
        if low in _UNITS and (low not in ("o", "do") or (out and out[-1].isdigit())):
            out.append(_UNITS[low] * pending)
        elif tok.isdigit():
            out.append(tok * pending if len(tok) == 1 else tok)
        else:
            out.append(tok)
        pending = 1
    # glue adjacent digit tokens
    glued: list[str] = []
    for tok in out:
        if glued and tok.isdigit() and glued[-1].isdigit():
            glued[-1] += tok
        else:
            glued.append(tok)
    return " ".join(glued)


@dataclass(frozen=True)
class Hit:
    kind: str     # aadhaar | card | pan | phone
    value: str


# About 1 in 10 random 12-digit numbers passes Verhoeff, so a loan account
# number read aloud can look like an Aadhaar. When the sentence names it as
# an account/reference number and never says Aadhaar, it is not counted.
_ACCOUNT_CTX = re.compile(r"\b(account|acct|loan|reference|ref|ticket)\b", re.I)
_AADHAAR_CTX = re.compile(r"\b(aadhaa?r|uid|uidai)\b", re.I)


def find(text: str) -> list[Hit]:
    norm = normalise(text)
    hits: list[Hit] = [Hit("pan", m.group()) for m in _PAN.finditer(norm.upper())]
    account_ctx = bool(_ACCOUNT_CTX.search(text)) and not _AADHAAR_CTX.search(text)
    for m in _DIGITS.finditer(norm):
        run = m.group()
        if len(run) == 12 and run[0] not in "01" and verhoeff_ok(run) and not account_ctx:
            hits.append(Hit("aadhaar", run))
        elif 13 <= len(run) <= 19 and luhn_ok(run):
            hits.append(Hit("card", run))
        elif len(run) == 10 and run[0] in "6789":
            hits.append(Hit("phone", run))
    return hits


def redact(text: str) -> str:
    """Mask everything but the last 4 digits. Findings and the human review
    queue only ever see redacted text; raw values stay in the secure zone."""
    norm = normalise(text)
    for h in find(text):
        norm = re.sub(re.escape(h.value), "X" * (len(h.value) - 4) + h.value[-4:], norm, flags=re.I)
    return norm
