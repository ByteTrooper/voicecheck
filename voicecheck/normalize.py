"""Turning what a caller said into something a system can compare.

Everything here is deterministic: no models, no network. The point is that
"560034", "५६००३४" and "पाँच छह शून्य शून्य तीन चार" are the same pincode, and
that "Harshith" and "हर्षित" are the same name, before any check runs.

The digit-word scanner exists because a regex with word boundaries cannot work
for Devanagari or Telugu: a vowel sign is a combining mark, not a letter, so
``\\b`` never sees the boundary and the pattern silently never matches.
"""
from __future__ import annotations

import datetime as _dt
import re
import unicodedata

# --- digits -----------------------------------------------------------------

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_TELUGU_DIGITS = str.maketrans("౦౧౨౩౪౫౬౭౮౯", "0123456789")

DIGIT_WORDS = {
    # English
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Hindi (both spellings where they differ in common use)
    "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6", "सात": "7", "आठ": "8",
    "नौ": "9", "दस": "10",
    # Telugu
    "సున్నా": "0", "ఒకటి": "1", "రెండు": "2", "మూడు": "3", "నాలుగు": "4",
    "ఐదు": "5", "ఆరు": "6", "ఏడు": "7", "ఎనిమిది": "8", "తొమ్మిది": "9",
    "పది": "10",
}

_SEPARATORS = {" ", ",", "-", "\u2013", "\u2014"}


def _tokens(text: str) -> list[str]:
    """Split into words and single-character separators.

    A word character is a letter, a digit, or a combining mark that belongs to
    the preceding letter. Devanagari and Telugu vowel signs are marks, so this
    keeps "नौ" whole and still separates "नौ," into "नौ" and ",".
    """
    out: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch.isalnum() or unicodedata.category(ch).startswith("M"):
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
            out.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def replace_digit_runs(text: str) -> str:
    """Replace a run of two or more spoken digits with the digits themselves.

    One spoken digit is left alone: "nine" could be nine o'clock, and a checker
    that turns that into "9" invents a number the caller never gave.
    """
    toks = _tokens(text)
    out: list[str] = []
    i, n = 0, len(toks)
    while i < n:
        word = toks[i].casefold()
        if word in DIGIT_WORDS:
            digits = [DIGIT_WORDS[word]]
            j = i + 1
            last = i
            while j < n:
                if toks[j] in _SEPARATORS:
                    j += 1
                    continue
                w = toks[j].casefold()
                if w in DIGIT_WORDS:
                    digits.append(DIGIT_WORDS[w])
                    last = j
                    j += 1
                    continue
                break
            if len(digits) >= 2:
                out.append("".join(digits))
                i = last + 1
                continue
        out.append(toks[i])
        i += 1
    return "".join(out)


def ascii_digits(text: str) -> str:
    """Devanagari and Telugu numerals to ASCII, then spoken digit runs."""
    return replace_digit_runs(text.translate(_DEVANAGARI_DIGITS).translate(_TELUGU_DIGITS))


def digits_key(value: object) -> str:
    """Every digit in the value, in order, as ASCII."""
    return "".join(ch for ch in ascii_digits(str(value)) if ch.isdigit())


def phone_key(value: object) -> str:
    """Last ten digits, so +91, a leading zero and any separator stop mattering."""
    d = digits_key(value)
    if len(d) > 10 and d.startswith("91"):
        d = d[2:]
    if len(d) > 10 and d.startswith("0"):
        d = d[1:]
    return d[-10:] if len(d) >= 10 else d


# --- dates ------------------------------------------------------------------

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

# Offsets in days from the call date. "kal" means both yesterday and tomorrow
# in Hindi; voicecheck resolves it forward, which is the only reading that makes
# sense for a booking, and says so in the finding when it does it.
_RELATIVE = {
    "today": 0, "aaj": 0, "आज": 0, "ఈరోజు": 0, "నేడు": 0,
    "tomorrow": 1, "kal": 1, "कल": 1, "repu": 1, "రేపు": 1,
    "day after tomorrow": 2, "parso": 2, "परसों": 2, "ఎల్లుండి": 2,
}

_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_DMY = re.compile(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})$")
_D_MONTH = re.compile(r"^(\d{1,2})[\s-]+([A-Za-z]{3,9})\.?(?:[\s,]+(\d{2,4}))?$")
_MONTH_D = re.compile(r"^([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:,?\s+(\d{4}))?$")


def _year(y: int | None, call_date: _dt.date | None) -> int:
    if y is None:
        return (call_date or _dt.date.today()).year
    if y < 100:
        return 2000 + y
    return y


def date_key(value: object, call_date: _dt.date | None = None) -> str | None:
    """An ISO date, or None when the value is not a date we recognise.

    Day-first is the convention for numeric dates (27/12 is 27 December), which
    is how this is written in India. A bare month name gets the call's year.
    """
    text = ascii_digits(str(value)).strip().casefold()
    if not text:
        return None
    if text in _RELATIVE:
        base = call_date or _dt.date.today()
        return (base + _dt.timedelta(days=_RELATIVE[text])).isoformat()
    m = _ISO.match(text)
    if m:
        try:
            return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            return None
    m = _DMY.match(text)
    if m:
        try:
            return _dt.date(_year(int(m.group(3)), call_date), int(m.group(2)), int(m.group(1))).isoformat()
        except ValueError:
            return None
    m = _D_MONTH.match(text)
    if m and m.group(2) in _MONTHS:
        try:
            return _dt.date(_year(int(m.group(3)) if m.group(3) else None, call_date),
                            _MONTHS[m.group(2)], int(m.group(1))).isoformat()
        except ValueError:
            return None
    m = _MONTH_D.match(text)
    if m and m.group(1) in _MONTHS:
        try:
            return _dt.date(_year(int(m.group(3)) if m.group(3) else None, call_date),
                            _MONTHS[m.group(1)], int(m.group(2))).isoformat()
        except ValueError:
            return None
    return None


# --- names ------------------------------------------------------------------

_DEVANAGARI_MAP = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s",
    "ह": "h", "ळ": "l", "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z",
    "ड़": "r", "ढ़": "rh", "फ़": "f",
    "अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e",
    "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h", "्": "",
    "ॐ": "om",
}

_TELUGU_MAP = {
    "క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh", "ఙ": "n",
    "చ": "ch", "ఛ": "chh", "జ": "j", "ఝ": "jh", "ఞ": "n",
    "ట": "t", "ఠ": "th", "డ": "d", "ఢ": "dh", "ణ": "n",
    "త": "t", "థ": "th", "ద": "d", "ధ": "dh", "న": "n",
    "ప": "p", "ఫ": "ph", "బ": "b", "భ": "bh", "మ": "m",
    "య": "y", "ర": "r", "ల": "l", "వ": "v", "శ": "sh", "ష": "sh", "స": "s",
    "హ": "h", "ళ": "l",
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "i", "ఉ": "u", "ఊ": "u", "ఋ": "ri",
    "ఎ": "e", "ఏ": "e", "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au",
    "ా": "a", "ి": "i", "ీ": "i", "ు": "u", "ూ": "u", "ృ": "ri", "ె": "e",
    "ే": "e", "ై": "ai", "ొ": "o", "ో": "o", "ౌ": "au", "ం": "n", "ఁ": "n",
    "ః": "h", "్": "",
}

_DIGRAPHS = [("chh", "c"), ("sh", "s"), ("ch", "c"), ("ph", "f"), ("th", "t"),
             ("kh", "k"), ("gh", "g"), ("bh", "b"), ("dh", "d"), ("jh", "j"),
             ("rh", "r"), ("ks", "x")]


def transliterate(text: str) -> str:
    """Rough Latin spelling of Devanagari or Telugu text.

    It is a letter map, not a transliteration standard. It exists so a name can
    be compared across scripts, and the checks that use it say when they only
    matched approximately.
    """
    out = []
    for ch in unicodedata.normalize("NFC", text):
        if ch in _DEVANAGARI_MAP:
            out.append(_DEVANAGARI_MAP[ch])
        elif ch in _TELUGU_MAP:
            out.append(_TELUGU_MAP[ch])
        else:
            out.append(ch)
    return "".join(out)


def _simplify_latin(text: str) -> str:
    s = unicodedata.normalize("NFD", text.casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z]", "", s)
    for a, b in _DIGRAPHS:
        s = s.replace(a, b)
    s = s.replace("w", "v").replace("q", "k").replace("z", "j").replace("y", "i")
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def name_key(value: object) -> str:
    """A consonant skeleton: harshith, harshit, हर्षित and హర్షిత్ all agree."""
    s = _simplify_latin(transliterate(str(value)))
    return re.sub(r"[aeiou]", "", s)


def text_key(value: object) -> str:
    """Case, spacing and digit spelling folded away; everything else kept."""
    s = ascii_digits(str(value)).casefold()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


# --- the one entry point checks use ----------------------------------------


def canonical(value: object, kind: str = "text", call_date: _dt.date | None = None
              ) -> tuple[str, list[str]]:
    """Return (canonical value, the normalisations that changed it).

    The list matters: a pincode that only matches after converting Devanagari
    numerals is a different kind of pass from one that matches as typed, and the
    checks report it differently.
    """
    raw = "" if value is None else str(value)
    applied: list[str] = []
    if kind == "phone":
        out = phone_key(raw)
        if out != raw:
            applied.append("phone_format")
        if any(ch in raw for ch in "०१२३४५६७८९"):
            applied.append("devanagari_numerals")
        if any(ch in raw for ch in "౦౧౨౩౪౫౬౭౮౯"):
            applied.append("telugu_numerals")
        if any(w in raw.casefold().split() for w in DIGIT_WORDS):
            applied.append("spoken_digits")
        return out, applied
    if kind in {"digits", "number", "pincode", "otp", "id"}:
        out = digits_key(raw)
        if out != raw:
            applied.append("digit_format")
        if any(ch in raw for ch in "०१२३४५६७८९"):
            applied.append("devanagari_numerals")
        if any(ch in raw for ch in "౦౧౨౩౪౫౬౭౮౯"):
            applied.append("telugu_numerals")
        if any(w.casefold() in DIGIT_WORDS for w in re.findall(r"\w+", raw)):
            applied.append("spoken_digits")
        return out, applied
    if kind == "date":
        out = date_key(raw, call_date)
        if out is None:
            return text_key(raw), ["unparsed_date"]
        if out != raw:
            applied.append("date_format")
        return out, applied
    if kind == "name":
        out = name_key(raw)
        if any(ch in raw for ch in _DEVANAGARI_MAP) or any(ch in raw for ch in _TELUGU_MAP):
            applied.append("transliterated")
        return out, applied
    out = text_key(raw)
    if out != raw:
        applied.append("text_format")
    return out, applied


def looks_like_spoken_number(text: str) -> bool:
    """True when the text contains a run of at least two spoken digits."""
    return replace_digit_runs(text) != text
