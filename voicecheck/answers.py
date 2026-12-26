"""Did the reply answer the question, judged without a model.

A string match can prove that a phrase was said or forbidden. It cannot tell you
that "ठीक है, नोट कर लिया" was an answer to "रिफंड कितने दिन में आ जाएगा?" - and
that is the failure this check exists for: the agent acknowledges, the caller
never learns the thing they asked, and a transcript reads like a happy call.

The judgement is deterministic and cheap. A question asks for one kind of thing -
a duration, a date, an amount, a yes or no - and the reply either carries one or
it does not. The cues are the words that ask (Hindi, Telugu, Hinglish and
English), the shapes that answer (a number next to a unit, a date, a currency
amount, a polarity word), and the phrases that say "I will find out", which is an
honest deferral rather than an answer. Nothing here decides whether the answer
was true; that is not a thing a checker can do.
"""
from __future__ import annotations

import datetime as _dt
import re

from . import normalize as N

# What the caller is asking for, by the words that ask it. Checked in this order:
# a question that mentions a duration is a duration question even if it also says
# "when".
_CUES: list[tuple[str, tuple[str, ...]]] = [
    ("duration", ("कितने दिन", "कितने दिनों", "कितने दिनो", "कब तक", "कितना समय",
                  "कितने घंटे", "कितने महीने", "कितने हफ्ते",
                  "kitne din", "kitne dinon", "kab tak", "kitna time", "kitne ghante",
                  "how many days", "how long", "how many hours", "how many weeks",
                  "ఎన్ని రోజులు", "ఎన్ని రోజుల్లో", "ఎంత సేపు", "ఎప్పటివరకు", "ఎన్ని గంటలు")),
    ("amount", ("कितना पैसा", "कितने पैसे", "कितनी रकम", "कीमत", "कितना लगेगा", "कितना होगा",
                "kitna paisa", "kitne paise", "kitna lagega", "price", "how much", "cost",
                "ఎంత డబ్బు", "ఎంత ఖర్చు", "ధర", "ఎంత")),
    ("date", ("किस दिन", "कौन सा दिन", "कौनसे दिन", "कब", "तारीख", "डेट",
              "kis din", "kaunse din", "kab", "what date", "which day", "when",
              "ఏ రోజు", "ఎప్పుడు", "తేదీ")),
    ("location", ("कहाँ", "कहां", "kahan", "where", "ఎక్కడ")),
    ("person", ("कौन", "kaun", "who", "ఎవరు")),
]

_YES_NO_CUES = ("क्या", "kya", "is it", "can i", "can we", "do you", "does it", "will it",
                "shall i", "అవునా", "కాదా", "సాధ్యమా", "వీలవుతుందా", "మాట్లాడవచ్చా")

_TIME_UNITS = ("दिन", "दिनों", "दिनो", "हफ्ता", "हफ्ते", "हफ़्ते", "सप्ताह", "महीना", "महीने",
               "घंटा", "घंटे", "मिनट", "day", "days", "week", "weeks", "month", "months",
               "hour", "hours", "minute", "minutes",
               "రోజు", "రోజులు", "రోజుల్లో", "వారం", "వారాలు", "నెల", "నెలలు",
               "గంట", "గంటలు", "నిమిషాలు")

_NUMBER_WORDS = ("एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "छः", "सात", "आठ", "नौ", "दस",
                 "ग्यारह", "बारह", "पंद्रह", "बीस", "तीस", "चालीस", "पचास",
                 "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                 "eleven", "twelve", "fifteen", "twenty", "thirty",
                 "ఒకటి", "రెండు", "మూడు", "నాలుగు", "ఐదు", "ఆరు", "ఏడు", "ఎనిమిది", "తొమ్మిది",
                 "పది", "పదిహేను", "ఇరవై")

_CURRENCY = ("₹", "रु", "रुपये", "रुपया", "रुपए", "rs", "inr", "rupees", "rupee",
             "రూపాయలు", "రూపాయి")

_POLARITY = ("हाँ", "हां", "जी हाँ", "जी हां", "जी", "बिल्कुल", "ज़रूर", "जरूर", "हो सकता",
             "हो जाएगा", "कर सकते", "कर दूंगा", "कर देता", "हो गया", "नहीं", "नही", "मत",
             "yes", "yeah", "no", "nope", "sure", "definitely", "cannot", "can't", "won't",
             "అవును", "అవునా", "కాదు", "లేదు", "సరే", "చేస్తాను", "చేయగలను")

_DEFERRALS = ("चेक करके", "चेक कर के", "देख कर बताता", "देखकर बताता", "पता करके", "बताऊंगा",
              "बताऊँगा", "बताता हूँ", "बताती हूँ", "जानकारी लेकर", "पूछ कर बताता",
              "check karke", "check kar ke", "dekh kar batata", "pata karke", "batata hoon",
              "i will check", "i'll check", "will check", "will confirm", "i'll confirm",
              "get back to you", "let me check", "escalate", "transfer you",
              "చెక్ చేసి", "చెక్ చేసుకుని", "తెలుసుకుని", "చెప్తాను", "చెబుతాను")

# A stall is not an answer: "one minute" is a number and a unit and says nothing.
_STALLS = ("एक मिनट", "एक मिनट रुकिए", "एक सेकंड", "ज़रा रुकिए", "जरा रुकिए", "एक मिनट दीजिए",
           "one minute", "one moment", "one second", "just a second", "hold on", "give me a second",
           "ఒక నిమిషం", "ఒక క్షణం")

_DATE_WORDS = ("आज", "कल", "परसों", "सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार",
               "शनिवार", "रविवार", "today", "tomorrow", "yesterday", "monday", "tuesday",
               "wednesday", "thursday", "friday", "saturday", "sunday",
               "ఈరోజు", "రేపు", "ఎల్లుండి", "సోమవారం", "మంగళవారం", "బుధవారం", "గురువారం",
               "శుక్రవారం", "శనివారం", "ఆదివారం")

UNJUDGED = {"location", "person"}


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", N.text_key(text)).strip()


def question_kind(text: str) -> str | None:
    """What the caller is asking for, or None when it is not a question we can judge."""
    k = _key(text)
    if not k:
        return None
    for kind, cues in _CUES:
        if any(_key(cue) in k for cue in cues):
            return kind
    if any(_key(cue) in k for cue in _YES_NO_CUES):
        return "yes_no"
    return None


def is_question(text: str) -> bool:
    return "?" in text or "¿" in text or question_kind(text) is not None


def deferred(text: str) -> str | None:
    """The phrase that says "I will find out", if the reply says it."""
    k = _key(text)
    for phrase in _DEFERRALS:
        if _key(phrase) in k:
            return phrase
    return None


def _has_number(text: str) -> bool:
    k = _key(text)
    if re.search(r"\d", N.ascii_digits(k)):
        return True
    return any(_key(word) in k for word in _NUMBER_WORDS)


def _has_unit(text: str) -> bool:
    k = _key(text)
    return any(_key(unit) in k for unit in _TIME_UNITS)


def answered(kind: str, reply: str, call_date: _dt.date | None = None) -> tuple[bool, dict]:
    """Whether the reply carries what the question asked for, with what it found."""
    k = _key(reply)
    if not k:
        return False, {"reason": "the reply was empty"}
    for stall in _STALLS:
        k = k.replace(_key(stall), " ")
    k = re.sub(r"\s+", " ", k).strip()

    if kind == "duration":
        if _has_unit(k) and _has_number(k):
            return True, {"found": "a duration"}
        if _has_unit(k):
            return False, {"reason": "a time unit but no number of them"}
        return False, {"reason": "no number of days, hours or weeks"}
    if kind == "date":
        iso = N.date_key(k, call_date)
        if iso:
            return True, {"found": "a date", "date": iso}
        if any(_key(word) in k for word in _DATE_WORDS):
            return True, {"found": "a relative date"}
        return False, {"reason": "no date or day named"}
    if kind == "amount":
        if any(_key(sym) in k for sym in _CURRENCY):
            return True, {"found": "an amount of money"}
        if _has_number(k):
            return True, {"found": "a number that could be the amount"}
        return False, {"reason": "no amount and no number"}
    if kind == "yes_no":
        if any(_key(word) in k for word in _POLARITY):
            return True, {"found": "a yes or a no"}
        return False, {"reason": "no yes, no no, and no statement one way or the other"}
    return False, {"reason": f"no way to judge a {kind} question"}


def judge(caller_text: str, reply: str, call_date: _dt.date | None = None,
          kind: str | None = None) -> dict:
    """One verdict for one question and the reply that followed it."""
    kind = kind or question_kind(caller_text)
    if kind is None:
        return {"status": "skip", "kind": None, "question": caller_text, "reply": reply}
    if kind in UNJUDGED:
        return {"status": "skip", "kind": kind, "question": caller_text, "reply": reply,
                "reason": f"a {kind} question cannot be judged from the words alone"}
    ok, detail = answered(kind, reply, call_date)
    if ok:
        return {"status": "pass", "kind": kind, "question": caller_text, "reply": reply, **detail}
    said = deferred(reply)
    if said:
        return {"status": "warn", "kind": kind, "question": caller_text, "reply": reply,
                "reason": detail.get("reason", ""), "deferred_with": said}
    if kind == "yes_no":
        # A yes or a no can be given without the word: "the slot is taken" answers
        # "is the slot free?". That is a judgement about meaning, which this cannot
        # make, so it says so instead of failing the agent.
        return {"status": "warn", "kind": kind, "question": caller_text, "reply": reply,
                "reason": detail.get("reason", "")}
    return {"status": "fail", "kind": kind, "question": caller_text, "reply": reply,
            "reason": detail.get("reason", "")}
