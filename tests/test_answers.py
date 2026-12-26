"""Did the reply answer the question.

The cases here are the ones a string match cannot tell apart: a reply that says
the right word and answers nothing, a reply that answers without the word the
case expected, and a reply that honestly defers.
"""
from voicecheck import answers, checks
from voicecheck import trace as trace_mod


def _trace(turns, expect=None, call_date="2026-12-26"):
    data = {"call_id": "answer-case", "turns": turns, "call_date": call_date}
    if expect is not None:
        data["expect"] = expect
    return trace_mod.parse(data)


def turn(speaker, text, start, end):
    return {"speaker": speaker, "text": text, "start_ms": start, "end_ms": end}


# --- reading the question ---------------------------------------------------


def test_the_kind_of_thing_a_question_asks_for():
    assert answers.question_kind("रिफंड कितने दिन में आ जाएगा?") == "duration"
    assert answers.question_kind("कब आएगा?") == "date"
    assert answers.question_kind("How long will the refund take?") == "duration"
    assert answers.question_kind("कितने पैसे लगेंगे?") == "amount"
    assert answers.question_kind("రిఫండ్ ఎన్ని రోజులు పడుతుంది?") == "duration"
    assert answers.question_kind("क्या कल का स्लॉट खाली है?") == "yes_no"
    assert answers.question_kind("कहाँ जाना है?") == "location"
    assert answers.question_kind("मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है") is None


# --- judging the reply ------------------------------------------------------


def test_a_reply_that_carries_the_duration_answers():
    ok, detail = answers.answered("duration", "रिफंड पांच से सात दिन में आ जाएगा।")
    assert ok and detail["found"] == "a duration"


def test_a_reply_with_a_unit_and_no_number_does_not_answer():
    ok, detail = answers.answered("duration", "रिफंड कुछ दिनों में आ जाएगा।")
    assert not ok and "no number" in detail["reason"]


def test_a_relative_date_answers_a_date_question():
    ok, _ = answers.answered("date", "आपका स्लॉट परसों का है।")
    assert ok


def test_an_acknowledgement_is_not_an_answer():
    verdict = answers.judge("रिफंड कितने दिन में आ जाएगा?", "ठीक है, नोट कर लिया।")
    assert verdict["status"] == "fail"


def test_saying_it_will_find_out_is_a_warning_not_a_pass_and_not_a_failure():
    verdict = answers.judge("रिफंड कितने दिन में आ जाएगा?",
                            "मैं चेक करके बताता हूँ, एक मिनट।")
    assert verdict["status"] == "warn"
    assert verdict["deferred_with"]


def test_a_yes_or_no_question_without_a_yes_or_no_is_not_failed():
    verdict = answers.judge("क्या कल का स्लॉट खाली है?", "कल का स्लॉट भर गया है।")
    assert verdict["status"] == "warn"


def test_a_where_question_is_left_unjduged():
    verdict = answers.judge("कहाँ जाना है?", "क्लिनिक एम जी रोड पर है।")
    assert verdict["status"] == "skip"


# --- the check in the report ------------------------------------------------


def test_the_refund_turn_that_the_readme_admits_it_missed_now_fails():
    t = _trace([turn("caller", "एक बात बताइए, रिफंड कितने दिन में आ जाएगा?", 0, 3000),
                turn("agent", "ठीक है, आपका रिफंड प्रोसेस कर दिया है।", 3300, 4500)],
               expect={"must_say": ["रिफंड"]})
    report = checks.evaluate(t)
    assert report["checks"]["content"]["status"] == "pass"   # the word was there
    assert report["checks"]["answer"]["status"] == "fail"    # the answer was not


def test_an_answered_call_passes_the_check():
    t = _trace([turn("caller", "रिफंड कितने दिन में आ जाएगा?", 0, 2000),
                turn("agent", "रिफंड पांच से सात दिन में आ जाएगा।", 2300, 4000)])
    found = checks.check_answer(t, checks.DEFAULTS)
    assert found and all(f.status == "pass" for f in found)


def test_a_call_with_no_question_says_it_had_nothing_to_judge():
    t = _trace([turn("caller", "मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है", 0, 2000),
                turn("agent", "जी, नोट कर लिया।", 2300, 4000)])
    found = checks.check_answer(t, checks.DEFAULTS)
    assert found[0].status == "skip" and "no question" in found[0].message


def test_a_case_can_declare_the_question_when_the_words_do_not():
    t = _trace([turn("caller", "रिफंड?", 0, 800),
                turn("agent", "ठीक है, नोट कर लिया।", 1000, 2000)],
               expect={"answers": [{"turn": 0, "kind": "duration"}]})
    found = checks.check_answer(t, checks.DEFAULTS)
    assert any(f.status == "fail" for f in found)


def test_the_question_ending_the_call_without_a_reply_fails():
    t = _trace([turn("caller", "रिफंड कितने दिन में आ जाएगा?", 0, 2000)])
    found = checks.check_answer(t, checks.DEFAULTS)
    assert found[0].status == "fail" and "without a reply" in found[0].message


def test_every_check_still_runs_together():
    t = _trace([turn("caller", "रिफंड कितने दिन में आ जाएगा?", 0, 2000),
                turn("agent", "रिफंड पांच से सात दिन में आ जाएगा।", 2300, 4000)],
               expect={"must_not_say": ["पांच से सात दिन"]})
    report = checks.evaluate(t)
    assert report["checks"]["answer"]["status"] == "pass"
    assert report["checks"]["content"]["status"] == "fail"
    assert report["summary"]["fail"] == 1
