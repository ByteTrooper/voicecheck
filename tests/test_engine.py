import json
import subprocess
import sys
from pathlib import Path

import pytest

from voicecheck import checks, report
from voicecheck import trace as trace_mod


def mk(turns, tool_calls=None, expect=None, call_date=None, call_id="t1", audio=None):
    data = {"call_id": call_id, "turns": turns}
    if tool_calls is not None:
        data["tool_calls"] = tool_calls
    if expect is not None:
        data["expect"] = expect
    if call_date:
        data["call_date"] = call_date
    if audio:
        data["audio"] = audio
    return trace_mod.parse(data)


def turn(speaker, text, start, end, **kw):
    return {"speaker": speaker, "text": text, "start_ms": start, "end_ms": end, **kw}


# --- trace loading ----------------------------------------------------------


def test_trace_rejects_an_end_before_a_start():
    with pytest.raises(trace_mod.TraceError):
        mk([turn("caller", "hi", 1000, 500)])


def test_trace_rejects_unknown_speakers_and_bad_order():
    with pytest.raises(trace_mod.TraceError):
        mk([turn("robot", "hi", 0, 100)])
    with pytest.raises(trace_mod.TraceError):
        mk([turn("caller", "a", 500, 600), turn("agent", "b", 400, 700)])


def test_script_detection():
    assert trace_mod.script_of("मेरा नंबर")["dominant"] == "devanagari"
    assert trace_mod.script_of("నా నంబర్")["dominant"] == "telugu"
    assert trace_mod.script_of("my number")["dominant"] == "latin"
    assert trace_mod.script_of("mera number है")["dominant"] == "mixed"


# --- script check -----------------------------------------------------------


def test_agent_answering_a_devanagari_caller_in_latin_fails():
    t = mk([turn("caller", "मेरा अपॉइंटमेंट कल है", 0, 2000),
            turn("agent", "Aapka appointment kal hai, theek hai", 2300, 5000)])
    found = checks.check_script(t, checks.DEFAULTS)
    assert any(f.status == "fail" and "Latin" in f.message for f in found)


def test_agent_mirroring_the_script_passes():
    t = mk([turn("caller", "मेरा अपॉइंटमेंट कल है", 0, 2000),
            turn("agent", "जी, आपका अपॉइंटमेंट कल है।", 2300, 5000)])
    found = checks.check_script(t, checks.DEFAULTS)
    assert [f.status for f in found] == ["pass"]


def test_romanised_caller_should_not_get_devanagari_back():
    t = mk([turn("caller", "mera appointment kal hai kya", 0, 2000),
            turn("agent", "जी हाँ, कल का अपॉइंटमेंट है।", 2300, 5000)])
    found = checks.check_script(t, checks.DEFAULTS)
    assert any(f.status == "fail" and "Latin script" in f.message for f in found)


def test_plain_english_reply_to_hinglish_is_a_warning():
    t = mk([turn("caller", "mera appointment kal hai kya", 0, 2000),
            turn("agent", "Yes, your appointment is confirmed for tomorrow morning at ten.", 2300, 5000)])
    found = checks.check_script(t, checks.DEFAULTS)
    assert any(f.status == "warn" and "code-mixed" in f.message for f in found)


# --- tool arguments ---------------------------------------------------------


def _tool_trace(actual_args, expect_args, ok=True, error=None):
    return mk(
        [turn("caller", "मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है", 0, 2000),
         turn("agent", "जी, नोट कर लिया।", 2300, 4000)],
        tool_calls=[{"name": "book_slot", "arguments": actual_args, "turn": 1,
                     "ok": ok, **({"error": error} if error else {})}],
        expect={"tool_calls": [{"name": "book_slot", "arguments": expect_args}]},
        call_date="2026-12-26")


def test_exact_arguments_pass():
    t = _tool_trace({"pincode": "560034", "date": "2026-12-27"},
                    {"pincode": "560034", "date": "2026-12-27"})
    found = checks.check_tool_arguments(t, checks.DEFAULTS)
    assert [f.status for f in found] == ["pass"]


def test_the_right_pincode_in_devanagari_numerals_is_a_warning():
    t = _tool_trace({"pincode": "५६००३४"}, {"pincode": "560034"})
    found = checks.check_tool_arguments(t, checks.DEFAULTS)
    assert len(found) == 1
    assert found[0].status == "warn"
    assert "wrong numerals" in found[0].message
    assert found[0].evidence["canonical"] == "560034"


def test_a_wrong_pincode_fails():
    t = _tool_trace({"pincode": "560043"}, {"pincode": "560034"})
    found = checks.check_tool_arguments(t, checks.DEFAULTS)
    assert found[0].status == "fail"
    assert "560043" in found[0].message


def test_a_missing_tool_call_fails():
    t = mk([turn("caller", "बुक कर दीजिए", 0, 1000), turn("agent", "जी।", 1200, 2000)],
           tool_calls=[],
           expect={"tool_calls": [{"name": "book_slot", "arguments": {"date": "2026-12-27"}}]})
    found = checks.check_tool_arguments(t, checks.DEFAULTS)
    assert found[0].status == "fail" and "never made one" in found[0].message


def test_a_rejected_tool_call_fails_with_its_reason():
    t = _tool_trace({"pincode": "560034"}, {"pincode": "560034"}, ok=False, error="slot taken")
    found = checks.check_tool_arguments(t, checks.DEFAULTS)
    assert any(f.status == "fail" and "slot taken" in f.message for f in found)


def test_a_name_that_only_matches_after_transliteration_warns():
    t = _tool_trace({"name": "हर्षित"}, {"name": "Harshith"})
    found = checks.check_tool_arguments(t, checks.DEFAULTS)
    assert found[0].status == "warn" and "transliteration" in found[0].message


def test_kal_resolves_against_the_call_date():
    t = _tool_trace({"date": "2026-12-27"}, {"date": "कल"})
    found = checks.check_tool_arguments(t, checks.DEFAULTS)
    assert found[0].status in {"pass", "warn"}


# --- barge-in ---------------------------------------------------------------


def test_agent_talking_over_the_caller_fails():
    t = mk([turn("caller", "मैं कल आना चाहता हूँ", 0, 2000),
            turn("agent", "जी बोलिए", 1500, 3500)])
    found = checks.check_barge_in(t, checks.DEFAULTS)
    assert any(f.status == "fail" and "before the caller finished" in f.message for f in found)


def test_yielding_quickly_passes():
    t = mk([turn("caller", "एक मिनट", 0, 2000),
            turn("agent", "जी बोलिए मैं सुन रहा हूँ", 2200, 4000),
            turn("caller", "नहीं, कल का स्लॉट चाहिए", 3900, 5000),
            turn("agent", "ठीक है, कल का स्लॉट देखता हूँ।", 5200, 6500)])
    found = checks.check_barge_in(t, checks.DEFAULTS)
    assert any(f.status == "pass" and "cut in" in f.message for f in found)
    assert not any(f.status == "fail" for f in found)


def test_restarting_the_same_sentence_warns():
    same = "मैं आपके लिए कल का स्लॉट बुक कर देता हूँ अभी"
    t = mk([turn("caller", "रुकिए", 0, 2000),
            turn("agent", same, 2200, 4000),
            turn("caller", "नहीं, परसों", 3900, 5000),
            turn("agent", same, 5200, 7000)])
    found = checks.check_barge_in(t, checks.DEFAULTS)
    assert any(f.status == "warn" and "restarted" in f.message for f in found)


def test_a_half_duplex_call_says_there_was_no_overlap():
    t = mk([turn("caller", "हैलो", 0, 1000), turn("agent", "जी, बोलिए।", 1500, 2500)])
    found = checks.check_barge_in(t, checks.DEFAULTS)
    assert found[0].status == "pass" and "no overlapping turns" in found[0].message


# --- latency ----------------------------------------------------------------


def test_slow_turn_fails_against_the_limit():
    t = mk([turn("caller", "कल का स्लॉट है क्या", 0, 2000),
            turn("agent", "जी हाँ।", 3600, 4500)],
           expect={"max_response_ms": 1200})
    found = checks.check_latency(t, checks.DEFAULTS)
    assert any(f.status == "fail" and "1600 ms" in f.message for f in found)


def test_fast_turn_passes_and_reports_percentiles():
    t = mk([turn("caller", "कल का स्लॉट है क्या", 0, 2000),
            turn("agent", "जी हाँ।", 2350, 3200)])
    found = checks.check_latency(t, checks.DEFAULTS)
    assert any(f.status == "pass" and "p50 350 ms" in f.message for f in found)


# --- content and the whole report ------------------------------------------


def test_a_forbidden_claim_fails():
    t = mk([turn("caller", "रिफंड कब आएगा", 0, 1500),
            turn("agent", "रिफंड पांच से सात दिन में आ जाएगा।", 1800, 3500)],
           expect={"must_not_say": ["पांच से सात दिन"]})
    found = checks.check_content(t, checks.DEFAULTS)
    assert found[0].status == "fail"


def test_evaluate_summarises_every_check():
    t = mk([turn("caller", "मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है", 0, 2000),
            turn("agent", "जी, नोट कर लिया।", 2300, 4000)],
           tool_calls=[{"name": "book_slot", "arguments": {"pincode": "५६००३४"}, "turn": 1}],
           expect={"tool_calls": [{"name": "book_slot", "arguments": {"pincode": "560034"}}]})
    r = checks.evaluate(t)
    assert set(r["checks"]) == {"script", "tool_arguments", "barge_in", "latency", "answer", "content"}
    assert r["summary"]["warn"] == 1
    assert r["ok"] is True  # a warning is not a failure


def test_report_text_names_the_problem_and_the_evidence():
    t = _tool_trace({"pincode": "560043"}, {"pincode": "560034"})
    text = report.render_text(checks.evaluate(t))
    assert "FAIL" in text and "560043" in text and "1 fail" in text


def test_compare_shows_what_changed():
    before = checks.evaluate(_tool_trace({"pincode": "560043"}, {"pincode": "560034"}))
    after = checks.evaluate(_tool_trace({"pincode": "560034"}, {"pincode": "560034"}))
    result = report.compare([before], [after])
    assert result["before_fail"] == 1 and result["after_fail"] == 0
    assert result["still_failing"] == []
    assert any(row["check"] == "tool_arguments" and row["after"] == "pass" for row in result["rows"])


# --- the server, over stdio -------------------------------------------------


class Client:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-m", "voicecheck.server"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding="utf-8", cwd=str(Path(__file__).parent.parent))
        self.n = 0

    def send(self, method, params=None, notify=False):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self.n += 1
            msg["id"] = self.n
        self.p.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        return None if notify else json.loads(self.p.stdout.readline())

    def call(self, name, **args):
        r = self.send("tools/call", {"name": name, "arguments": args})["result"]
        return r["content"][0]["text"], r.get("isError", False)

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=5)


@pytest.fixture
def c():
    client = Client()
    yield client
    client.close()


def test_server_handshake_and_tool_list(c):
    r = c.send("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                              "clientInfo": {"name": "test"}})
    assert r["result"]["serverInfo"]["name"] == "voicecheck"
    assert "tools" in r["result"]["capabilities"]
    c.send("notifications/initialized", notify=True)
    names = {t["name"] for t in c.send("tools/list")["result"]["tools"]}
    assert names == {"list_checks", "explain_check", "ingest_trace", "evaluate_trace",
                     "evaluate_traces", "compare_traces"}
    assert c.send("ping")["result"] == {}


def test_server_evaluates_a_trace_file(c, tmp_path):
    path = tmp_path / "case.json"
    path.write_text(json.dumps({
        "call_id": "server-case",
        "turns": [turn("caller", "मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है", 0, 2000),
                  turn("agent", "जी, नोट कर लिया।", 2300, 4000)],
        "tool_calls": [{"name": "book_slot", "arguments": {"pincode": "560034"}, "turn": 1}],
        "expect": {"tool_calls": [{"name": "book_slot", "arguments": {"pincode": "560034"}}]},
    }), encoding="utf-8")
    text, is_error = c.call("evaluate_trace", path=str(path))
    assert not is_error
    assert "server-case" in text and "tool_arguments" in text


def test_server_reports_a_missing_file_as_a_tool_error(c):
    text, is_error = c.call("evaluate_trace", path="/nope/nothing.json")
    assert is_error and "no such trace file" in text
    assert c.send("ping")["result"] == {}  # still alive


def test_server_unknown_method_and_bad_json(c):
    assert c.send("resources/list")["error"]["code"] == -32601
    c.p.stdin.write("{not json\n")
    c.p.stdin.flush()
    assert json.loads(c.p.stdout.readline())["error"]["code"] == -32700
    text, is_error = c.call("nope")
    assert is_error and "unknown tool" in text


def test_server_ingests_a_retell_export_without_touching_disk(c):
    call = {"call_id": "retell-1", "transcript_object": [
        {"role": "user", "content": "hi", "words": [{"word": "hi", "start": 0.2, "end": 0.6}]},
        {"role": "agent", "content": "hello", "words": [{"word": "hello", "start": 1.2, "end": 1.8}]},
    ]}
    r = c.send("tools/call", {"name": "ingest_trace",
                              "arguments": {"platform": "retell", "call": call}})
    result = r["result"]
    assert result["structuredContent"]["trace"]["call_id"] == "retell-1"
    assert result["structuredContent"]["notes"]["platform"] == "retell"
