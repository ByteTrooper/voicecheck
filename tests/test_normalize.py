import datetime as dt

from voicecheck import normalize as N


def test_devanagari_and_telugu_numerals_become_ascii():
    assert N.ascii_digits("५६००३४") == "560034"
    assert N.ascii_digits("౫౬౦౦౩౪") == "560034"


def test_a_run_of_spoken_digits_becomes_the_number():
    assert N.ascii_digits("नौ आठ सात छह पांच चार तीन दो एक शून्य") == "9876543210"
    assert N.ascii_digits("తొమ్మిది ఎనిమిది ఏడు ఆరు ఐదు నాలుగు మూడు రెండు ఒకటి సున్నా") == "9876543210"
    assert N.ascii_digits("nine eight seven six five") == "98765"


def test_a_single_digit_word_is_left_alone():
    # "nine" could be nine o'clock; turning it into a digit invents a number
    assert N.ascii_digits("call me at nine") == "call me at nine"
    assert N.ascii_digits("पाँच बजे") == "पाँच बजे"


def test_a_word_breaks_the_run():
    assert N.ascii_digits("नौ और आठ") == "नौ और आठ"
    assert N.ascii_digits("nine or eight") == "nine or eight"


def test_phone_formats_collapse_to_ten_digits():
    assert N.phone_key("+91 98765.43210") == "9876543210"
    assert N.phone_key("098765-43210") == "9876543210"
    assert N.phone_key("9876543210") == "9876543210"
    assert N.phone_key("९८७६५ ४३२१०") == "9876543210"


def test_dates_in_the_shapes_callers_use():
    assert N.date_key("2026-12-27") == "2026-12-27"
    assert N.date_key("27/12/2026") == "2026-12-27"
    assert N.date_key("27-12-26") == "2026-12-27"
    assert N.date_key("27 December 2026") == "2026-12-27"
    assert N.date_key("December 27, 2026") == "2026-12-27"
    assert N.date_key("27 Dec") == "2026-12-27"


def test_relative_dates_use_the_call_date():
    call_date = dt.date(2026, 12, 26)
    assert N.date_key("kal", call_date) == "2026-12-27"
    assert N.date_key("कल", call_date) == "2026-12-27"
    assert N.date_key("రేపు", call_date) == "2026-12-27"
    assert N.date_key("today", call_date) == "2026-12-26"


def test_dates_that_are_not_dates():
    assert N.date_key("next week") is None
    assert N.date_key("") is None


def test_names_match_across_scripts():
    assert N.name_key("Harshith") == N.name_key("हर्षित")
    assert N.name_key("Harshith") == N.name_key("Harshit")
    assert N.name_key("Harshith") != N.name_key("Harsha")


def test_canonical_reports_what_it_had_to_change():
    value, applied = N.canonical("५६००३४", "pincode")
    assert value == "560034"
    assert "devanagari_numerals" in applied

    value, applied = N.canonical("560034", "pincode")
    assert value == "560034"
    assert applied == []


def test_text_key_folds_case_and_spacing():
    assert N.text_key("  Booked   for  Tomorrow ") == "booked for tomorrow"
