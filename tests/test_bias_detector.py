"""Tests for the resume bias/fairness flagger."""
from utils.bias_detector import GENDERED_TERMS, _flag, detect_bias_flags


def test_honorifics_with_trailing_period_are_flagged():
    # "mr."/"mrs."/"ms." were never matched before: "\b" after "." needs a
    # following word character, so "Mr. Sharma" slipped through.
    hits = _flag("References: Mr. Sharma, Mrs. Rao and Ms. Iyer.", GENDERED_TERMS)
    assert {"mr.", "mrs.", "ms."} <= set(hits)


def test_honorific_at_end_of_text_is_flagged():
    assert "mr." in _flag("Reviewed by Mr.", GENDERED_TERMS)


def test_terms_inside_other_words_are_not_flagged():
    # "the", "share", "human", "message" contain "he"/"her"/"man"/"ms"-like text.
    text = "Shared the human-centred message with others"
    assert _flag(text, GENDERED_TERMS) == []


def test_clean_long_resume_has_no_flags():
    resume = " ".join(["Python developer building data pipelines and APIs."] * 20)
    result = detect_bias_flags(resume)
    assert result["flags"] == {}
    assert result["risk_count"] == 0
    assert result["overall_risk"] == "LOW"
    assert result["fairness_confidence_score"] == 100.0
    assert result["summary"] == "No bias indicators detected."


def test_honorific_only_resume_raises_gender_flag():
    resume = "Mr. " + " ".join(["Backend engineer with Python and SQL."] * 20)
    result = detect_bias_flags(resume)
    assert "gender_indicators" in result["flags"]
    assert result["flags"]["gender_indicators"]["found"] == ["mr."]


def test_short_resume_with_religion_and_photo_is_high_risk():
    result = detect_bias_flags("Active church volunteer. Photo attached.")
    assert set(result["flags"]) == {
        "religion_indicators", "photo_indicators", "resume_length",
    }
    assert result["risk_count"] == 6
    assert result["overall_risk"] == "HIGH"
    assert result["fairness_confidence_score"] == 40.0
