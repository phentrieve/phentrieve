import pytest

from phentrieve.assertion_vocab import (
    AFFIRMED,
    NEGATED,
    NON_PROBAND_EXPERIENCERS,
    NORMAL,
    UNCERTAIN,
    UNKNOWN,
    canonicalize_assertion,
    is_excluded,
    is_proband_experiencer,
    parse_assertion,
    parse_excluded_flag,
    parse_experiencer,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("present", AFFIRMED),
        ("affirmed", AFFIRMED),
        ("abnormal", AFFIRMED),
        ("absent", NEGATED),
        ("negated", NEGATED),
        ("excluded", NEGATED),
        ("no", NEGATED),
        ("normal", NORMAL),
        ("uncertain", UNCERTAIN),
        ("suspected", UNCERTAIN),
        ("  ABSENT  ", NEGATED),
        (None, AFFIRMED),
        ("confirmed", AFFIRMED),
        ("ruled out", NEGATED),
        ("Ruled_Out", NEGATED),
        ("not present", NEGATED),
        ("denied", NEGATED),
        ("false", NEGATED),
        ("probable", UNCERTAIN),
        ("unknown", UNKNOWN),
        # Not in the vocabulary: never "present" by default.
        ("nonsense", UNKNOWN),
        ("rule out", UNKNOWN),
    ],
)
def test_canonicalize(raw, expected):
    assert canonicalize_assertion(raw) == expected


@pytest.mark.parametrize("raw", ["absent", "negated", "excluded", "NO", "normal"])
def test_is_excluded_true(raw):
    # ``normal`` is a normalcy verdict (ruled-out abnormality) -> excluded.
    assert is_excluded(raw) is True


@pytest.mark.parametrize("raw", ["present", "affirmed", "uncertain", None])
def test_is_excluded_false(raw):
    assert is_excluded(raw) is False


def test_parse_assertion_separates_unrecognized_from_missing():
    assert parse_assertion("nonsense") is None
    assert parse_assertion("  ") == AFFIRMED  # listed without comment


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, "proband"),
        ("", "proband"),
        ("Patient", "proband"),
        ("family_history", "family_history"),
        ("family-member", "family_history"),
        ("Relative", "family_history"),
        ("mother", "family_history"),
        ("paternal grandfather", "family_history"),
        ("other", "other"),
        ("donor", "other"),
        ("unknown", "unknown"),
        ("child", None),  # may well be the patient
        ("maternal patient", None),
        ("nonsense", None),
    ],
)
def test_parse_experiencer(raw, expected):
    assert parse_experiencer(raw) == expected
    assert is_proband_experiencer(raw) is (expected == "proband")


def test_non_proband_experiencers_hold_both_spellings_and_never_the_patient():
    assert {"family_history", "family history", "family_member", "other", "mother"} <= (
        NON_PROBAND_EXPERIENCERS
    )
    assert not any(is_proband_experiencer(v) for v in NON_PROBAND_EXPERIENCERS)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (True, True),
        ("true", True),
        ("TRUE", True),
        (1, True),
        (False, False),
        ("false", False),
        (0, False),
        (None, None),
        ("", None),
    ],
)
def test_parse_excluded_flag(raw, expected):
    assert parse_excluded_flag(raw) is expected


def test_parse_excluded_flag_rejects_other_values():
    with pytest.raises(ValueError):
        parse_excluded_flag("partly")
