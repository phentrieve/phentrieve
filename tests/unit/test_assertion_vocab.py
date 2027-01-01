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
    status_error,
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


@pytest.mark.parametrize(
    "field",
    [
        *({"negated": True}, {"isNegated": False}, {"present": False}),
        *({"polarity": "negative"}, {"Status": "absent"}, {"assertionStatus": "no"}),
        *({"qualifier": "NOT"}, {"is_family_history": True}, {"mother": True}),
        *({"person": "son"}, {"Experiencer": "mother"}, {"relative": "aunt"}),
        *({"patient": False}, {"subject": "son"}, {"subject": "mother"}),
    ],
)
def test_unread_polarity_or_person_is_an_error(field):
    error = status_error({"hpo_id": "HP:0001250", **field})
    assert error is not None
    assert next(iter(field)) in error[1]


@pytest.mark.parametrize(
    "field",
    [
        *({"notes": "mother well"}, {"score": 0.9}, {"no": 3}, {"other": "x"}),
        *({"patient": "P1"}, {"subject": "proband"}, {"individual": 7}),
        *({"negated_qualifier": "fever"}, {"certainty": None}, {"issue": 1}),
        *({"excluded": True}, {"excluded": False}, {"experiencer": "mother"}),
        *({"assertion": "negated", "excluded": True}, {"status": "normal"}),
    ],
)
def test_harmless_fields_are_no_error(field):
    assert status_error({"hpo_id": "HP:0001250", **field}) is None


def test_known_keys_make_every_other_key_an_error():
    assert status_error({"id": "x", "notes": "x"}, {"id", "notes"}) is None
    assert status_error({"id": "x", "notes": "x"}, {"id"}) is not None
