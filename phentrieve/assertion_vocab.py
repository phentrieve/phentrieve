"""Canonical EXPORT vocabularies: assertion, experiencer and the excluded flag.

Used only at the export boundaries (MCP/REST/CLI/Vue) so an LLM
``assertion="absent"`` or ``experiencer="mother"`` can never silently export as a
present feature of the patient. The LLM pipeline keeps its own
present/negated/uncertain vocabulary -- do not use this inside the pipeline.

Nothing here fails open: a value outside the vocabulary parses to ``None`` (the
caller rejects it) or canonicalizes to ``unknown`` (the caller leaves it out),
never to "present in the patient". A *missing* value is different: a phenotype
listed without an assertion or experiencer is an observed finding of the patient.
A record whose assertion field is there but empty (``"assertion": null``) says that
the assertion was not determined, so it reads as ``unknown``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

AFFIRMED = "affirmed"
NEGATED = "negated"
NORMAL = "normal"
UNCERTAIN = "uncertain"
UNKNOWN = "unknown"
# Fields of a phenotype record that hold its assertion, in order of precedence.
ASSERTION_KEYS = ("assertion", "assertion_status", "status")
ASSERTION_VALUES = (AFFIRMED, NEGATED, NORMAL, UNCERTAIN, UNKNOWN)

PROBAND = "proband"
FAMILY_HISTORY = "family_history"
OTHER_PERSON = "other"
EXPERIENCER_VALUES = (PROBAND, FAMILY_HISTORY, OTHER_PERSON, UNKNOWN)

# Synonyms are matched after _normalize(): lower case, with "_", "-" and runs of
# whitespace read as one space ("Ruled_out" == "ruled out"). Ambiguous wording is
# left out on purpose so it is rejected rather than guessed: "rule out" is a
# suspicion in notes, and "child"/"son"/"daughter"/"infant" are often the patient.
_ASSERTION_SYNONYMS: dict[str, frozenset[str]] = {
    AFFIRMED: frozenset(
        {
            "affirmed",
            "present",
            "yes",
            "true",
            "positive",
            "confirmed",
            "observed",
            "abnormal",
        }
    ),
    NEGATED: frozenset(
        {
            "negated",
            "negative",
            "absent",
            "excluded",
            "no",
            "false",
            "denied",
            "denies",
            "ruled out",
            "not present",
            "not observed",
            "not detected",
            "not found",
        }
    ),
    NORMAL: frozenset({"normal"}),
    UNCERTAIN: frozenset(
        {
            "uncertain",
            "possible",
            "possibly",
            "suspected",
            "probable",
            "probably",
            "likely",
            "questionable",
            "equivocal",
        }
    ),
    UNKNOWN: frozenset({"unknown"}),
}

_EXPERIENCER_SYNONYMS: dict[str, frozenset[str]] = {
    PROBAND: frozenset(
        {"proband", "patient", "index patient", "index case", "subject", "self"}
    ),
    FAMILY_HISTORY: frozenset(
        {
            "family history",
            "family member",
            "family",
            "relative",
            "relatives",
            "mother",
            "father",
            "parent",
            "parents",
            "sister",
            "sisters",
            "brother",
            "brothers",
            "sibling",
            "siblings",
            "half sister",
            "half brother",
            "grandmother",
            "grandfather",
            "grandparent",
            "grandparents",
            "aunt",
            "uncle",
            "cousin",
            "niece",
            "nephew",
        }
    ),
    OTHER_PERSON: frozenset(
        {
            "other",
            "other person",
            "another person",
            "unrelated person",
            "donor",
            "partner",
            "spouse",
            "husband",
            "wife",
            "friend",
            "neighbor",
            "neighbour",
        }
    ),
    UNKNOWN: frozenset({"unknown"}),
}

_ASSERTION_LOOKUP = {
    synonym: value
    for value, synonyms in _ASSERTION_SYNONYMS.items()
    for synonym in synonyms
}
_EXPERIENCER_LOOKUP = {
    synonym: value
    for value, synonyms in _EXPERIENCER_SYNONYMS.items()
    for synonym in synonyms
}
# Fields that are read. Any other field about polarity or person is refused by
# status_error(), because ignoring it would leave a present finding of the patient.
_STATUS_KEYS = frozenset({*ASSERTION_KEYS, "excluded", "experiencer"})


def _key_name(key: object) -> str:
    """``isNegated``, ``is_negated`` and ``Is negated`` are one name."""
    return "".join(char for char in str(key).lower() if char.isalnum())


# Names that hold the patient's ID in many tables: {"patient": "P1"} is harmless.
_PATIENT_ID_KEYS = frozenset({"patient", "subject", "individual"})
_REFUSED_KEYS = (
    frozenset(
        {
            *("polarity", "presence", "absence", "negation", "not", "qualifier"),
            *("person", "who", "whose", "bearer", "relation", "relationship"),
            *("affectedperson", "affectedrelative", "affectedindividual"),
            *("hpostatus", "termstatus", "findingstatus", "phenotypestatus"),
        }
    )
    | {_key_name(key) for key in _STATUS_KEYS}
    | {_key_name(word) for word in (*_ASSERTION_LOOKUP, *_EXPERIENCER_LOOKUP)}
    | _PATIENT_ID_KEYS
    # Common as names of something else, e.g. {"no": 3} for a row number.
) - {"no", "yes", "true", "false", "other", "self"}
_TRUE_FLAGS = frozenset({"true", "yes", "1"})
_FALSE_FLAGS = frozenset({"false", "no", "0"})

# Every spelling of "not the patient", as written with spaces or underscores.
NON_PROBAND_EXPERIENCERS = frozenset(
    spelling
    for synonym, value in _EXPERIENCER_LOOKUP.items()
    if value in (FAMILY_HISTORY, OTHER_PERSON)
    for spelling in (synonym, synonym.replace(" ", "_"))
)


def _normalize(raw: object) -> str:
    if raw is None:
        return ""
    return " ".join(str(raw).lower().replace("_", " ").replace("-", " ").split())


def is_blank(raw: object) -> bool:
    """True when a field is missing or empty, i.e. says nothing at all."""
    return not _normalize(raw)


def parse_assertion(raw: object) -> str | None:
    """Canonical assertion for ``raw``, or None when it is not in the vocabulary.

    A missing/blank value is a plainly listed finding: ``affirmed``.
    """
    normalized = _normalize(raw)
    return _ASSERTION_LOOKUP.get(normalized) if normalized else AFFIRMED


def canonicalize_assertion(raw: object) -> str:
    """Canonical assertion for ``raw``; unrecognized values are ``unknown``."""
    return parse_assertion(raw) or UNKNOWN


def is_excluded(raw: object) -> bool:
    """True iff ``raw`` denotes a ruled-out finding (``excluded: true``).

    Both an explicitly negated finding AND a ``normal`` finding (a normalcy
    verdict, e.g. "structure normal" / "normal intellectual abilities") are
    ruled-out abnormalities and export as excluded; ``affirmed``/``uncertain``/
    ``unknown`` do not. This matches the LLM backend (a ``Normal`` category maps
    to the pipeline ``negated`` polarity) and closes the normal-exports-as-present
    class B0 exists to eliminate. ``NORMAL`` is kept as a distinct canonical
    assertion value; only this export projection folds it in.
    """
    return canonicalize_assertion(raw) in (NEGATED, NORMAL)


def parse_excluded_flag(raw: object) -> bool | None:
    """Read an ``excluded`` flag, accepting string booleans; None when blank.

    Raises ``ValueError`` for anything else: neither polarity may be guessed.
    """
    normalized = _normalize(raw)
    if not normalized:
        return None
    if normalized in _TRUE_FLAGS:
        return True
    if normalized in _FALSE_FLAGS:
        return False
    raise ValueError("excluded must be a boolean (true or false).")


def is_family_history_assertion(raw: object) -> bool:
    """True for the legacy ``assertion="family_history"`` (now an experiencer)."""
    return _normalize(raw) == _normalize(FAMILY_HISTORY)


def parse_experiencer(raw: object) -> str | None:
    """Canonical experiencer for ``raw``, or None when it is not in the vocabulary.

    A missing/blank value is the subject of the record: ``proband``.
    """
    normalized = _normalize(raw)
    if not normalized:
        return PROBAND
    # "maternal aunt", "paternal grandfather"
    side, _, relation = normalized.partition(" ")
    if side in ("maternal", "paternal") and (
        _EXPERIENCER_LOOKUP.get(relation) == FAMILY_HISTORY
    ):
        return FAMILY_HISTORY
    return _EXPERIENCER_LOOKUP.get(normalized)


def is_proband_experiencer(raw: object) -> bool:
    """True iff the finding may be attributed to the patient.

    Unrecognized and ``unknown`` experiencers are not the patient.
    """
    return parse_experiencer(raw) == PROBAND


def first_assertion_value(record: Mapping[str, Any]) -> Any:
    """The assertion a phenotype record states, else None if it has no such field.

    ``assertion`` / ``assertion_status`` win over the raw pipeline ``status``
    (present | negated | normal | ...). Fields that are all empty mean that nothing
    was determined: ``unknown``.
    """
    present = [record[key] for key in ASSERTION_KEYS if key in record]
    if not present:
        return None
    return next((value for value in present if not is_blank(value)), UNKNOWN)


def has_conflicting_assertions(record: Mapping[str, Any]) -> bool:
    """True if the assertion fields of a record disagree, e.g. affirmed / negated."""
    stated = [
        canonicalize_assertion(record[key])
        for key in ASSERTION_KEYS
        if not is_blank(record.get(key))
    ]
    # "normal" and "negated" both rule the finding out.
    return len({NEGATED if value == NORMAL else value for value in stated}) > 1


def _is_unread_status(key: object, value: object) -> bool:
    """True for a field that says something about polarity or person but is not read."""
    if key in _STATUS_KEYS:
        return False
    name = _key_name(key)
    for prefix in ("is", "was"):
        if name.removeprefix(prefix) in _REFUSED_KEYS:
            name = name.removeprefix(prefix)
    if name in _PATIENT_ID_KEYS:
        return not (
            is_proband_experiencer(value) or any(char.isdigit() for char in str(value))
        )
    return name in _REFUSED_KEYS


def status_error(
    record: Mapping[str, Any], known_keys: Collection[str] | None = None
) -> tuple[str | None, str] | None:
    """``(field, message)`` if polarity or person of a record cannot be relied on.

    That is a field which carries either but is not read (``{"negated": true}``,
    ``{"person": "mother"}``), or fields that contradict each other. Other extra
    fields, such as notes, are fine unless ``known_keys`` lists all allowed ones.
    """
    unread = sorted(
        str(key)
        for key, value in record.items()
        if (
            _is_unread_status(key, value)
            if known_keys is None
            else key not in known_keys
        )
    )
    if unread:
        return None, (
            f"unknown keys: {', '.join(unread)[:200]}. State the polarity as "
            "`assertion` and the person as `experiencer`"
        )
    if has_conflicting_assertions(record):
        return "assertion", (
            "assertion, assertion_status and status contradict each other; "
            "keep only `assertion`"
        )
    if _normalize(record.get("excluded")) in _FALSE_FLAGS and is_excluded(
        first_assertion_value(record)
    ):
        return "excluded", "excluded is false but the assertion rules the finding out"
    return None
