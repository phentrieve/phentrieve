"""Form-style findings: "Seizures: no", "Krampfanfaelle: nein", "Epilepsy? No."

The chunkers split such a line at its separator, so the finding loses its answer.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from typing import NamedTuple

from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.text_processing.negation_scope import about_finding_pattern
from phentrieve.utils import normalize_language_code

# "absent" is left out: "Reflexes: absent" names a finding, not its exclusion.
_NEGATIVE_ANSWERS = {
    "en": "no|none|denied|denies|negative|nil|never|not present|not observed",
    "de": "nein|kein|keine|keiner|verneint|negativ|nicht vorhanden",
    "fr": "non|aucun|aucune|n\u00e9gatif|n\u00e9gative|ni\u00e9|ni\u00e9e",
    "es": "no|ninguno|ninguna|negativo|negativa|negado|negada|niega",
    "nl": "nee|neen|geen|negatief|ontkend|ontkent",
}
_POSITIVE_ANSWERS = {
    "en": "yes|present|positive|confirmed",
    "de": "ja|vorhanden|positiv|bekannt",
    "fr": "oui|pr\u00e9sent|pr\u00e9sente|positif|positive",
    "es": "s\u00ed|si|presente|positivo|positiva",
    "nl": "ja|aanwezig|positief",
}


# Labels that name a finding only as the subject of something else, besides the
# nouns of about_finding_pattern.
_NOT_A_FINDING = re.compile(
    r"\b(?:treat|therap|medi[ck]|drug|surg|operat|respon|change|progress|test|"
    r"screen|genet|behand|\u00e4nderung|ansprechen|antwort|trait|chirurg|r\u00e9pon|"
    r"trata|cirug|respue|cambio|hospitali|panel|pcr|serolog|titer|antibod|"
    r"antik\u00f6rper|hearing aids?|implant|wheelchair|rollstuhl)|"
    # "Epilepsy EEG: negative"
    r"\b(?:eeg|ekg|ecg|emg|mri|mrt|ct|ultrasound|sonogra\w+|biops\w+)\Z|"
    r"[\w-]+-?(?:free|frei|vrij|freiheit)\b"
)
# What may stand in front of the finding without changing the question.
_OPENERS = {
    "en": r"(?:(?:is|are|was|were)\s+there|(?:does|did|has|have|had|do)\s+(?:he|she|you|"
    r"they|the\s+(?:patient|child|boy|girl|infant|baby))(?:\s+ever)?"
    r"(?:\s+(?:have|had|got|suffer(?:ed)?\s+from|experienced?|been))?|"
    r"(?:is|are|was|were)\s+(?:he|she|you|they|the\s+(?:patient|child|boy|girl|infant|"
    r"baby))\s+(?:having|experiencing|suffering\s+from)|any|an?|ever|"
    r"(?:family|past|personal|known|prior|previous)\s+history\s+of|history\s+of|"
    r"hx\s+of|(?:signs?|symptoms?|evidence|episodes?)\s+of|known|current|recent|"
    r"previous|associated)",
    "de": r"(?:(?:gibt|gab)\s+es|(?:hat|hatte)\s+(?:er|sie|der\s+patient|"
    r"die\s+patientin|das\s+kind)|leidet\s+(?:er|sie|der\s+patient|die\s+patientin)"
    r"\s+(?:an|unter)|bestehen|besteht|eine?n?|bekannte?r?|(?:hin|an)weise?\s+auf|"
    r"zeichen\s+(?:einer|eines|von)|anamnese\s+von)",
    "fr": r"(?:(?:signes?|ant\u00e9c\u00e9dents?|notion|\u00e9pisodes?|pr\u00e9sence)\s+(?:de|d')|"
    r"une?|des)",
    "es": r"(?:(?:signos?|antecedentes?|historia|episodios?|presencia)\s+de|una?)",
    "nl": r"(?:(?:tekenen|voorgeschiedenis|geschiedenis|episodes?)\s+van|een|bekende)",
}
# Prepositions that tie the finding to another question: "Vaccination for ...",
# "Diabetes with complications". "Pain in the legs" and "loss of hearing" pass.
_TIES = {
    "en": r"for|with|without|on|under|to|by|from|during|after|before|at|due|"
    r"requiring|causing|known",
    "de": r"mit|bei|f\u00fcr|unter|nach|wegen|ohne|zu|zur|zum|auf|vor|durch|gegen|seit",
    "fr": r"avec|sans|sous|pour|par|apr\u00e8s|avant|contre",
    "es": r"con|sin|bajo|por|para|tras|contra",
    "nl": r"met|bij|onder|voor|zonder|na|door|tegen|sinds",
}
# "Seizures observed: no" still asks for the seizures.
_EXISTS = {
    "en": r"present|observed|noted|reported|seen|found|detected|suspected",
    "de": r"vorhanden|bekannt|nachweisbar|aufgetreten|beobachtet|nachgewiesen",
    "fr": r"pr\u00e9sente?s?|observ\u00e9e?s?|connue?s?|constat\u00e9e?s?",
    "es": r"presentes?|observad[oa]s?|conocid[oa]s?",
    "nl": r"aanwezig|bekend|waargenomen|gezien",
}
# A last word that says how the finding is, not which one it is: "Seizures
# controlled", "Diabetes insulin-dependent", "Epilepsie bekannt".
_QUALIFIERS = {
    "en": r"[\w-]{2,}ed|[\w-]+-(?:dependent|requiring|bound|resistant|related)|dependent|"
    r"improving|worsening|resolving|persisting|persistent|ongoing|increasing|"
    r"productive|seasonal|active|inactive|stable|severe|mild|moderate|recurrent|"
    r"frequent|bilateral|unilateral|symmetric(?:al)?|familial|hereditary|acute|"
    r"chronic|progressive|resistant|refractory|bound|better|worse|itchy?|painful|"
    r"onset|control",
    "de": r"[\w-]*(?:ig|isch|lich|bar|iv|al|\u00e4r|ell|end|los|haft|t|en|ant|sam|frei)",
    "fr": r"[\w-]{2,}(?:\u00e9e?s?)|[\w-]*d\u00e9pendante?s?|familiale?s?|h\u00e9r\u00e9ditaires?|"
    r"stables?|actives?|actifs?|s\u00e9v\u00e8res?|r\u00e9sistante?s?|permanente?s?",
    "es": r"[\w-]{2,}(?:ad|id)[oa]s?|[\w-]*dependientes?|familiar(?:es)?|"
    r"hereditari[oa]s?|estables?|activ[oa]s?|graves?|resistentes?",
    "nl": r"(?:ge|be|ver|onder|on)\w+(?:d|t|en)|\w*afhankelijk|familiair|erfelijk|"
    r"stabiel|actief|ernstig|progressief|therapieresistent",
}
# "keine Auffaelligkeiten Gehoer: normal": the determiner belongs to what follows.
_DETERMINERS = frozenset("kein keine keiner aucun aucune ninguno ninguna geen".split())


# "Negative for:", "The patient denies:" with the findings on the lines below.
_NEGATIVE_HEADINGS = {
    "en": r"negative\s+for|den(?:ies|ied)(?:\s+any)?|no\s+(?:evidence|signs?|history)\s+of",
    "de": r"negativ\s+f\u00fcr|verneint(?:\s+(?:wird|werden|wurden?))?|"
    r"keine?\s+(?:hinweise?|anhalt)\s+(?:auf|f\u00fcr)",
    "fr": r"n\u00e9gati(?:f|ve)\s+pour|(?:nie|pas\s+de\s+signes?\s+de)",
    "es": r"negativ[oa]\s+para|niega|sin\s+(?:signos|evidencia)\s+de",
    "nl": r"negatief\s+voor|ontken(?:t|de)|geen\s+(?:tekenen|aanwijzingen)\s+(?:van|voor)",
}
_BULLET = re.compile(
    r"\s*(?:[-*+\u2022\u2023\u25aa\u25cf\u00b7\u2013\u2014]|\d{1,2}[.)](?=\s))\s*"
)
# "Epilepsy", "Breast cancer (aunt)": no sentence, no date.
_PLAIN_ITEM = re.compile(r"[^\d:.!?]+")
_MAX_PLAIN_ITEM_WORDS = 4


_INNER_DASH = re.compile(r".*\s[-\u2013]\s+(?=\w)")


class FormAnswer(NamedTuple):
    """One "label: answer" pair; offsets are exclusive at the end."""

    label_start: int
    label_end: int
    answer_start: int
    answer_end: int
    is_negative: bool
    # False if the answer is, or may be, about something else: "Medication for
    # epilepsy: none", "Seizures controlled: no"
    is_about_finding: bool


@lru_cache(maxsize=8)
def _form_pattern(language: str) -> re.Pattern[str]:
    if language not in _NEGATIVE_ANSWERS:
        language = "en"
    return re.compile(
        # The label is one clause on one line, up to the separator.
        r"(?<![^\W_])(?P<label>[^\W\d_][^\r\n\t.,;:?!()]{1,79}?)"
        r"(?:[^\S\r\n]*[:?][^\S\r\n]*|[^\S\r\n]+[-\u2013][^\S\r\n]+)"
        rf"(?:(?P<no>{_NEGATIVE_ANSWERS[language]})|{_POSITIVE_ANSWERS[language]})"
        # The answer stands alone: "no change" and "none since 2019" are text.
        r"(?=[^\S\r\n]*(?:$|[\r\n.,;()])"
        # Or the next label follows on the same line: "Fever: no Cough: yes".
        r"|[^\S\r\n]+(?P<next>[^\s:?]+)(?:[^\S\r\n]+[^\s:?]+){0,3}[^\S\r\n]*[:?](?:\s|$))"
    )


@lru_cache(maxsize=8)
def _label_patterns(
    language: str,
) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    return (
        re.compile(rf"(?:{_OPENERS[language]})\s+"),
        re.compile(rf"(?<![\w-])(?:{_TIES[language]})(?![\w-])"),
        re.compile(rf"\s+(?:{_EXISTS[language]})\Z"),
        re.compile(_QUALIFIERS[language]),
    )


# "Is the hypotonia improving", "Does the rash itch", "Sind die Anfaelle ..."
_STATE_QUESTION = re.compile(
    r"(?:is|are|was|were|does|do|did|has|have|had|can|ist|sind|war|waren|hat|haben|"
    r"kann|wird|werden|wurde|wurden|est|sont|es|son|est\u00e1|est\u00e1n|zijn|heeft)\s"
)


def _asks_for_a_finding(label: str, language: str) -> bool:
    """True if "no" to ``label`` rules out the finding it names.

    Only labels that are the bare finding pass, after "history of" and the like;
    any other label leaves the finding as the text around it has it.
    """
    language = language if language in _OPENERS else "en"
    opener, ties, exists, qualifier = _label_patterns(language)
    lowered = same_length_lower(label).rstrip()
    if about_finding_pattern(language).search(lowered) or _NOT_A_FINDING.search(
        lowered
    ):
        return False
    start = 0
    while match := opener.match(lowered, start):
        start = match.end()
    if _STATE_QUESTION.match(lowered, start):
        return False
    end = len(lowered)
    asks_existence = exists.search(lowered, start)
    if asks_existence:
        end = asks_existence.start()
    if ties.search(lowered, start, end):
        return False
    words = label[start:end].split()
    if len(words) < 2:
        return True
    # German nouns are capitalised; "Diabetes mellitus" ends like no adjective.
    last = words[-1]
    if language == "de" and not last.islower():
        return True
    return qualifier.fullmatch(last.lower()) is None


@lru_cache(maxsize=8)
def _heading_pattern(language: str, histories: tuple[str, ...]) -> re.Pattern[str]:
    if language not in _NEGATIVE_HEADINGS:
        language = "en"
    names = "|".join(map(re.escape, histories)) or "(?!)"
    return re.compile(
        rf"^[^\S\n]*(?:(?P<family>{names})|(?:[^\n:.;]{{0,40}}\s)?"
        rf"(?:{_NEGATIVE_HEADINGS[language]}))[^\S\n]*:[^\S\n]*$",
        re.MULTILINE,
    )


def find_heading_items(
    text: str,
    language: str,
    histories: Sequence[str],
    ends_list: Callable[[str], bool],
) -> Iterator[tuple[int, int, bool]]:
    """Lines listed under "Family history:" or "Negative for:".

    Yields the start and end of each line and whether the heading is about the
    family (``histories`` holds its names). The list goes on until a blank line,
    another heading, a sentence, or a line for which ``ends_list`` is true.
    """
    lowered = same_length_lower(text).replace("\r", "\n")
    pattern = _heading_pattern(normalize_language_code(language), tuple(histories))
    for heading in pattern.finditer(lowered):
        position = heading.end() + (2 if text.startswith("\r\n", heading.end()) else 1)
        bulleted = None
        while position < len(text):
            end = lowered.find("\n", position)
            end = end if end >= 0 else len(text)
            line = lowered[position:end]
            bullet = _BULLET.match(line)
            item = line[bullet.end() :] if bullet else line
            if bulleted is None:
                bulleted = bullet is not None
            if (
                not item.strip()
                or bulleted != (bullet is not None)
                or ":" in item
                or ends_list(item)
                or not bulleted
                and (
                    not _PLAIN_ITEM.fullmatch(item)
                    or len(item.split()) > _MAX_PLAIN_ITEM_WORDS
                )
            ):
                break
            yield position, end, heading.group("family") is not None
            position = end + (2 if text.startswith("\r\n", end) else 1)


def find_form_answers(text: str, language: str) -> Iterator[FormAnswer]:
    """Yield every "label: yes/no" pair of ``text``."""
    language = normalize_language_code(language)
    pattern = _form_pattern(language)
    for match in pattern.finditer(same_length_lower(text)):
        if match.group("next") and (
            match.group("no") in _DETERMINERS or not text[match.start("next")].isupper()
        ):
            continue
        # "Ataxia - new symptoms: none" asks for the part behind the dash only.
        dash = _INNER_DASH.match(match.group("label"))
        label_start = match.start("label") + (dash.end() if dash else 0)
        yield FormAnswer(
            label_start,
            match.end("label"),
            match.end("label"),
            match.end(),
            match.group("no") is not None,
            _asks_for_a_finding(text[label_start : match.end("label")], language),
        )
