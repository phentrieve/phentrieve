"""Does a relative named in a sentence have the finding, or is it about the patient?

"His brother has epilepsy" is family history. "Child of healthy parents with
microcephaly", "lives with his mother and has ataxia" and "noticed by his mother"
name a relative too, but describe the patient. The decision uses the words around
the relative, so it also works for languages without a spaCy model.
"""

import re
from collections.abc import Sequence
from enum import Enum
from functools import lru_cache

from phentrieve.utils import normalize_language_code


class FamilyRole(Enum):
    """What a relative mentioned in front of a finding does in the sentence."""

    # Subject or topic: everything up to the next subject is about the relative.
    EXPERIENCER = "experiencer"
    # Has the finding itself, by direct attachment ("a brother with epilepsy").
    ATTACHED = "attached"
    # The finding is located in the relative ("epilepsy in his mother").
    LOCATIVE = "locative"
    # Parentage, company, informant, healthy relative: not the finding's owner.
    BYSTANDER = "bystander"


# Words per language, as regex alternatives over lowered text.
_WORDS: dict[str, dict[str, str]] = {
    "en": {
        # Nouns for the patient, seen as somebody's child or as the case.
        "child": r"child|son|daughter|boy|girl|infant|baby|newborn|neonate|twin|"
        r"patient|proband|offspring|product|fetus|foetus|male|female|born|\w+born",
        "patient": r"(?:index )?patients?|proband|he|she|"
        r"the (?:child|boy|girl|infant|baby)|"
        r"our (?:child|boy|girl|infant|baby)|index case",
        "possessor": r"(?:of|to)\s+(?:the|our|this)\s+(?:(?:index )?patient|proband|"
        r"child|boy|girl|infant|baby|index case)",
        "parents": r"parents",
        "of_another_child": r"(?:of|to)\s+an?\s+(?:\S+\s+){0,2}(?:girl|boy|child|"
        r"infant|patient|man|woman)",
        "own_child": r"sons?|daughters?",
        "possessive": r"his|her|their|whose|\w+'s|\w+s'",
        "article": r"the|a|an|this|that|both|two|three|four|\d+|one|each|either",
        "origin": r"of|from",
        "agent": r"to|by|with|for|than|like|unlike",
        "locative": r"in",
        "stop": r"when|that|because|as|if|while|since|after|before|until|on|at",
        "object_verb": r"has|have|had",
        "conjunction": r"and|or|nor",
        "attached": r"with|who|whom|affected by|affected with|suffering from|"
        r"diagnosed with|known for|having",
        "relative": r"who",
        "own_verb": r"has|had|have|also has|also had|suffers|suffered|died|was|were",
        "healthy": r"healthy|unaffected|well|asymptomatic|unrelated|"
        r"non-?consanguineous|consanguineous|related",
        "copula": r"is|are|was|were|both|all|clinically|apparently",
        "company": r"lives?|living|lived|resides?|came|comes|accompanied|together|"
        r"attended|seen|presents?|presented|stays?",
        # Company words that fit in front of the locative: "seen in his mother"
        # and "kommt bei der Mutter vor" are about the finding.
        "stays_with": r"lives?|living|lived|resides?|stays?",
        "reports": r"report(?!edly)\w*|notic\w*|describ\w*|stat(?:e|es|ed)|mention\w*|"
        r"observ\w*|say|says|said|tells?|told|recall\w*|den(?:y|ies|ied)",
        # Said of parents only: a brother who noted cramps had them.
        "parent": r"mother|father|parents?|mum|mom|dad",
        "parents_report": r"(?:noted?|notes)(?! (?:to|with)\b)|(?:is|are|was|were) (?:\w+ )?(?:concern|worri)ed",
        "passive": r"was|were|is|are|been|to|having|herself|himself",
        "empty_history": r"unremarkable|non-?contributory|negative(?! for)|normal|none",
    },
    "de": {
        "child": r"kind|sohn|tochter|junge|m\u00e4dchen|s\u00e4ugling|baby|neugeborenes|"
        r"zwilling|patient|patientin|indexpatient|indexpatientin|knabe",
        "patient": r"patient(?:en|in)?|er|sie|(?:das|dem|unser) kind|"
        r"(?:der|dem) junge[n]?|(?:das|dem) m\u00e4dchen|indexpatient(?:en|in)?",
        "possessor": r"(?:des|der|vom|von der)\s+(?:kleinen\s+)?(?:patient(?:en|in)|"
        r"kindes|jungen|m\u00e4dchens|indexpatient(?:en|in))",
        "parents": r"eltern",
        "own_child": r"sohn|tochter|s\u00f6hne|t\u00f6chter",
        "genitive": r"eines|einer",
        "possessive": r"sein|seine|seiner|seinem|seinen|ihr|ihre|ihrer|ihrem|ihren|"
        r"deren|dessen",
        "article": r"der|die|das|den|dem|ein|eine|einen|einem|einer|beide|beiden|"
        r"zwei|drei|\d+",
        "origin": r"von|vom",
        "agent": r"mit|durch|laut|gem\u00e4\u00df|seitens|zur|zum|zu|f\u00fcr|wie",
        "locative": r"bei|beim",
        "stop": r"dass|weil|wenn|seit|nach|vor|in|im|auf|an|als|ob",
        "object_verb": r"hat|haben|hatte|hatten",
        "conjunction": r"und|oder|sowie|noch",
        "attached": r"mit|der|die|welche|welcher|erkrankt an|leidet an",
        "relative": r"der|die|welche|welcher",
        "own_verb": r"hat|haben|hatte|hatten|leidet|leiden|litt|litten|starb|"
        r"verstarb|ist|sind|war|waren",
        "healthy": r"gesund|gesunde|gesunder|gesunden|nicht betroffen|unauff\u00e4llig|"
        r"(?:nicht[- ]?)?konsanguin(?:e|er|en)?|nicht verwandt|nicht verwandte[rn]?|"
        r"blutsverwandt(?:e|er|en)?",
        "copula": r"ist|sind|war|waren|beide|beides|klinisch",
        "company": r"lebt|leben|lebend|wohnt|wohnen|wohnhaft|aufgewachsen|begleitet|"
        r"betreut|begleitung|anwesenheit|kommt|kam|gemeinsam|zusammen",
        "stays_with": r"lebt|leben|lebend|wohnt|wohnen|wohnhaft|aufgewachsen|betreut",
        "reports": r"bericht\w*|bemerk\w*|schilder\w*|beschreib\w*|beschrieb\w*|"
        r"beobacht\w*|erz\u00e4hl\w*|erw\u00e4hn\w*|vernein\w*|gibt|gab|geben|gaben|sagt|"
        r"sagte|aufgefallen|auffiel\w*",
        # "Der Mutter fiel eine Ptosis auf"
        "separated_report": r"(?:fiel\w*|f\u00e4llt|fallen)\s.*\sauf\b",
        "draws_attention": r"(?:fiel\w*|aufgefallen|auffiel\w*)\s.*(?:durch|mit|wegen)|"
        r"(?:durch|mit|wegen)\s.*aufgefallen",
        "parent": r"mutter|vater|eltern|kindsmutter|kindsvater",
        "parents_report": r"(?:sorgen|machen) sich",
        "passive": r"wird|wurde|wurden|worden",
        "own_history": r"eigenanamnese",
        "empty_history": r"unauff\u00e4llig|leer|negativ(?! f\u00fcr)|o\.?\s?b\.?|"
        r"nicht wegweisend",
    },
    "fr": {
        "child": r"enfant|fils|fille|gar\u00e7on|nourrisson|b\u00e9b\u00e9|nouveau-n\u00e9|patient|"
        r"patiente|jumeau|jumelle|n\u00e9|n\u00e9e|issu|issue",
        "patient": r"patiente?s?|il|elle|l'enfant|le gar\u00e7on|la fillette|"
        r"cet enfant|le nourrisson|propositus",
        "possessor": r"(?:du|de la|de l'|de cet|de cette)\s*(?:petite?\s+)?"
        r"(?:patiente?|enfant|gar\u00e7on|fillette|nourrisson|propositus)",
        "parents": r"parents",
        "own_child": r"fils|fille",
        # Without a possessive, "fille" is a girl and "fils" the patient.
        "bare_own_child_is_patient": "yes",
        "never_patient_with": r"fils",
        "possessive": r"sa|son|ses|leur|leurs|dont la|dont le",
        "article": r"le|la|les|l'|un|une|des|deux|trois|\d+|chaque",
        "origin": r"de|d'|du|des",
        "agent": r"par|avec|selon|pour|comme|\u00e0|au|aux",
        "locative": r"chez",
        "stop": r"que|qu'|quand|lorsque|depuis|dans|en|sur|car|si",
        "object_verb": r"a|ont|avait|avaient",
        "conjunction": r"et|ou|ni",
        "attached": r"avec|qui|atteinte?s? d(?:e|')|porteu(?:r|se)s? d(?:e|')|ayant|"
        r"pr\u00e9sentant|souffrant",
        "relative": r"qui",
        "own_verb": r"a|ont|avait|avaient|souffre|souffrent|est|\u00e9tait|pr\u00e9sente|"
        r"pr\u00e9sentent",
        "healthy": r"sains?|saines?|bonne sant\u00e9|bien portants?|indemnes?|"
        r"(?:non )?consanguins?|(?:non )?apparent\u00e9s?",
        "copula": r"est|sont|\u00e9tait|\u00e9taient|en|tous|deux|les",
        "company": r"vit|vivent|vivant|habite|r\u00e9side|accompagn\u00e9e?|venue?|h\u00e9berg\u00e9e?",
        "reports": r"rapport\w*|signal\w*|d\u00e9cri\w*|remarqu\w*|observ\w*|racont\w*|"
        r"constat\w*|mentionn\w*|not(?:e|ent|\u00e9|\u00e9es?|ait|aient)|dit|disent",
        "passive": r"\u00e9t\u00e9",
        "empty_history": r"sans particularit\u00e9|n\u00e9gatifs?|non contributifs?|"
        r"sans anomalie",
    },
    "es": {
        "child": r"ni\u00f1o|ni\u00f1a|hijo|hija|var\u00f3n|mujer|lactante|beb\u00e9|reci\u00e9n nacido|"
        r"paciente|gemelo|gemela|nacido|nacida|producto|probando",
        "patient": r"pacientes?|\u00e9l|ella|(?:el|la|este|esta) (?:ni\u00f1[oa]|lactante|"
        r"menor|beb\u00e9)|probando",
        "possessor": r"(?:del|de la|de este|de esta)\s+(?:paciente|ni\u00f1[oa]|lactante|"
        r"menor|beb\u00e9|probando)",
        "parents": r"padres",
        "own_child": r"hij[oa]s?",
        "possessive": r"su|sus|cuya|cuyo",
        "article": r"el|la|los|las|un|una|unos|unas|dos|tres|ambos|ambas|\d+",
        "origin": r"de|del",
        "agent": r"por|con|seg\u00fan|para|como|a|al",
        "locative": r"en",
        "stop": r"que|cuando|porque|desde|si|tras",
        "object_verb": r"tiene|tienen|ten\u00eda|tuvo|hay",
        "conjunction": r"y|e|o|u|ni",
        "attached": r"con|que|quien|afect[oa]d[oa]s? de|afectad[oa]s? de|"
        r"diagnosticad[oa]s? de",
        "relative": r"que|quien",
        "own_verb": r"tiene|tienen|ten\u00eda|tuvo|tuvieron|padece|padecen|sufre|"
        r"sufren|presenta|presentan|es|era",
        "healthy": r"san[oa]s?|(?:no )?consangu\u00edne[oa]s?|(?:no )?emparentad[oa]s?",
        "copula": r"es|son|est\u00e1|est\u00e1n|era|eran|ambos|ambas",
        "company": r"vive|viven|reside|acompa\u00f1ad[oa]|acude|acudi\u00f3|viene|vino",
        "reports": r"refier\w*|refiri\w*|informa\w*|describ\w*|not(?:a|an|\u00f3|aron|ado)|"
        r"observ\w*|relat\w*|cuent\w*|comenta\w*|report\w*|menciona\w*|dice\w*",
        "passive": r"sido|fue|fueron",
        "empty_history": r"sin inter\u00e9s|sin particularidades|negativos?|"
        r"no relevantes|no contributorios",
    },
    "nl": {
        "child": r"kind|zoon|dochter|jongen|meisje|zuigeling|baby|pasgeborene|"
        r"pati\u00ebnte?|tweeling|geboren",
        "patient": r"pati\u00ebnte?n?|hij|zij|ze|het (?:kind|meisje)|de jongen",
        "possessor": r"van\s+(?:de |het |deze |dit )?(?:pati\u00ebnte?|kind|jongen|meisje|"
        r"baby)",
        "parents": r"ouders",
        "own_child": r"zoon|dochter|zonen|dochters",
        "possessive": r"zijn|haar|hun|wiens|wier",
        "article": r"de|het|een|beide|twee|drie|\d+|elke",
        "origin": r"van|uit",
        "agent": r"door|met|volgens|voor|zoals|aan|naar",
        "locative": r"bij",
        "stop": r"dat|omdat|toen|sinds|in|op|als|na",
        "object_verb": r"heeft|hebben|had|hadden",
        "conjunction": r"en|of|noch",
        "attached": r"met|die|bekend met|lijdend aan",
        "relative": r"die",
        "own_verb": r"heeft|hebben|had|hadden|lijdt|lijden|leed|is|was|zijn|waren",
        "healthy": r"gezonde?|niet aangedaan|(?:niet[- ])?consanguine|"
        r"(?:niet )?verwante?",
        "copula": r"is|zijn|was|waren|beide|beiden",
        "company": r"woont|wonen|wonend|leeft|begeleid|vergezeld|kwam|komt|samen",
        "stays_with": r"woont|wonen|wonend|leeft",
        "reports": r"meld\w*|vertel\w*|beschrij\w*|beschreef|merk\w*|zeg\w*|zegt|zei|"
        r"rapporte\w*|zag|zagen|observe\w*|noem\w*",
        "passive": r"werd|werden",
        "empty_history": r"blanco|onopvallend|negatief(?! voor)|zonder bijzonderheden",
    },
}
# Family cues that name a section of the note, not a person.
HISTORY_CUES = frozenset(
    {
        "family history",
        "familienanamnese",
        "ant\u00e9c\u00e9dents familiaux",
        "antecedentes familiares",
        "familieanamnese",
        "fhx",
    }
)
_FAMILY_SIDES = (
    r"(?:m\u00fctter|v\u00e4ter)licherseits|[mp]aternel(?:le)?s?|[mp]atern[oa]s?|"
    r"van (?:moeders|vaders)(?:zijde|kant)"
)
_CLAUSE_SPLIT = re.compile(r"[,()\[\]:\u2013\u2014]")
# French elisions ("l'enfant") are two words, English possessives one.
_WORD = re.compile(r"(?:[cdjlmnst]|qu)'(?=\w)|[\w'-]+")
_MAX_MODIFIERS = 5
# "one of his brothers", "neither of his parents"
_PARTITIVES = (
    r"one|two|three|both|several|some|most|many|none|neither|either|each|eine[rs]?|"
    r"zwei|une?|deux|aucun|uno|una|dos|ninguno|een|twee|geen"
)


@lru_cache(maxsize=256)
def _whole(alternatives: str) -> re.Pattern[str]:
    """Pattern that matches one whole word or phrase of ``alternatives``."""
    return re.compile(rf"(?:{alternatives})\Z" if alternatives else r"(?!)")


@lru_cache(maxsize=256)
def _inside(alternatives: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)" if alternatives else r"(?!)")


@lru_cache(maxsize=256)
def _leading(alternatives: str) -> re.Pattern[str]:
    """Pattern for text that starts with one of ``alternatives``."""
    return re.compile(
        rf"[\s,]*(?:\([^)]*\)[\s,]*)?(?:{alternatives})(?!\w)"
        if alternatives
        else r"(?!)"
    )


def _words(language: str) -> dict[str, str]:
    return _WORDS.get(normalize_language_code(language), _WORDS["en"])


def mentions_patient(text: str, language: str) -> bool:
    """True if ``text`` names the patient as a person of its own.

    ``text`` is lowered and follows a relative; "the mother of the patient" is
    still about the mother.
    """
    words = _words(language)
    rest = _inside(words["possessor"]).sub(" ", text)
    return bool(_inside(words["patient"]).search(rest))


def opens_with_person(text: str, language: str, relatives: Sequence[str]) -> bool:
    """True if the first clause of ``text`` (lowered) starts or ends with a person.

    "patient with ataxia", "beim Kind eine Ptosis", "die Eltern sind gesund",
    "cataracte chez le patient".
    """
    words = _words(language)
    clause = _CLAUSE_SPLIT.split(text, maxsplit=1)[0].strip(" .;!?")
    article = rf"(?:(?:{words['article']})\s+)?"
    people = "|".join([words["child"], words["patient"], *map(re.escape, relatives)])
    own_history = words.get("own_history", "(?!)")
    return bool(
        re.match(
            rf"(?:{own_history}|(?:(?:{words['locative']})\s+)?{article}"
            rf"(?:{people}))(?!\w)",
            clause,
        )
        or re.search(
            rf"(?<!\w)(?:{words['locative']})\s+{article}(?:{words['patient']})\Z",
            clause,
        )
    )


def is_empty_history(text: str, language: str) -> bool:
    """True if ``text`` (lowered) opens like an empty family history: "none"."""
    return _leading(_words(language)["empty_history"]).match(text) is not None


def is_generic_person(word: str, language: str) -> bool:
    """True for nouns such as "child" or "patient" that name no finding."""
    words = _words(language)
    return bool(
        _whole(words["child"]).match(word) or _whole(words["patient"]).match(word)
    )


def _is_healthy(modifiers: list[str], right: str, words: dict[str, str]) -> bool:
    if _inside(words["healthy"]).search(" ".join(modifiers)):
        return True
    return bool(
        re.match(
            rf"\s*(?:(?:{words['copula']})\s+)*(?:{words['healthy']})(?!\w)", right
        )
    )


def _noun_phrase(
    left: list[str], words: dict[str, str]
) -> tuple[list[str], str, str, list[str]]:
    """Split the words before a relative.

    Returns the modifiers of the relative ("healthy", "older"), its determiner
    ("his"), the word that governs the phrase ("of", "with", "has") and what
    stands before that.
    """
    rest = list(left)
    modifiers: list[str] = []
    determiner = ""
    stop = _whole(
        "|".join(
            words[key]
            for key in (
                "origin", "agent", "locative", "stop", "object_verb",
                "conjunction", "patient", "own_verb",
            )
        )
    )  # fmt: skip
    while rest and len(modifiers) <= _MAX_MODIFIERS:
        word = rest[-1]
        if _whole(words["possessive"]).match(word):
            determiner = rest.pop()
        elif _whole(words["article"]).match(word):
            determiner = determiner or word
            rest.pop()
        elif determiner or stop.match(word):
            return modifiers, determiner, rest.pop(), rest
        else:
            modifiers.append(rest.pop())
    return modifiers, determiner, "", rest


def classify_family_cue(
    sentence: str,
    cue_start: int,
    cue_end: int,
    language: str,
    relatives: Sequence[str] = (),
) -> FamilyRole:
    """Role of the relative at ``sentence[cue_start:cue_end]`` (lowered text).

    ``relatives`` are the words of the language for family members.
    """
    words = _words(language)
    cue = sentence[cue_start:cue_end]
    right = sentence[cue_end:]
    if cue in HISTORY_CUES:
        # "Family history unremarkable, seizures since birth" has no owner to add.
        empty = (
            rf"[\s:]*(?:(?:{words['copula']})\s+)?(?:{words['empty_history']})(?!\w)"
        )
        return FamilyRole.BYSTANDER if re.match(empty, right) else FamilyRole.ATTACHED

    # "Der Onkel muetterlicherseits hatte ..."
    right = re.sub(rf"\A\s*(?:{_FAMILY_SIDES})(?!\w)", "", right)
    of_patient = _leading(words["possessor"]).match(right)
    if of_patient:
        right = right[of_patient.end() :]
    # "Kind gesunder, nicht verwandter Eltern": this comma ends no phrase, but the
    # one in "Mutter gesund, Vater mit Hypertonie" does. The second adjective of
    # the parents can be blanked out as a pseudo negation.
    is_parents = _whole(words["parents"]).match(cue) is not None
    optional = "?" if is_parents else ""
    before_cue = sentence[:cue_start]
    comma = re.search(
        rf"(?<!\w)(?:{words['healthy']})\s*(,)\s*"
        rf"(?:{words['healthy']}){optional}\s*\Z",
        before_cue,
    )
    if comma:
        people = "|".join(map(re.escape, relatives))
        clause = _CLAUSE_SPLIT.split(before_cue[: comma.start(1)])[-1]
        if not _inside(people).search(clause):
            before_cue = before_cue[: comma.start(1)] + " " + before_cue[comma.end(1) :]
    left = _WORD.findall(_CLAUSE_SPLIT.split(before_cue)[-1])
    modifiers, determiner, governor, rest = _noun_phrase(left, words)
    before = " ".join(rest)
    possessive = _whole(words["possessive"]).match(determiner) is not None
    # "a brother with X", "his mother, who has X", "father: X", "brother has X"
    attached = _leading(words["attached"]).match(right) is not None
    has_it = (
        attached
        or right.lstrip().startswith(":")
        or _leading(words["own_verb"]).match(right) is not None
    )
    healthy = _is_healthy(modifiers, right, words)

    # "Bei der Mutter beobachtet" is no report of the mother.
    is_locative = _whole(words["locative"]).match(governor) is not None
    if (not is_locative and _is_reporting(right, words)) or (
        _whole(words.get("parent", "")).match(cue)
        and _leading(words.get("parents_report", "")).match(right)
    ):
        return FamilyRole.BYSTANDER

    if (
        _whole(words["own_child"]).match(cue)
        and not possessive
        and not of_patient
        # "fils avec autisme" is a relative, "fille avec autisme" can be a girl
        and not (attached and _whole(words.get("never_patient_with", "")).match(cue))
        # "The daughter of his sister", "the daughter of a man with X"
        and not _of_relative(right, words, relatives)
        and not _leading(words.get("of_another_child", "")).match(right)
        and (
            "bare_own_child_is_patient" in words
            or _leading(words["origin"]).match(right)
            or _leading(words.get("genitive", "")).match(right)
            or _inside(words["parents"]).search(_CLAUSE_SPLIT.split(right)[0])
        )
    ):
        return FamilyRole.BYSTANDER  # "Second son of ...", "Tochter gesunder Eltern"

    if (
        is_parents
        and not possessive
        and _inside(words["child"]).search(" ".join([*rest, governor, *modifiers]))
        and not _inside(words["own_verb"]).search(before)
    ):
        # "First child of healthy parents with X", "Kind gesunder Eltern mit X".
        # "Kind von Eltern mit Epilepsie": nothing says that the child has it.
        if attached and not modifiers:
            return FamilyRole.ATTACHED
        return FamilyRole.BYSTANDER

    if governor and _whole(words["conjunction"]).match(governor):
        with_patient = rest and mentions_patient(f" {rest[-1]}", language)
        in_company = _inside(f"{words['company']}|{words['object_verb']}").search(
            before
        )
        if with_patient or healthy or (in_company and not has_it):
            return FamilyRole.BYSTANDER  # "the patient and his brother have X"
        return FamilyRole.EXPERIENCER

    if governor and _whole(words["company"]).match(governor):
        return FamilyRole.BYSTANDER  # "in Begleitung der Mutter"

    if governor and _whole(words["copula"]).match(governor):
        if mentions_patient(f" {before} ", language):
            if _leading(words.get("of_another_child", "")).match(right):
                return FamilyRole.ATTACHED  # "He is the brother of a girl with X"
            return FamilyRole.BYSTANDER  # "Patients 1 and 2 are sisters with X"

    if is_locative:
        # "A girl with X had a variant that was present in her father"
        if _inside(words.get("stays_with", words["company"])).search(before) or (
            _inside(words["company"]).search(before)
            and _inside(f"{words['child']}|which").search(before)
        ):
            return FamilyRole.ATTACHED if attached else FamilyRole.BYSTANDER
        return FamilyRole.LOCATIVE

    if governor and _whole(
        f"{words['origin']}|{words['agent']}|{words['object_verb']}"
    ).match(governor):
        from_origin = _whole(words["origin"]).match(governor)
        if from_origin and rest and _whole(_PARTITIVES).match(rest[-1]):
            return FamilyRole.EXPERIENCER  # "one of his brothers has X"
        if (
            from_origin
            and not rest
            and _leading(words["passive"]).match(right)
            and _inside(words["reports"]).search(right)
        ):
            return FamilyRole.BYSTANDER  # "Von der Mutter wurde X bemerkt"
        relative_clause = _leading(words["relative"]).match(right)
        in_company = _inside(words["company"]).search(before)
        if healthy or ((is_parents or in_company) and not relative_clause):
            return FamilyRole.BYSTANDER
        if attached:
            return FamilyRole.ATTACHED
        if from_origin and not _inside(words["child"]).search(before):
            return FamilyRole.LOCATIVE  # "epilepsy of the mother"
        return FamilyRole.BYSTANDER

    if healthy and not (modifiers and _leading(words["own_verb"]).match(right)):
        return FamilyRole.BYSTANDER  # "Healthy parents, severe ataxia"
    return FamilyRole.ATTACHED if has_it else FamilyRole.EXPERIENCER


def _of_relative(right: str, words: dict[str, str], relatives: Sequence[str]) -> bool:
    """True if ``right`` starts with "of his sister"."""
    people = "|".join(map(re.escape, relatives)) or "(?!)"
    return bool(
        re.match(
            rf"\s*(?:{words['origin']})\s+(?:{words['possessive']})\s+"
            rf"(?!(?:{words['parents']})(?!\w))(?:{people})(?!\w)",
            right,
        )
    )


def _is_reporting(right: str, words: dict[str, str]) -> bool:
    """True if the relative reports ("la mere rapporte des convulsions")."""
    clause = _CLAUSE_SPLIT.split(right.lstrip(" ,"))[0].rstrip(" .;!?")
    following = _WORD.findall(clause)
    if any(_whole(words["passive"]).match(word) for word in following[:4]):
        return False
    reports = _whole(words["reports"])
    if _inside(words.get("draws_attention", "")).search(clause):
        return False  # "Der Vater fiel durch eine Ataxie auf"
    if any(reports.match(word) for word in following[:4]):
        return True
    if separated := words.get("separated_report"):
        # "Die Mutter hat mehrfach Krampfanfaelle beobachtet"
        return bool(
            re.match(rf"\s*{separated}", clause)
            or (
                following
                and _whole(words["object_verb"]).match(following[0])
                and reports.match(following[-1])
                and not _inside(words["passive"]).search(clause)
            )
        )
    return False
