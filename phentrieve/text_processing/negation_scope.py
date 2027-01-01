"""What a negation says nothing about.

"The cause of the cardiomyopathy was not identified", "No treatment for epilepsy"
and "Neither the ataxia nor the tremor responded" all hold a negation next to a
finding the patient has. The rules here recognise the constructions in which the
negated thing is not the finding. Where a text can be read both ways, they leave
the finding alone: a present finding must not disappear.
"""

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple

from phentrieve.text_processing.cleaners import same_length_lower
from phentrieve.text_processing.family_context import is_generic_person
from phentrieve.utils import normalize_language_code

# Nouns whose absence leaves the finding they refer to untouched, as regex
# alternatives over lowered text.
_ABOUT_A_FINDING = {
    "en": r"causes?|a?etiolog(?:y|ies)|bas[ie]s|reasons?|explanations?|origins?|"
    r"triggers?|triggering factors?|risk factors?|genes?|mutations?|variants?|"
    r"linkage|associations?|correlations?|onset|courses?|outcomes?|"
    r"progress(?:ion)?|worsening|deterioration|aggravation|exacerbations?|"
    r"improvements?|recovery|resolution|remission|relief|reductions?|increases?|"
    r"decreases?|changes?|recurrences?|complications?|consequences?|treatments?|"
    r"therap(?:y|ies)|medications?|drugs?|surger(?:y|ies)|operations?|"
    r"interventions?|prophylaxis|hospitali[sz]ations?|admissions?|responses?|"
    r"benefits?|effects?|control|diagnos[ie]s|tests?|testing|screening",
    "de": r"ursachen?|\u00e4tiologie|erkl\u00e4rung(?:en)?|gr\u00fcnde?|ausl\u00f6ser|"
    r"risikofaktor(?:en)?|gene?|mutation(?:en)?|varianten?|zusammenhang|beginn|"
    r"verlauf|progress|progression|progredienz|verschlechterung(?:en)?|zunahme|"
    r"abnahme|besserung|verbesserung(?:en)?|remission|r\u00fcckbildung|rezidive?|"
    r"exazerbation(?:en)?|komplikation(?:en)?|folgesch\u00e4den|behandlung(?:en)?|"
    r"therapien?|\w{4,}therapie|medikamente?|medikation(?:en)?|einnahme|"
    r"operation(?:en)?|op|eingriffe?|prophylaxe|impfung(?:en)?|\w*versorgung|"
    r"hospitalisierung(?:en)?|krankenhausaufenthalte?|ansprechen|nutzen|"
    r"wirkung|effekt|diagnostik|diagnose",
    "fr": r"causes?|\u00e9tiologies?|origines?|explications?|facteurs?|"
    r"d\u00e9clencheurs?|g\u00e8nes?|mutations?|variants?|d\u00e9but|\u00e9volution|progression|"
    r"aggravations?|am\u00e9liorations?|r\u00e9mission|r\u00e9cidives?|complications?|"
    r"traitements?|m\u00e9dicaments?|m\u00e9dications?|chirurgies?|op\u00e9rations?|"
    r"interventions?|hospitalisations?|vaccinations?|vaccins?|r\u00e9ponses?|"
    r"effets?|b\u00e9n\u00e9fice|diagnostic|contr\u00f4le",
    "es": r"causas?|etiolog\u00edas?|or\u00edgen(?:es)?|explicaci(?:\u00f3n|ones)|"
    r"factor(?:es)?|desencadenantes?|gen(?:es)?|mutaci(?:\u00f3n|ones)|variantes?|"
    r"inicio|evoluci\u00f3n|progresi\u00f3n|empeoramiento|agravamiento|mejor\u00eda|"
    r"remisi\u00f3n|recidivas?|complicaci(?:\u00f3n|ones)|tratamientos?|"
    r"medicamentos?|medicaci\u00f3n|cirug\u00edas?|operaci(?:\u00f3n|ones)|"
    r"intervenci(?:\u00f3n|ones)|hospitalizaci(?:\u00f3n|ones)|vacunas?|"
    r"vacunaci(?:\u00f3n|ones)|respuestas?|efectos?|beneficio|diagn\u00f3stico|control",
    "nl": r"oorza(?:ak|ken)|etiologie|verklaring(?:en)?|triggers?|risicofactoren|"
    r"gen(?:en)?|mutaties?|varianten?|begin|beloop|progressie|verslechtering|"
    r"toename|afname|verbetering|remissie|recidie(?:f|ven)|complicaties?|"
    r"behandeling(?:en)?|therapie(?:\u00ebn)?|medicijnen|medicatie|operaties?|"
    r"ingre(?:ep|pen)|ziekenhuisopnames?|vaccinaties?|respons|effect(?:en)?|"
    r"diagnose|controle",
}
# "no known cause": words that can stand between the negation and such a noun.
_ADJECTIVES = {
    "en": r"known|clear|obvious|apparent|definite|definitive|specific|underlying|"
    r"identifiable|genetic|further|other|significant|relevant|major|additional|"
    r"current|previous|prior|regular|medical|surgical|pathogenic|anti\w+|"
    r"long-term|causative|substantial|convincing|"
    r"[\w-]+(?:al|ic|ar|ous|ive|able|ible|ary)(?:\s+(?:or|and))?",
    "de": r"(?:bekannt|klar|eindeutig|sicher|genetisch|weiter|ander|relevant|"
    r"wesentlich|deutlich|spezifisch|aktuell|medikament\u00f6s|operativ|pathogen|"
    r"regelm\u00e4\u00dfig)e[nrs]?",
    "fr": r"autres?|nouve(?:au|lle)s?",
    "es": r"otr[oa]s?|nuev[oa]s?",
    "nl": r"bekende|duidelijke|specifieke|genetische|andere|verdere|relevante",
}
_NO = {
    "en": r"no|without(?:\s+any)?|not\s+any|"
    r"not\s+(?:on|under|receiv\w+|tak\w+|requir\w+|need\w*|undergo\w*)(?:\s+any)?",
    "de": r"kein|keine|keinen|keiner|keinem|keinerlei|ohne",
    "fr": r"aucune?|pas\s+de|pas\s+d'|sans",
    "es": r"sin|no\s+hay|no\s+hubo|ning\u00fan|ninguna",
    "nl": r"geen|zonder",
}
# "no treatment or seizures", "no drug allergies" do exclude a finding.
_LIST_GOES_ON = {
    "en": r"\s*,|\s+(?!(?:of|for|in|on|to|with|under|over|after|since|from|by|at|"
    r"during|because|despite|that|which|is|are|was|were|has|have|could|known|"
    r"found|identified|needed|required|given)\b)\w",
    "de": r"\s*,|\s+(?:und|oder|sowie|noch)\b",
    "fr": r"\s*,|\s+(?:et|ou|ni)\b",
    "es": r"\s*,|\s+(?:y|e|o|u|ni)\b",
    "nl": r"\s*,|\s+(?:en|of|noch)\b",
}
# "neither", "nor", and the determiners of something that is known to exist.
_NEITHER_THE = {
    "en": ("neither", "nor", r"the|his|her|their|these|this"),
    "de": ("weder", "noch", r"der|die|das|den|dem|seine?|ihre?|diese[rs]?"),
    "nl": ("noch", "noch", r"de|het|zijn|haar|deze"),
}
# German "nie" negates a finding only in front of a noun: "nie Krampfanfaelle",
# "nie eine Zyanose"; not in "nie laufen gelernt", "nie in Behandlung wegen" or
# "nie operierte Gaumenspalte".
_NEVER_WITHOUT_NOUN = re.compile(
    r"\b[Nn]ie(?:mals)?\b(?!\s+(?!(?:operiert|behandelt|therapiert|korrigiert|"
    r"diagnostiziert)e)(?:(?:an|unter|\u00fcber|wieder|\w+e[nrsm]?)\s+){0,2}"
    r"[A-Z\u00c4\u00d6\u00dc])"
)

# "possible X", "suspected X": the finding is open, not excluded. "Positive for X"
# and "refiere X" open an item of their own as well.
_HEDGES = {
    "en": r"possibl[ey]|probabl[ey]|suspected|suspicion\s+(?:of|for)|likely|"
    r"presumed|presumably|questionable|perhaps|maybe|positive\s+for",
    "de": r"m\u00f6glich(?:erweise|e|er|es|en|em)?|wahrscheinlich(?:e|er|es|en|em)?|"
    r"vermutlich(?:e|er|es|en|em)?|mutma\u00dflich(?:e|er|es|en|em)?|"
    r"(?:der\s+)?verdacht\s+auf|v\.\s?a\.|va\b|fraglich(?:e|er|es|en|em)?|evtl\.?|"
    r"eventuell(?:e|er|es|en|em)?|vielleicht|positiv\s+f\u00fcr",
    "fr": r"possiblement|possibles?|probablement|probables?|"
    r"(?:une\s+)?suspicion\s+d(?:e\b|')|suspect\u00e9e?s?|peut-\u00eatre|\u00e9ventuel(?:le)?s?|"
    r"positi(?:f|ve)\s+pour|pr\u00e9sence\s+d(?:e\b|')",
    "es": r"posible(?:s|mente)?|probable(?:s|mente)?|(?:con\s+)?sospecha\s+de|"
    r"presunt[oa]s?|quiz\u00e1s?|tal\s+vez|positiv[oa]\s+para|presencia\s+de|refiere",
    "nl": r"mogelijke?|waarschijnlijke?|vermoedelijke?|(?:een\s+)?verdenking\s+op|"
    r"(?:een\s+)?vermoeden\s+van|verdacht\s+voor|misschien|positief\s+voor|wel",
}
# "suspicion d'ataxie" has no space behind the elision.
_HEDGE_END = r"(?:(?<=')|(?!\w))"
_HEDGES_BEHIND = {
    "fr": r"possibles?|probables?|suspect\u00e9e?s?|\u00e9ventuel(?:le)?s?",
    "es": r"posibles?|probables?|sospechad[oa]s?",
}
_AND_WORDS = {
    "en": r"and|with|but", "de": r"und|sowie|mit", "fr": r"et|avec", "es": r"y|e|con",
    "nl": r"en|met",
}  # fmt: skip
_INDEFINITE = {
    "en": r"an?", "de": r"eine?[nrsm]?", "fr": r"une?|des", "es": r"una?s?|unos",
    "nl": r"een",
}  # fmt: skip

# Verbs that end the first part of a clause whose verb comes second.
_FINITE = {
    "en": r"has|have|had|is|are|was|were|shows|showed|did|does|do|could|can|would|"
    r"may|might|will",
    "de": r"hat|haben|hatte|hatten|ist|sind|war|waren|wurde|wurden|wird|werden|"
    r"konnte|konnten|kann|k\u00f6nnen|lag|lagen|besteht|bestehen|zeigt|zeigte",
    "nl": r"heeft|hebben|had|is|zijn|was|waren|werd|werden|wordt|worden|kon|konden|"
    r"kan|kunnen",
}
_PREPOSITIONS = {
    "en": r"of|in|on|at|with|without|for|from|by|to|during|after|before|between|"
    r"within|under|over|due|associated|related|responsible|explaining|causing|"
    r"affecting|known|as|about|per|via|despite|since|until",
    "de": r"bei|beim|im|in|ins|am|an|mit|ohne|von|vom|nach|seit|f\u00fcr|zur|zum|zu|"
    r"auf|unter|trotz|durch|laut|aufgrund|wegen|gegen|\u00fcber|vor|aus",
    "nl": r"bij|in|met|zonder|van|voor|na|sinds|tijdens|door|op|onder|over|uit|"
    r"volgens|wegens|ondanks|tot|aan|per",
}
# "signs of ataxia": this preposition belongs to the phrase, unless a determiner
# follows ("recurrence of the seizures").
_OF = {"en": "of", "de": "von", "nl": "van"}
# The clause of the negated verb starts behind these.
_SUBORDINATORS = {
    "en": r"while|when|whereas|because|if|that|which|who|whom|whose|where|although",
    "de": r"w\u00e4hrend|wenn|weil|dass|ob|nachdem|bevor|da|obwohl|sodass|denn",
    "nl": r"terwijl|toen|omdat|dat|die|nadat|voordat|hoewel|zodat|want",
}
# A noun with one of these is known to exist: "the ataxia was not noted at birth".
_DEFINITE = {
    "en": r"the|his|her|their|its|this|these|\w+'s",
    "de": r"der|die|das|den|dem|des|seine?|ihre?|diese[rs]?",
    "nl": r"de|het|zijn|haar|hun|deze|dit",
}
_LIST_WORDS = {
    "en": r"and|or|nor|as well as", "de": r"und|oder|sowie|noch", "nl": r"en|of|noch",
}  # fmt: skip
_OPENING_ADVERBS = {
    "en": r"clinically|so far|otherwise|also|however|furthermore|moreover|there|it",
    "de": r"\w+isch|bisher|bislang|aktuell|zudem|ferner|weiterhin|auch|dabei|hier|"
    r"es|hierbei|au\u00dferdem|zus\u00e4tzlich|insgesamt|ebenso",
    "nl": r"\w+isch|ook|verder|daarnaast|er|hierbij|actueel",
}
# "not present at birth", "not seen until age 3", "not found in his sister":
# the finding can be there at another time or in another person.
_ELSEWHERE = {
    "en": r"(?:at|on)\s+(?:birth|presentation|onset|first|admission|(?:the|that)\s+"
    r"time|the\s+age|age|\d)|until|till|before|prior|initially|previously|"
    r"earlier|then|yet|anymore|any\s+more|again|as|to|by\s+(?:the|his|her)|"
    r"(?:on|by|at|during)\s+(?:\w+\s+){0,2}(?:prenatal|antenatal|fetal|foetal|"
    r"neonatal|newborn|infancy|childhood|pregnancy)|"
    r"in\s+(?!(?:(?:this|our|the|either|any|both|these)\s+(?:\w+\s+){0,2})?"
    r"(?:patients?|child|children|boy|girl|proband|infant|case)\b)\w+",
    "de": r"bis|vor|in|bei\s+(?:geburt|den|der|dem|anderen|seine[mrn]|ihre[mrn])|beim",
    "nl": r"tot|voor|in|bij",
}
_AT_ANOTHER_TIME = {
    "en": r"initially|previously|formerly",
    "de": r"fr\u00fcher|zun\u00e4chst|initial|anfangs|anf\u00e4nglich|damals|zuvor|vorher|"
    r"postnatal|pr\u00e4natal|geburt|erstmals",
    "nl": r"eerder|vroeger|aanvankelijk|destijds|geboorte|prenataal",
}
# "Seizures were absent" excludes the seizures, while absent reflexes, speech or
# kidneys are the finding. Only words that name a symptom or a disease count.
_SYMPTOM = re.compile(
    r"\b(?:problems|difficulties|symptoms|episodes|attacks|seizures?|convulsions|fevers?|chills|pains?|\w*aches?|cough|rash|rashes|"
    r"o?edemas?|vomiting|nausea|diarrh?o?eas?|tremors?|clonus|murmurs?|weakness|"
    r"swelling|stiffness|bleeding|bruising|itching|fatigue|delays?|regression|"
    r"deformit(?:y|ies)|jaundice|clefts?|cysts?|tumou?rs?|stones|spasms?|"
    r"infections?|contractures?|abnormalit(?:y|ies)|malformations?|"
    r"anomal(?:y|ies)|chorea|(?:dys|a)pno?ea|tachypno?ea|ptosis|nystagmus|"
    r"strabismus|autism|spasticity|rigidity|cataracts?|"
    r"\w{3,}(?:itis|osis|[ao]emia|uria|megaly|algia|paresis|plegia|pathy|penia|"
    r"trophy|rrhagia|phobia|kinesia|tonia|phagia|cardia|cephaly|tension|oma)|"
    r"ataxia)\Z"
)
_CLAUSE_END = re.compile(r"[;:!?](?=\s)|(?<=[^\W\d_]{3})\.(?=\s)")
_PLURAL_VERB = {
    "en": r"were|are|have", "de": r"wurden|waren|sind|konnten|haben|lagen",
    "nl": r"werden|waren|zijn|konden|hebben",
}  # fmt: skip


def has_plural_verb(text: str, language: str) -> bool:
    """True if ``text``, a subject's predicate, is plural: "... were not seen"."""
    verbs = _PLURAL_VERB.get(normalize_language_code(language), "(?!)")
    return re.search(_whole(verbs), text) is not None


def _whole(alternatives: str) -> str:
    return rf"(?<![\w-])(?:{alternatives})(?![\w-])"


@lru_cache(maxsize=8)
def about_finding_pattern(language: str) -> re.Pattern[str]:
    """Nouns such as "cause", "treatment" or "progression" in lowered text."""
    return re.compile(_whole(_ABOUT_A_FINDING.get(language, _ABOUT_A_FINDING["en"])))


@lru_cache(maxsize=8)
def _no_treatment_pattern(language: str) -> re.Pattern[str]:
    language = language if language in _NO else "en"
    return re.compile(
        rf"(?<![\w-])(?:{_NO[language]})\s*(?:(?:{_ADJECTIVES[language]})\s+){{0,3}}"
        rf"{_whole(_ABOUT_A_FINDING[language])}(?!{_LIST_GOES_ON[language]})"
    )


@lru_cache(maxsize=8)
def _neither_the_pattern(
    language: str, relatives: tuple[str, ...]
) -> re.Pattern[str] | None:
    if language not in _NEITHER_THE:
        return None
    neither, nor, definite = _NEITHER_THE[language]
    people = "|".join(map(re.escape, relatives)) or "(?!)"
    return re.compile(
        rf"(?<![\w-])({neither})\s+(?:{definite})\s+(?!(?:{people})(?!\w))"
        rf"[^.;\n]{{1,120}}?(?<![\w-])({nor})(?![\w-])"
    )


def uninvolved_cue_spans(
    text: str, language: str, relatives: Sequence[str] = ()
) -> list[tuple[int, int]]:
    """Negation cues in ``text`` that do not exclude a finding.

    ``relatives`` are the words for family members: "neither the mother nor the
    father has a cataract" does exclude one.
    """
    language = normalize_language_code(language)
    lowered = same_length_lower(text)
    spans = [m.span() for m in _no_treatment_pattern(language).finditer(lowered)]
    if pattern := _neither_the_pattern(language, tuple(relatives)):
        for match in pattern.finditer(lowered):
            spans += [match.span(1), match.span(2)]
    if language == "de":
        spans += [m.span() for m in _NEVER_WITHOUT_NOUN.finditer(text)]
    return spans


@lru_cache(maxsize=8)
def _new_item_pattern(language: str, with_article: bool) -> re.Pattern[str]:
    language = language if language in _HEDGES else "en"
    joined = rf"(?:,\s*(?:(?:{_AND_WORDS[language]})\s+)?|(?<!\w)(?:{_AND_WORDS[language]})\s+)"
    article = rf"(?:(?:{_INDEFINITE[language]})\s+)"
    pattern = rf"{joined}{article}?(?:{_HEDGES[language]}){_HEDGE_END}"
    if language in _HEDGES_BEHIND:
        # "pas d'ataxie, epilepsie probable"
        disjunctive = "ou|ni|o|u"
        pattern += (
            rf"|{joined}(?:(?!(?:{disjunctive}|{_AND_WORDS[language]})\s)[\w'\u2019-]+\s+)"
            rf"{{1,3}}(?:{_HEDGES_BEHIND[language]})(?!\w)"
        )
    if with_article:
        additive = _AND_WORDS[language].split("|")[0]
        pattern += rf"|(?<!\w)(?:{additive})\s+{article}"
    return re.compile(pattern)


def find_new_item(
    text: str, start: int, end: int, language: str, *, with_article: bool = False
) -> re.Match[str] | None:
    """Where a negated list ends because an item opens a finding of its own.

    "No ataxia, possible scoliosis" leaves the scoliosis open; "no possible
    ataxia" does not. ``with_article``: "no hydronephrosis and a solitary kidney".
    ``text`` is lowered.
    """
    pattern = _new_item_pattern(normalize_language_code(language), with_article)
    return pattern.search(text, start, end)


def opens_with_hedge(text: str, language: str) -> bool:
    """True if ``text`` (lowered) starts with "possible", "suspected", ..."""
    language = normalize_language_code(language)
    hedges = _HEDGES.get(language, _HEDGES["en"])
    return re.match(rf"\s*(?:{hedges}){_HEDGE_END}", text) is not None


class _SubjectPatterns(NamedTuple):
    subordinator: re.Pattern[str]
    finite: re.Pattern[str]
    list_word: re.Pattern[str]
    preposition: re.Pattern[str]
    adverb: re.Pattern[str]
    definite: re.Pattern[str]
    indefinite: re.Pattern[str]
    elsewhere: re.Pattern[str]
    other_time: re.Pattern[str]


@lru_cache(maxsize=8)
def _subject_patterns(language: str) -> _SubjectPatterns:
    finite = _whole(_FINITE[language])
    return _SubjectPatterns(
        re.compile(_whole(_SUBORDINATORS[language])),
        re.compile(finite),
        re.compile(_whole(_LIST_WORDS[language])),
        re.compile(_whole(_PREPOSITIONS[language])),
        re.compile(rf"\s*(?:{_OPENING_ADVERBS[language]})\s*\Z"),
        re.compile(rf"\s*(?:{_DEFINITE[language]})(?!\w)"),
        re.compile(rf"\s*(?:{_INDEFINITE[language]})(?!\w)"),
        re.compile(rf"\s+(?:{_ELSEWHERE[language]})(?!\w)"),
        re.compile(_whole(_AT_ANOTHER_TIME[language])),
    )


def _open_bracket(text: str) -> int:
    """Index of the last "(" of ``text`` that is not closed, or -1."""
    depth = 0
    for index in range(len(text) - 1, -1, -1):
        if text[index] == ")":
            depth += 1
        elif text[index] == "(":
            if not depth:
                return index
            depth -= 1
    return -1


def _clause_start(clause: str, patterns: _SubjectPatterns, language: str) -> int:
    """Start of the clause that runs up to the end of ``clause``."""
    start = _open_bracket(clause) + 1
    for mark in (_CLAUSE_END, patterns.subordinator):
        for match in mark.finditer(clause, start):
            start = match.end()
    # "She has ataxia and fever was not seen", "Ataxia persisted and ...".
    verb = patterns.finite.search(clause, start)
    if language == "en" and verb is None:
        verb = re.compile(r"\b\w{3,}ed\b").search(clause, start)
    comma = clause.rfind(",", start)
    if verb:
        for match in patterns.list_word.finditer(clause, verb.end()):
            start = match.end()
    if comma >= start:
        # "A, B and C were not seen" is one subject, "A, B was not seen" is not.
        is_list = patterns.list_word.search(clause, comma) and (
            verb is None or verb.start() > comma
        )
        if not is_list and re.search(r"\w", clause[comma:]):
            start = comma + 1
    return start


def excluded_subject(
    text: str, start: int, cue_start: int, cue_end: int, language: str, *, symptom: bool
) -> tuple[int, int] | None:
    """What "... was not observed" at ``cue_start`` excludes, or None.

    ``text`` is lowered; the search goes back to ``start`` at most. Only the head
    of the subject is excluded: "weakness" in "weakness of the legs was not
    seen", nothing in "the cause of the ataxia was not found". With ``symptom``,
    the subject has to be a symptom or a disease ("... were absent").
    """
    language = normalize_language_code(language)
    if language not in _SUBORDINATORS:
        return None
    patterns = _subject_patterns(language)
    if patterns.elsewhere.match(text, cue_end):
        return None
    start += _clause_start(text[start:cue_start], patterns, language)
    if patterns.other_time.search(text, start, cue_start):
        return None

    # "Ataxie wurde nicht ...", but "Bei ihm wurde eine Ataxie nicht ...".
    end = cue_start
    if verb := patterns.finite.search(text, start, cue_start):
        opening = text[start : verb.start()]
        if (
            not opening.strip()
            or patterns.preposition.match(opening.lstrip())
            or patterns.adverb.match(opening)
            or patterns.indefinite.match(text, verb.end())
        ):
            start = verb.end()
        else:
            end = verb.start()
    if patterns.definite.match(text, start, end):
        return None
    while preposition := patterns.preposition.search(text, start, end):
        rest = preposition.end()
        if preposition.group() == _OF[language] and not patterns.definite.match(
            text, rest, end
        ):
            # Only the next preposition ends the phrase.
            following = patterns.preposition.search(text, rest, end)
            end = following.start() if following else end
            break
        end = preposition.start()
    words = re.findall(r"\w[\w-]*", text[start:end])
    if (
        not words
        or is_generic_person(words[-1], language)  # "epilepsy patient was not seen"
        or patterns.finite.search(text, start, end)
        or about_finding_pattern(language).search(text, start, end)
        or (symptom and not _SYMPTOM.search(words[-1]))
    ):
        return None
    return start, end
