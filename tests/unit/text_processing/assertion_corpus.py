"""Labelled assertion corpus for the standard text pipeline.

Every case is an invented note plus, per finding, what a reader would say about
it: ``present`` in the patient, ``excluded`` (negated or normal), ``family`` (a
relative has it) or ``family_excluded``. ``test_assertion_corpus.py`` runs the
corpus; both error directions are covered on purpose, so a rule that fixes one
layout by breaking the other fails.
"""

from __future__ import annotations

import textwrap
from typing import NamedTuple

PRESENT = "present"
EXCLUDED = "excluded"
FAMILY = "family"
FAMILY_EXCLUDED = "family_excluded"


class Case(NamedTuple):
    category: str
    language: str
    text: str
    findings: dict[str, str]
    # finding -> (HPO label, synonyms) when they differ from the finding itself
    terms: dict[str, tuple[str, tuple[str, ...]]] = {}


def _cases(category: str, language: str, rows: list[tuple]) -> list[Case]:
    return [Case(category, language, *row) for row in rows]


# ---------------------------------------------------------------------------
# Hard-wrapped prose: the same paragraph on one line and at several widths
# ---------------------------------------------------------------------------
PARAGRAPHS: list[tuple[str, str, dict[str, str]]] = [
    (
        "en",
        "The patient has no history of recurrent seizures. She does not have any "
        "clinical features of cerebellar ataxia. There is no evidence of "
        "sensorineural hearing loss. He denies any episodes of severe vomiting. "
        "There were no signs of progressive muscular hypotonia. Examination "
        "showed a marked scoliosis and bilateral ptosis. She has had migraine "
        "since the age of twelve years. Her older brother has a congenital "
        "cataract.",
        {
            "seizures": EXCLUDED,
            "ataxia": EXCLUDED,
            "hearing loss": EXCLUDED,
            "vomiting": EXCLUDED,
            "hypotonia": EXCLUDED,
            "scoliosis": PRESENT,
            "ptosis": PRESENT,
            "migraine": PRESENT,
            "cataract": FAMILY,
        },
    ),
    (
        "en",
        "This 6-year-old girl was referred for evaluation of global developmental "
        "delay. She walked at 26 months and has never had febrile convulsions, "
        "nystagmus or loss of consciousness. On examination there was "
        "microcephaly with a head circumference below the 3rd centile, but no "
        "strabismus. Cardiac ultrasound did not show a ventricular septal "
        "defect. Muscle tone was reduced, and deep tendon reflexes were brisk "
        "with bilateral ankle clonus. No hepatomegaly or splenomegaly was found.",
        {
            "developmental delay": PRESENT,
            "convulsions": EXCLUDED,
            "nystagmus": EXCLUDED,
            "loss of consciousness": EXCLUDED,
            "microcephaly": PRESENT,
            "strabismus": EXCLUDED,
            "ventricular septal defect": EXCLUDED,
            "ankle clonus": PRESENT,
            "hepatomegaly": EXCLUDED,
        },
    ),
    (
        "de",
        "Der Patient hat keine Hinweise auf wiederkehrende Krampfanfälle. Es "
        "besteht kein Anhalt für eine zerebelläre Ataxie. Die Patientin hat "
        "keinen Hörverlust und keine Skoliose. In der klinischen Untersuchung "
        "zeigte sich eine ausgeprägte Muskelhypotonie. Seit dem dritten "
        "Lebensjahr besteht eine Migräne mit Aura. Ein Strabismus wurde in der "
        "augenärztlichen Untersuchung nicht festgestellt. Der ältere Bruder hat "
        "eine angeborene Katarakt.",
        {
            "krampfanfälle": EXCLUDED,
            "ataxie": EXCLUDED,
            "hörverlust": EXCLUDED,
            "skoliose": EXCLUDED,
            "muskelhypotonie": PRESENT,
            "migräne": PRESENT,
            "strabismus": EXCLUDED,
            "katarakt": FAMILY,
        },
    ),
    (
        "fr",
        "Le patient ne présente pas de crises convulsives récurrentes. Il n'y a "
        "pas d'ataxie cérébelleuse ni de surdité. L'examen clinique montre une "
        "scoliose marquée et une hypotonie axiale. Elle souffre de migraine "
        "depuis l'âge de douze ans. Aucun signe évocateur d'une cardiomyopathie "
        "n'a été retrouvé. Sa mère a une cataracte congénitale.",
        {
            "crises convulsives": EXCLUDED,
            "ataxie": EXCLUDED,
            "surdité": EXCLUDED,
            "scoliose": PRESENT,
            "hypotonie": PRESENT,
            "migraine": PRESENT,
            "cardiomyopathie": EXCLUDED,
            "cataracte": FAMILY,
        },
    ),
    (
        "es",
        "El paciente no presenta convulsiones recurrentes ni ataxia cerebelosa. "
        "No hay evidencia de hipoacusia neurosensorial en la audiometría. En la "
        "exploración se observa una escoliosis marcada con hipotonía axial. "
        "Refiere migraña desde los doce años de edad. Niega episodios de vómitos "
        "intensos. Su madre tiene una catarata congénita.",
        {
            "convulsiones": EXCLUDED,
            "ataxia": EXCLUDED,
            "hipoacusia": EXCLUDED,
            "escoliosis": PRESENT,
            "hipotonía": PRESENT,
            "migraña": PRESENT,
            "vómitos": EXCLUDED,
            "catarata": FAMILY,
        },
    ),
    (
        "nl",
        "De patiënt heeft geen voorgeschiedenis van terugkerende epilepsie. Er "
        "zijn geen aanwijzingen voor cerebellaire ataxie. Bij onderzoek werd een "
        "uitgesproken scoliose met axiale hypotonie gezien. Zij heeft migraine "
        "sinds de leeftijd van twaalf jaar. De patiënt ontkent episodes van "
        "ernstig braken. Zijn moeder heeft een aangeboren cataract.",
        {
            "epilepsie": EXCLUDED,
            "ataxie": EXCLUDED,
            "scoliose": PRESENT,
            "hypotonie": PRESENT,
            "migraine": PRESENT,
            "braken": EXCLUDED,
            "cataract": FAMILY,
        },
    ),
]

WRAP_WIDTHS = (60, 72, 80)


def _wrapped_cases() -> list[Case]:
    cases = []
    for language, text, findings in PARAGRAPHS:
        cases.append(Case("prose_one_line", language, text, findings))
        for width in WRAP_WIDTHS:
            wrapped = textwrap.fill(text, width, break_on_hyphens=False)
            category = f"prose_wrapped_{width}"
            cases.append(Case(category, language, wrapped, findings))
            # The same prose with another break phase and Windows line ends.
            shifted = textwrap.fill(
                text, width, initial_indent="  ", break_on_hyphens=False
            )
            cases.append(
                Case(category, language, shifted.replace("\n", "\r\n"), findings)
            )
        # One blank-line paragraph per sentence, each wrapped on its own.
        sentences = [s if s.endswith(".") else s + "." for s in text.split(". ")]
        for width in (60, 72):
            paragraphs = "\n\n".join(
                textwrap.fill(s, width, break_on_hyphens=False) for s in sentences
            )
            cases.append(
                Case("prose_wrapped_paragraphs", language, paragraphs, findings)
            )
    return cases


# A word that cannot end a line item shows a wrap whatever the line length.
_SHORT_WRAPS = [
    *_cases(
        "wrap_dangling",
        "en",
        [
            (
                "The patient has no history of\nseizures or ataxia.",
                {"seizures": EXCLUDED, "ataxia": EXCLUDED},
            ),
            ("There is no evidence of\nhearing loss.", {"hearing loss": EXCLUDED}),
            ("She does not have any\nataxia.", {"ataxia": EXCLUDED}),
            ("There were no\nseizures.", {"seizures": EXCLUDED}),
            ("She denies the\nseizures.", {"seizures": EXCLUDED}),
            ("No seizures or\nataxia.", {"seizures": EXCLUDED, "ataxia": EXCLUDED}),
            ("No seizures\nor ataxia.", {"seizures": EXCLUDED, "ataxia": EXCLUDED}),
            ("She has a severe\nand progressive ataxia.", {"ataxia": PRESENT}),
            ("There is no evidence of\r\nseizures.", {"seizures": EXCLUDED}),
            ("There is no evidence of\nEpilepsy.", {"epilepsy": EXCLUDED}),
        ],
    ),
    *_cases(
        "wrap_dangling",
        "de",
        [
            (
                "Der Patient hat keine\nKrampfanfälle oder Ataxie.",
                {"krampfanfälle": EXCLUDED, "ataxie": EXCLUDED},
            ),
            ("Kein Hinweis auf\nEpilepsie.", {"epilepsie": EXCLUDED}),
            (
                "Keine Epilepsie oder\nAtaxie.",
                {"epilepsie": EXCLUDED, "ataxie": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "wrap_dangling",
        "fr",
        [
            ("Le patient ne présente pas de\nconvulsions.", {"convulsions": EXCLUDED}),
            ("Absence de\nfièvre.", {"fièvre": EXCLUDED}),
        ],
    ),
    *_cases(
        "wrap_dangling",
        "es",
        [
            ("El paciente no tiene evidencia de\nataxia.", {"ataxia": EXCLUDED}),
            ("Paciente sin\nconvulsiones.", {"convulsiones": EXCLUDED}),
        ],
    ),
    *_cases(
        "wrap_dangling",
        "nl",
        [
            ("Er is geen sprake van\nepilepsie.", {"epilepsie": EXCLUDED}),
            ("De patiënt heeft geen\nataxie.", {"ataxie": EXCLUDED}),
        ],
    ),
]

# ---------------------------------------------------------------------------
# One finding per line: neighbours must not share their negation
# ---------------------------------------------------------------------------
_LISTS = [
    *_cases(
        "line_list",
        "en",
        [
            (
                "No seizures\nataxia since age 3",
                {"seizures": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "No seizures\nAtaxia since age 3",
                {"seizures": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "no seizures\nataxia since age 3",
                {"seizures": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "ataxia since age 3\nno seizures\nhypotonia",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "hypotonia": PRESENT},
            ),
            (
                "Ataxia since age 3\nNo seizures\nHypotonia\nNo ptosis\nScoliosis",
                {
                    "ataxia": PRESENT,
                    "seizures": EXCLUDED,
                    "hypotonia": PRESENT,
                    "ptosis": EXCLUDED,
                    "scoliosis": PRESENT,
                },
            ),
            (
                "no generalised tonic-clonic seizures since birth\n"
                "severe progressive cerebellar ataxia since age 3\n"
                "bilateral sensorineural hearing loss, mild",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "hearing loss": PRESENT},
            ),
            (
                "No generalised tonic-clonic seizures since birth\n"
                "Severe progressive cerebellar ataxia since age 3\n"
                "Bilateral sensorineural hearing loss, mild",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "hearing loss": PRESENT},
            ),
            (
                "No seizures or febrile convulsions, no absences reported\n"
                "Ataxia since the third year of life with frequent falls",
                {"seizures": EXCLUDED, "absences": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "Seizures denied\nataxia noted",
                {"seizures": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "No seizures.\nAtaxia since age 3.\nNo ptosis.",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "ptosis": EXCLUDED},
            ),
            (
                "No seizures\r\nataxia since age 3\r\nno ptosis",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "ptosis": EXCLUDED},
            ),
            (
                "- no seizures\n- ataxia since age 3\n- hypotonia",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "hypotonia": PRESENT},
            ),
            (
                "-No seizures\n-Ataxia\n-No ptosis",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "ptosis": EXCLUDED},
            ),
            (
                "* No seizures\n* Ataxia\n• No ptosis\n• Scoliosis",
                {
                    "seizures": EXCLUDED,
                    "ataxia": PRESENT,
                    "ptosis": EXCLUDED,
                    "scoliosis": PRESENT,
                },
            ),
            (
                "1. No seizures\n2. Ataxia since age 3\n3. No ptosis",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "ptosis": EXCLUDED},
            ),
            (
                "1) no seizures\n2) ataxia since age 3",
                {"seizures": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "- No evidence of seizures, absences or any other paroxysmal\n"
                "  neurological disorder such as cataplexy\n"
                "- Ataxia since age 3",
                {"seizures": EXCLUDED, "cataplexy": EXCLUDED, "ataxia": PRESENT},
            ),
        ],
    ),
    *_cases(
        "line_list",
        "de",
        [
            (
                "Keine Krampfanfälle\nAtaxie seit dem 3. Lebensjahr",
                {"krampfanfälle": EXCLUDED, "ataxie": PRESENT},
            ),
            (
                "keine krampfanfälle\nataxie seit dem dritten lebensjahr",
                {"krampfanfälle": EXCLUDED, "ataxie": PRESENT},
            ),
            (
                "Keine generalisierten Krampfanfälle seit der Geburt\n"
                "Schwere progrediente zerebelläre Ataxie seit 3 Jahren\n"
                "Beidseitige sensorineurale Schwerhörigkeit, mild",
                {
                    "krampfanfälle": EXCLUDED,
                    "ataxie": PRESENT,
                    "schwerhörigkeit": PRESENT,
                },
            ),
            (
                "-Keine Krampfanfälle\n-Ataxie\n-Kein Fieber",
                {"krampfanfälle": EXCLUDED, "ataxie": PRESENT, "fieber": EXCLUDED},
            ),
            (
                "Krampfanfälle verneint\nAtaxie bekannt",
                {"krampfanfälle": EXCLUDED, "ataxie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "line_list",
        "fr",
        [
            (
                "Pas de convulsions\nataxie depuis l'âge de 3 ans",
                {"convulsions": EXCLUDED, "ataxie": PRESENT},
            ),
            (
                "- Pas de convulsions\n- Ataxie",
                {"convulsions": EXCLUDED, "ataxie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "line_list",
        "es",
        [
            (
                "Sin convulsiones\nataxia desde los 3 años",
                {"convulsiones": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "-No convulsiones\n-Ataxia",
                {"convulsiones": EXCLUDED, "ataxia": PRESENT},
            ),
        ],
    ),
    *_cases(
        "line_list",
        "nl",
        [
            (
                "Geen epilepsie\nataxie sinds 3 jaar",
                {"epilepsie": EXCLUDED, "ataxie": PRESENT},
            ),
            (
                "-Geen epilepsie\n-Ataxie",
                {"epilepsie": EXCLUDED, "ataxie": PRESENT},
            ),
        ],
    ),
    # Headings and blank lines end a scope as well.
    *_cases(
        "headings",
        "en",
        [
            (
                "NEUROLOGY\nNo seizures\nEYES\nptosis on the left",
                {"seizures": EXCLUDED, "ptosis": PRESENT},
            ),
            (
                "Neurology:\nno seizures\n\nEyes:\nptosis",
                {"seizures": EXCLUDED, "ptosis": PRESENT},
            ),
            (
                "Neuro: no seizures\nEyes: ptosis\nSpine: scoliosis",
                {"seizures": EXCLUDED, "ptosis": PRESENT, "scoliosis": PRESENT},
            ),
            (
                "There is no evidence of seizures\n\nAtaxia since age 3",
                {"seizures": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "There is no evidence of\n\nAtaxia since age 3",
                {"ataxia": PRESENT},
            ),
        ],
    ),
    *_cases(
        "headings",
        "de",
        [
            (
                "Neurologie: keine Krampfanfälle\nAugen: Ptosis\nHaut: kein Exanthem",
                {"krampfanfälle": EXCLUDED, "ptosis": PRESENT, "exanthem": EXCLUDED},
            ),
        ],
    ),
]

# ---------------------------------------------------------------------------
# Form style ("finding: answer") and negation forms
# ---------------------------------------------------------------------------
_FORMS = [
    *_cases(
        "form_answer",
        "en",
        [
            (
                "Seizures: No\nAtaxia: Yes\nFever: denied\nVomiting: none",
                {
                    "seizures": EXCLUDED,
                    "ataxia": PRESENT,
                    "fever": EXCLUDED,
                    "vomiting": EXCLUDED,
                },
            ),
            ("Seizures: no. Ataxia: yes.", {"seizures": EXCLUDED, "ataxia": PRESENT}),
            ("Seizures: no, ataxia: yes", {"seizures": EXCLUDED, "ataxia": PRESENT}),
            (
                "Seizures: No Ataxia: Yes Fever: No",
                {"seizures": EXCLUDED, "ataxia": PRESENT, "fever": EXCLUDED},
            ),
            ("Seizures: no, ataxia present", {"seizures": EXCLUDED, "ataxia": PRESENT}),
            ("Seizures? No. Ataxia? Yes.", {"seizures": EXCLUDED, "ataxia": PRESENT}),
            ("Seizures: negative", {"seizures": EXCLUDED}),
            ("Neurology: no ataxia, seizures", {"ataxia": EXCLUDED}),
            ("Ataxia: no change since last visit", {"ataxia": PRESENT}),
            ("Seizures: none since 2019", {"seizures": PRESENT}),
        ],
    ),
    *_cases(
        "form_answer",
        "de",
        [
            (
                "Krampfanfälle: nein\nAtaxie: ja\nFieber: verneint",
                {"krampfanfälle": EXCLUDED, "ataxie": PRESENT, "fieber": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "form_answer",
        "fr",
        [
            (
                "Convulsions : non\nAtaxie : oui",
                {"convulsions": EXCLUDED, "ataxie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "form_answer",
        "es",
        [
            (
                "Convulsiones: no\nAtaxia: sí",
                {"convulsiones": EXCLUDED, "ataxia": PRESENT},
            ),
        ],
    ),
    *_cases(
        "form_answer",
        "nl",
        [("Epilepsie: nee\nAtaxie: ja", {"epilepsie": EXCLUDED, "ataxie": PRESENT})],
    ),
    *_cases(
        "neither_nor",
        "en",
        [
            (
                "There was neither ataxia nor seizures.",
                {"ataxia": EXCLUDED, "seizures": EXCLUDED},
            ),
            (
                "Neither ataxia nor seizures, but hypotonia.",
                {"ataxia": EXCLUDED, "seizures": EXCLUDED, "hypotonia": PRESENT},
            ),
            (
                "She has no ataxia, nor seizures.",
                {"ataxia": EXCLUDED, "seizures": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "neither_nor",
        "de",
        [
            (
                "Weder Ataxie noch Krampfanfälle.",
                {"ataxie": EXCLUDED, "krampfanfälle": EXCLUDED},
            ),
            (
                "Es bestehen weder Fieber noch Krampfanfälle, aber eine Ataxie.",
                {"fieber": EXCLUDED, "krampfanfälle": EXCLUDED, "ataxie": PRESENT},
            ),
            ("Es besteht noch eine Ataxie.", {"ataxie": PRESENT}),
            ("Nie Krampfanfälle.", {"krampfanfälle": EXCLUDED}),
        ],
    ),
    *_cases(
        "neither_nor",
        "fr",
        [
            (
                "Ni ataxie ni convulsions.",
                {"ataxie": EXCLUDED, "convulsions": EXCLUDED},
            ),
            (
                "Ni ataxie ni convulsions, mais une hypotonie.",
                {"ataxie": EXCLUDED, "convulsions": EXCLUDED, "hypotonie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "neither_nor",
        "es",
        [
            (
                "Ni ataxia ni convulsiones.",
                {"ataxia": EXCLUDED, "convulsiones": EXCLUDED},
            )
        ],
    ),
    *_cases(
        "neither_nor",
        "nl",
        [
            (
                "Noch epilepsie noch ataxie.",
                {"epilepsie": EXCLUDED, "ataxie": EXCLUDED},
            ),
            ("Er is nog epilepsie.", {"epilepsie": PRESENT}),
        ],
    ),
    *_cases(
        "typographic_apostrophe",
        "fr",
        [
            ("Pas d\u2019épilepsie.", {"épilepsie": EXCLUDED}),
            ("Le patient n\u2019a pas eu de convulsions.", {"convulsions": EXCLUDED}),
            ("Absence d\u2019ataxie.", {"ataxie": EXCLUDED}),
            ("L\u2019ataxie est sévère.", {"ataxie": PRESENT}),
        ],
    ),
    *_cases(
        "typographic_apostrophe",
        "en",
        [
            ("Patient doesn\u2019t have seizures.", {"seizures": EXCLUDED}),
            ("Patient\u2019s ataxia is severe.", {"ataxia": PRESENT}),
        ],
    ),
    *_cases(
        "compound_hyphen",
        "en",
        [
            ("Patient with no-reflow and ataxia.", {"ataxia": PRESENT}),
            ("A follow-no ataxia protocol.", {"ataxia": PRESENT}),
        ],
    ),
]

# ---------------------------------------------------------------------------
# Scope length and scope ends
# ---------------------------------------------------------------------------
_SCOPES = [
    *_cases(
        "long_scope",
        "en",
        [
            (
                "She did not show any signs of a clinically relevant hearing "
                "impairment.",
                {"hearing impairment": EXCLUDED},
            ),
            (
                "There was no clinical evidence of any current or previous "
                "generalised epileptic seizures.",
                {"seizures": EXCLUDED},
            ),
            (
                "She denies ever having experienced any kind of clearly "
                "recognisable epileptic seizures.",
                {"seizures": EXCLUDED},
            ),
            (
                "No fever, cough, rash, headache, diarrhoea, tremor, ptosis, "
                "ataxia or seizures.",
                {"fever": EXCLUDED, "ataxia": EXCLUDED, "seizures": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "long_scope",
        "de",
        [
            (
                "Es besteht kein Hinweis auf eine zum jetzigen Zeitpunkt klinisch "
                "relevante Schwerhörigkeit.",
                {"schwerhörigkeit": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "long_scope",
        "fr",
        [
            (
                "Il n'y a pas de signe en faveur d'une atteinte auditive ou d'une "
                "ataxie.",
                {"atteinte auditive": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "long_scope",
        "es",
        [
            (
                "No se observan signos clínicos que hagan pensar en una posible "
                "hipoacusia.",
                {"hipoacusia": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "long_scope",
        "nl",
        [
            (
                "Er zijn geen aanwijzingen voor een op dit moment klinisch "
                "relevante slechthorendheid.",
                {"slechthorendheid": EXCLUDED},
            ),
        ],
    ),
    *_cases(
        "scope_end",
        "en",
        [
            (
                "She did not show any signs of a clinically relevant hearing "
                "impairment, but has severe ataxia.",
                {"hearing impairment": EXCLUDED, "ataxia": PRESENT},
            ),
            ("No fever but ataxia.", {"fever": EXCLUDED, "ataxia": PRESENT}),
            (
                "No fever, however severe ataxia.",
                {"fever": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "No fever and the patient has a severe, slowly progressive ataxia.",
                {"fever": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "He denies having had any fever, and seizures were noted.",
                {"fever": EXCLUDED, "seizures": PRESENT},
            ),
            (
                "There was no evidence of any clinically relevant cardiac "
                "arrhythmia. Ataxia was noted.",
                {"arrhythmia": EXCLUDED, "ataxia": PRESENT},
            ),
        ],
    ),
    *_cases(
        "scope_end",
        "de",
        [
            (
                "Kein Fieber, aber Krampfanfälle.",
                {"fieber": EXCLUDED, "krampfanfälle": PRESENT},
            ),
            (
                "Es besteht kein Hinweis auf eine zum jetzigen Zeitpunkt klinisch "
                "relevante Schwerhörigkeit, jedoch eine Ataxie.",
                {"schwerhörigkeit": EXCLUDED, "ataxie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "scope_end",
        "fr",
        [
            (
                "Pas de fièvre mais des convulsions.",
                {"fièvre": EXCLUDED, "convulsions": PRESENT},
            )
        ],
    ),
    *_cases(
        "scope_end",
        "es",
        [
            (
                "Sin fiebre pero con convulsiones.",
                {"fiebre": EXCLUDED, "convulsiones": PRESENT},
            )
        ],
    ),
    *_cases(
        "scope_end",
        "nl",
        [
            (
                "Geen koorts maar epilepsie.",
                {"koorts": EXCLUDED, "epilepsie": PRESENT},
            )
        ],
    ),
]

# ---------------------------------------------------------------------------
# Family history
# ---------------------------------------------------------------------------
_FAMILY = [
    *_cases(
        "family_true",
        "en",
        [
            ("His mother has epilepsy.", {"epilepsy": FAMILY}),
            ("Mother had recurrent seizures.", {"seizures": FAMILY}),
            ("Family history: epilepsy", {"epilepsy": FAMILY}),
            ("Family history of epilepsy.", {"epilepsy": FAMILY}),
            (
                "Family history is positive for epilepsy and migraine.",
                {"epilepsy": FAMILY, "migraine": FAMILY},
            ),
            ("A paternal uncle had epilepsy.", {"epilepsy": FAMILY}),
            ("Paternal uncle with epilepsy.", {"epilepsy": FAMILY}),
            (
                "Siblings: brother with ataxia, sister with scoliosis.",
                {"ataxia": FAMILY, "scoliosis": FAMILY},
            ),
            ("Two older siblings have ataxia.", {"ataxia": FAMILY}),
            ("One of his brothers has ataxia.", {"ataxia": FAMILY}),
            ("He has a brother with epilepsy.", {"epilepsy": FAMILY}),
            (
                "The patient has two sisters with hearing loss.",
                {"hearing loss": FAMILY},
            ),
            (
                "She lives with her mother, who has epilepsy.",
                {"epilepsy": FAMILY},
            ),
            ("The mother of the patient has epilepsy.", {"epilepsy": FAMILY}),
            ("The patient's mother has epilepsy.", {"epilepsy": FAMILY}),
            ("Both parents have migraine.", {"migraine": FAMILY}),
            ("Epilepsy in his mother.", {"epilepsy": FAMILY}),
            ("Father: epilepsy", {"epilepsy": FAMILY}),
            (
                "His healthy-looking father was diagnosed with cardiomyopathy.",
                {"cardiomyopathy": FAMILY},
            ),
            (
                "Child of a mother with epilepsy.",
                {"epilepsy": FAMILY},
            ),
            ("Neither of his parents has epilepsy.", {"epilepsy": FAMILY_EXCLUDED}),
            ("No family history of epilepsy.", {"epilepsy": FAMILY_EXCLUDED}),
            (
                "His brother lives with his mother and has epilepsy.",
                {"epilepsy": FAMILY},
            ),
        ],
    ),
    *_cases(
        "family_true",
        "de",
        [
            ("Seine Mutter hat Epilepsie.", {"epilepsie": FAMILY}),
            ("Mutter mit Epilepsie.", {"epilepsie": FAMILY}),
            ("Familienanamnese: Epilepsie", {"epilepsie": FAMILY}),
            ("Ein Onkel väterlicherseits hatte Epilepsie.", {"epilepsie": FAMILY}),
            ("Der Bruder des Patienten hat Epilepsie.", {"epilepsie": FAMILY}),
            ("Epilepsie bei der Mutter.", {"epilepsie": FAMILY}),
            ("Er hat einen Bruder mit Epilepsie.", {"epilepsie": FAMILY}),
            (
                "Zwei Geschwister haben ebenfalls eine Ataxie.",
                {"ataxie": FAMILY},
            ),
        ],
    ),
    *_cases(
        "family_true",
        "fr",
        [
            ("Sa mère a une épilepsie.", {"épilepsie": FAMILY}),
            ("Antécédents familiaux : épilepsie", {"épilepsie": FAMILY}),
            ("Un oncle paternel a une épilepsie.", {"épilepsie": FAMILY}),
            ("Mère avec épilepsie.", {"épilepsie": FAMILY}),
            ("Il a un frère avec une épilepsie.", {"épilepsie": FAMILY}),
            ("Sa fille a une épilepsie.", {"épilepsie": FAMILY}),
            ("La mère du patient a une épilepsie.", {"épilepsie": FAMILY}),
        ],
    ),
    *_cases(
        "family_true",
        "es",
        [
            ("Su madre tiene epilepsia.", {"epilepsia": FAMILY}),
            ("Antecedentes familiares: epilepsia", {"epilepsia": FAMILY}),
            ("Un tío paterno tuvo epilepsia.", {"epilepsia": FAMILY}),
            ("Madre con epilepsia.", {"epilepsia": FAMILY}),
            ("Tiene un hermano con epilepsia.", {"epilepsia": FAMILY}),
            ("La madre del paciente tiene epilepsia.", {"epilepsia": FAMILY}),
        ],
    ),
    *_cases(
        "family_true",
        "nl",
        [
            ("Zijn moeder heeft epilepsie.", {"epilepsie": FAMILY}),
            ("Familieanamnese: epilepsie", {"epilepsie": FAMILY}),
            ("Een oom van vaderszijde had epilepsie.", {"epilepsie": FAMILY}),
            ("Moeder met epilepsie.", {"epilepsie": FAMILY}),
            ("Hij heeft een broer met epilepsie.", {"epilepsie": FAMILY}),
            ("De moeder van de patiënt heeft epilepsie.", {"epilepsie": FAMILY}),
        ],
    ),
    *_cases(
        "family_false",
        "en",
        [
            (
                "The first child of healthy unrelated parents presented with seizures.",
                {"seizures": PRESENT},
            ),
            (
                "Second son of consanguineous parents with microcephaly.",
                {"microcephaly": PRESENT},
            ),
            (
                "Girl of consanguineous parents with severe microcephaly.",
                {"microcephaly": PRESENT},
            ),
            (
                "He was born to healthy parents with severe microcephaly.",
                {"microcephaly": PRESENT},
            ),
            (
                "The patient lives with his mother and has severe ataxia.",
                {"ataxia": PRESENT},
            ),
            ("Referred by her parents because of seizures.", {"seizures": PRESENT}),
            (
                "This 3-year-old son of first-cousin parents has severe ataxia.",
                {"ataxia": PRESENT},
            ),
            ("Seizures were first noticed by his mother.", {"seizures": PRESENT}),
            (
                "The parents had noticed seizures at 3 months.",
                {"seizures": PRESENT},
            ),
            (
                "The parents noticed that seizures began at 3 months.",
                {"seizures": PRESENT},
            ),
            ("Healthy parents, severe ataxia since age 3.", {"ataxia": PRESENT}),
            (
                "He was accompanied by his father and showed marked ataxia.",
                {"ataxia": PRESENT},
            ),
            ("He has a healthy brother and severe ataxia.", {"ataxia": PRESENT}),
            (
                "Her mother is healthy and she has severe ataxia.",
                {"ataxia": PRESENT},
            ),
            ("Son of healthy parents. Severe ataxia.", {"ataxia": PRESENT}),
        ],
    ),
    *_cases(
        "family_false",
        "de",
        [
            (
                "Erstes Kind konsanguiner Eltern mit Mikrozephalie und Epilepsie.",
                {"mikrozephalie": PRESENT, "epilepsie": PRESENT},
            ),
            (
                "Zweite Tochter gesunder Eltern mit Epilepsie.",
                {"epilepsie": PRESENT},
            ),
            (
                "Der Patient lebt bei seiner Mutter und hat eine Ataxie.",
                {"ataxie": PRESENT},
            ),
            (
                "Vorstellung durch die Eltern wegen Krampfanfällen.",
                {"krampfanfällen": PRESENT},
            ),
        ],
    ),
    *_cases(
        "family_false",
        "fr",
        [
            (
                "Fille de 5 ans présentant des convulsions.",
                {"convulsions": PRESENT},
            ),
            (
                "Enfant de parents consanguins avec microcéphalie.",
                {"microcéphalie": PRESENT},
            ),
            (
                "Il vit chez sa mère et présente une ataxie.",
                {"ataxie": PRESENT},
            ),
            (
                "La mère rapporte des convulsions depuis 3 mois.",
                {"convulsions": PRESENT},
            ),
        ],
    ),
    *_cases(
        "family_false",
        "es",
        [
            (
                "Hijo de padres consanguíneos con microcefalia.",
                {"microcefalia": PRESENT},
            ),
            (
                "Vive con su madre y presenta ataxia.",
                {"ataxia": PRESENT},
            ),
            ("La madre refiere convulsiones.", {"convulsiones": PRESENT}),
        ],
    ),
    *_cases(
        "family_false",
        "nl",
        [
            (
                "Dochter van consanguine ouders met microcefalie.",
                {"microcefalie": PRESENT},
            ),
            (
                "Hij woont bij zijn moeder en heeft ataxie.",
                {"ataxie": PRESENT},
            ),
            ("De moeder meldt epilepsie.", {"epilepsie": PRESENT}),
        ],
    ),
]

# ---------------------------------------------------------------------------
# Phenotypes defined by absence
# ---------------------------------------------------------------------------
_CC = {
    "corpus callosum": (
        "Agenesis of corpus callosum",
        ("Absence of corpus callosum", "Absent corpus callosum"),
    )
}
_SPEECH = {"speech": ("Absent speech", ("Lack of speech", "No speech development"))}
_SWEAT = {"sweating": ("Anhidrosis", ("Lack of sweating", "Inability to sweat"))}
_WALK = {"walk": ("Inability to walk", ("Unable to walk",))}
_ABSENCE = [
    *_cases(
        "absence_phenotype",
        "en",
        [
            ("Absence of corpus callosum.", {"corpus callosum": PRESENT}, _CC),
            (
                "MRI showed absence of the corpus callosum.",
                {"corpus callosum": PRESENT},
                _CC,
            ),
            ("Lack of speech at age 4.", {"speech": PRESENT}, _SPEECH),
            ("No speech at age 4.", {"speech": PRESENT}, _SPEECH),
            ("Lack of sweating.", {"sweating": PRESENT}, _SWEAT),
            ("He cannot walk.", {"walk": PRESENT}, _WALK),
            ("She is unable to walk.", {"walk": PRESENT}, _WALK),
            # The opposite direction: the absence itself is ruled out.
            (
                "No absence of the corpus callosum.",
                {"corpus callosum": EXCLUDED},
                _CC,
            ),
            (
                "No agenesis of corpus callosum.",
                {"corpus callosum": EXCLUDED},
                _CC,
            ),
            ("No speech delay.", {"speech": EXCLUDED}, _SPEECH),
            (
                "No lack of sweating.",
                {"sweating": EXCLUDED},
                _SWEAT,
            ),
            ("Absence of seizures.", {"seizures": EXCLUDED}),
            ("Lack of fever.", {"fever": EXCLUDED}),
        ],
    ),
]

# ---------------------------------------------------------------------------
# Normality words
# ---------------------------------------------------------------------------
_NORMAL = [
    *_cases(
        "normality_neighbour",
        "en",
        [
            ("Seizures despite normal EEG.", {"seizures": PRESENT}),
            ("Seizures with normal EEG.", {"seizures": PRESENT}),
            ("Normal height with severe microcephaly.", {"microcephaly": PRESENT}),
            ("It is clear that he has seizures.", {"seizures": PRESENT}),
            ("Clear evidence of ataxia.", {"ataxia": PRESENT}),
            (
                "The child with ataxia had a normal MRI.",
                {"ataxia": PRESENT},
            ),
            ("EEG was normal despite frequent seizures.", {"seizures": PRESENT}),
            (
                "Normal birth length and severe microcephaly.",
                {"microcephaly": PRESENT},
            ),
        ],
    ),
    *_cases(
        "normality_neighbour",
        "de",
        [
            (
                "Krampfanfälle trotz normalem EEG.",
                {"krampfanfälle": PRESENT},
            ),
            (
                "Unauffälliges EEG bei Epilepsie.",
                {"epilepsie": PRESENT},
            ),
            (
                "EEG unauffällig trotz Epilepsie.",
                {"epilepsie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "normality_neighbour",
        "fr",
        [("Convulsions malgré un EEG normal.", {"convulsions": PRESENT})],
    ),
    *_cases(
        "normality_neighbour",
        "es",
        [("Convulsiones a pesar de un EEG normal.", {"convulsiones": PRESENT})],
    ),
    *_cases(
        "normality_neighbour",
        "nl",
        [("Epilepsie ondanks een normaal EEG.", {"epilepsie": PRESENT})],
    ),
    *_cases(
        "normality_true",
        "en",
        [
            ("Normal hearing.", {"hearing": EXCLUDED}),
            ("Hearing was normal.", {"hearing": EXCLUDED}),
            ("Gait and muscle tone are unremarkable.", {"muscle tone": EXCLUDED}),
            (
                "Growth was within normal limits.",
                {"growth": EXCLUDED},
            ),
            ("Lungs clear.", {"lungs": EXCLUDED}),
            ("Chest clear to auscultation.", {"chest": EXCLUDED}),
            (
                "Normal hearing with severe microcephaly.",
                {"hearing": EXCLUDED, "microcephaly": PRESENT},
            ),
            ("Normal hearing despite recurrent otitis.", {"hearing": EXCLUDED}),
            ("The seizures have resolved.", {"seizures": EXCLUDED}),
        ],
    ),
    *_cases(
        "normality_true",
        "de",
        [
            ("Normales Hörvermögen.", {"hörvermögen": EXCLUDED}),
            ("Das Hörvermögen ist unauffällig.", {"hörvermögen": EXCLUDED}),
        ],
    ),
    *_cases(
        "normality_true",
        "fr",
        [("Audition normale.", {"audition": EXCLUDED})],
    ),
    *_cases(
        "normality_true",
        "es",
        [("Audición normal.", {"audición": EXCLUDED})],
    ),
    *_cases(
        "normality_true",
        "nl",
        [("Normaal gehoor.", {"gehoor": EXCLUDED})],
    ),
]

# Findings that stand near a negation without being part of what it negates.
_OUTSIDE = [
    *_cases(
        "outside_scope",
        "en",
        [
            (
                "Brachydactyly (absence of some phalanges), hypoplastic nails, "
                "symphalangism (ankylosis of the joints) and craniosynostosis.",
                {
                    "hypoplastic nails": PRESENT,
                    "symphalangism": PRESENT,
                    "craniosynostosis": PRESENT,
                },
            ),
            (
                "The correlation has not been evaluated for specific types of "
                "peripheral nerve tumors.",
                {"nerve tumors": PRESENT},
            ),
            (
                "While many, but not all, affected patients have bilateral cataracts.",
                {"cataracts": PRESENT},
            ),
            (
                "Scoliosis and cervical ribs were not found to be more frequent.",
                {"scoliosis": PRESENT},
            ),
            ("Medication for epilepsy: none", {"epilepsy": PRESENT}),
            ("Response of the ataxia to treatment: none", {"ataxia": PRESENT}),
            ("No change in his ataxia.", {"ataxia": PRESENT}),
            (
                "The mother, the sister and the great-aunt of the patient had obesity.",
                {"obesity": FAMILY},
            ),
        ],
    ),
    *_cases(
        "outside_scope",
        "de",
        [("Medikation bei Epilepsie: keine", {"epilepsie": PRESENT})],
    ),
]

CASES: list[Case] = [
    *_wrapped_cases(),
    *_SHORT_WRAPS,
    *_LISTS,
    *_FORMS,
    *_SCOPES,
    *_FAMILY,
    *_ABSENCE,
    *_NORMAL,
    *_OUTSIDE,
]
