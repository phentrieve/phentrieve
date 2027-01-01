"""Sentences in which a negation or a relative stands next to somebody's finding.

Collected in reviews of the assertion rules, with the readings of a clinician:
findings that an earlier version of the rules excluded or gave to the wrong person
("The cause of the cardiomyopathy was not identified"), and next to them the
sentences that look alike and do exclude the finding.
"""

from __future__ import annotations

from tests.unit.text_processing.assertion_corpus import (
    EXCLUDED,
    FAMILY,
    FAMILY_EXCLUDED,
    PRESENT,
    Case,
    _cases,
)

REVIEW_CASES: list[Case] = [
    *_cases(
        "reviewed",
        "en",
        [
            (
                "Neither the ataxia nor the tremor responded to treatment.",
                {"ataxia": PRESENT, "tremor": PRESENT},
            ),
            (
                "Speech was absent and there was marked hyperactivity.",
                {"hyperactivity": PRESENT},
            ),
            ("Speech was absent; seizures began at 14 months.", {"seizures": PRESENT}),
            (
                "Epilepsy and spasticity were noted while cataracts were not seen.",
                {"epilepsy": PRESENT, "spasticity": PRESENT, "cataracts": EXCLUDED},
            ),
            (
                "She had neither fever nor cough, only fatigue.",
                {"fever": EXCLUDED, "cough": EXCLUDED, "fatigue": PRESENT},
            ),
            (
                "Mother healthy, father with psoriasis, patient with short stature.",
                {"psoriasis": FAMILY, "short stature": PRESENT},
            ),
            (
                "He developed ataxia at age 5 with\nno\ntremor or\nnystagmus.",
                {"ataxia": PRESENT, "tremor": EXCLUDED, "nystagmus": EXCLUDED},
            ),
            (
                "Hearing loss was profound when nystagmus was not seen.",
                {"hearing loss": PRESENT, "nystagmus": EXCLUDED},
            ),
            (
                "The girl with polydactyly in whom syndactyly was not observed.",
                {"polydactyly": PRESENT, "syndactyly": EXCLUDED},
            ),
            (
                "The cause of the cardiomyopathy was not identified.",
                {"cardiomyopathy": PRESENT},
            ),
            (
                "A cause for her recurrent vomiting was not found.",
                {"vomiting": PRESENT},
            ),
            (
                "The gene responsible for the ataxia has not been identified.",
                {"ataxia": PRESENT},
            ),
            ("An explanation for the anemia was not found.", {"anemia": PRESENT}),
            (
                "Response of the seizures to levetiracetam was not observed.",
                {"seizures": PRESENT},
            ),
            (
                "The age of onset of hearing loss was not reported.",
                {"hearing loss": PRESENT},
            ),
            (
                "Treatment for the hypothyroidism was not reported.",
                {"hypothyroidism": PRESENT},
            ),
            (
                "Improvement of the muscle weakness was not observed.",
                {"muscle weakness": PRESENT},
            ),
            (
                "Progression of the scoliosis was not seen over two years.",
                {"scoliosis": PRESENT},
            ),
            (
                "Pathogenic variants in genes associated with epilepsy were not identified.",
                {"epilepsy": PRESENT},
            ),
            ("The microcephaly was not noted at birth.", {"microcephaly": PRESENT}),
            (
                "Ptosis was not present at birth but developed at age 3.",
                {"ptosis": PRESENT},
            ),
            (
                "The seizures were not reported to the physician until age 4.",
                {"seizures": PRESENT},
            ),
            (
                "She has migraine with aura (triggers were not identified).",
                {"migraine": PRESENT},
            ),
            (
                "Neither antiepileptics nor ketogenic diet controlled the seizures.",
                {"seizures": PRESENT},
            ),
            (
                "She cannot tolerate sunlight, with blistering after exposure.",
                {"blistering": PRESENT},
            ),
            (
                "Muscle weakness (AChR antibodies: negative)",
                {"muscle weakness": PRESENT},
            ),
            ("Cardiomyopathy gene panel: negative", {"cardiomyopathy": PRESENT}),
            ("Seizures controlled: no", {"seizures": PRESENT}),
            ("Does the rash itch? No", {"rash": PRESENT}),
            ("Hospitalized for asthma: never", {"asthma": PRESENT}),
            ("Cough productive: no", {"cough": PRESENT}),
            ("Epilepsy with known cause: no", {"epilepsy": PRESENT}),
            ("Hearing aids for hearing loss: no", {"hearing loss": PRESENT}),
            ("Seizure-free: no", {"seizure": PRESENT}),
            ("Diabetes insulin-dependent: no", {"diabetes": PRESENT}),
            ("Scoliosis requiring bracing: no", {"scoliosis": PRESENT}),
            ("Sensorineural hearing loss CMV PCR: negative", {"hearing loss": PRESENT}),
            (
                "Echo: no AS\nMitral regurgitation\nTachycardia",
                {"mitral regurgitation": PRESENT, "tachycardia": PRESENT},
            ),
            (
                "No hepatitis A\nJaundice\nPruritus",
                {"jaundice": PRESENT, "pruritus": PRESENT},
            ),
            ("No hemophilia A\nEpistaxis", {"epistaxis": PRESENT}),
            (
                "No protein C deficiency, vitamin A\nNight blindness",
                {"night blindness": PRESENT},
            ),
            (
                "The underlying cause of his recurrent pancreatitis was not found despite extensive testing.",
                {"pancreatitis": PRESENT},
            ),
            (
                "The etiology of the intellectual disability has not been identified.",
                {"intellectual disability": PRESENT},
            ),
            (
                "A genetic basis for her optic atrophy was not identified.",
                {"optic atrophy": PRESENT},
            ),
            (
                "The trigger for the anaphylaxis was not identified.",
                {"anaphylaxis": PRESENT},
            ),
            (
                "Mutations in genes known to cause retinitis pigmentosa were not found.",
                {"retinitis pigmentosa": PRESENT},
            ),
            (
                "Recurrence of the seizures was not observed after surgery.",
                {"seizures": PRESENT},
            ),
            ("Worsening of ataxia was not seen on follow-up.", {"ataxia": PRESENT}),
            ("Metastases of the melanoma were not detected.", {"melanoma": PRESENT}),
            (
                "The onset of the tremor was not noted by the family.",
                {"tremor": PRESENT},
            ),
            (
                "Copy number variants explaining the microcephaly were not detected.",
                {"microcephaly": PRESENT},
            ),
            (
                "Her epilepsy was not noted in the referral letter.",
                {"epilepsy": PRESENT},
            ),
            (
                "The hearing loss was not detected until the age of 3 years.",
                {"hearing loss": PRESENT},
            ),
            (
                "The cleft palate was not seen on prenatal ultrasound but was evident at birth.",
                {"cleft palate": PRESENT},
            ),
            (
                "Hypotonia was not present in the neonatal period; it became obvious at 6 months.",
                {"hypotonia": PRESENT},
            ),
            (
                "The proband, in whom ataxia was the first sign when tremor was not present, is 14.",
                {"ataxia": PRESENT},
            ),
            (
                "She has polydactyly that has not been reported in this syndrome.",
                {"polydactyly": PRESENT},
            ),
            (
                "Our patient had craniosynostosis which has not been observed in earlier cases.",
                {"craniosynostosis": PRESENT},
            ),
            (
                "Seizures persisted while MRI abnormalities were not detected.",
                {"seizures": PRESENT, "mri abnormalities": EXCLUDED},
            ),
            ("Asthma - hospital admissions: none", {"asthma": PRESENT}),
            (
                "Seizures under control: no\nHypotonia: yes",
                {"seizures": PRESENT, "hypotonia": PRESENT},
            ),
            ("Known triggers for migraine: none", {"migraine": PRESENT}),
            ("Complications of diabetes: none", {"diabetes": PRESENT}),
            ("Are the seizures controlled? No", {"seizures": PRESENT}),
            ("Is the hypotonia improving? No.", {"hypotonia": PRESENT}),
            (
                "Hepatomegaly with hepatitis serology: negative",
                {"hepatomegaly": PRESENT},
            ),
            (
                "Muscular dystrophy wheelchair bound: no",
                {"muscular dystrophy": PRESENT},
            ),
            ("Deafness (cochlear implant: no)", {"deafness": PRESENT}),
            (
                "Allergic rhinitis seasonal? No, perennial",
                {"allergic rhinitis": PRESENT},
            ),
            ("Epilepsy syndrome identified: no", {"epilepsy": PRESENT}),
            ("No PDA or AS\nCoarctation of the aorta", {"coarctation": PRESENT}),
            ("Past history: no influenza A\nAsthma\nEczema", {"asthma": PRESENT}),
            (
                "PROBLEMS\nNO SEIZURES, IQ NORMAL, NO VITAMIN D OR A\nATAXIA",
                {"ataxia": PRESENT},
            ),
            ("Mother healthy, father with epilepsy.", {"epilepsy": FAMILY}),
            ("Sister well, brother with asthma.", {"asthma": FAMILY}),
            ("Parents unrelated, brother with cleft lip.", {"cleft lip": FAMILY}),
            ("Father unaffected, mother: cataracts.", {"cataracts": FAMILY}),
            ("Parents non-consanguineous, sister with deafness.", {"deafness": FAMILY}),
            (
                "Two sisters healthy, brother diagnosed with leukemia.",
                {"leukemia": FAMILY},
            ),
            (
                "The brother noted muscle cramps at age 20 and was later diagnosed with myopathy.",
                {"myopathy": FAMILY},
            ),
            ("The son of the index patient presented with ptosis.", {"ptosis": FAMILY}),
            ("The daughter of his sister has ptosis.", {"ptosis": FAMILY}),
            (
                "A girl born to parents who both have sickle cell trait.",
                {"sickle cell trait": FAMILY},
            ),
            (
                "Parents healthy and nonconsanguineous, brother with autism.",
                {"autism": FAMILY},
            ),
            (
                "Severe ID with autism in whom seizures were not reported.",
                {"autism": PRESENT},
            ),
            (
                "Ears: small\nEyes: no ptosis, IOL in\nCleft palate",
                {"cleft palate": PRESENT},
            ),
            (
                "No deficiency of factor VIII, immunoglobulin A\nEasy bruising",
                {"easy bruising": PRESENT},
            ),
            ("Lower limb reflexes were absent.", {"reflexes": PRESENT}),
            ("The left kidney was absent.", {"kidney": PRESENT}),
            ("Both thumbs were absent at birth.", {"thumbs": PRESENT}),
            ("Ankle reflexes were absent.", {"reflexes": PRESENT}),
            ("Speech was absent at 5 years.", {"speech": PRESENT}),
            ("The corpus callosum was absent.", {"corpus callosum": PRESENT}),
            ("Tears were absent.", {"tears": PRESENT}),
            ("Seizures were absent.", {"seizures": EXCLUDED}),
            ("Denies sleep, appetite or behavior problems.", {"sleep": EXCLUDED}),
            ("No breast, ovary or uterus masses.", {"breast": EXCLUDED}),
            ("Father healthy, mother with epilepsy.", {"epilepsy": FAMILY}),
            ("Father healthy, mother epilepsy.", {"epilepsy": FAMILY}),
            ("Mother well, father with hypertension.", {"hypertension": FAMILY}),
            ("Parents are healthy, brother with epilepsy.", {"epilepsy": FAMILY}),
            (
                "Diagnoses:\nChronic kidney disease stage 3 with bilateral renal hypodysplasia\nDiabetes mellitus type MODY5, currently not requiring any insulin\nhyperuricemia\nhypomagnesemia",
                {"hyperuricemia": PRESENT, "hypomagnesemia": PRESENT},
            ),
            ("Epilepsy with a normal EEG was ruled out.", {"epilepsy": EXCLUDED}),
            (
                "Hepatomegaly despite normal palpation was not found.",
                {"hepatomegaly": EXCLUDED},
            ),
            ("Neither fever nor cough, severe fatigue.", {"fatigue": PRESENT}),
        ],
    ),
    *_cases(
        "reviewed",
        "de",
        [
            ("Der Mutter ist eine Ptosis aufgefallen.", {"ptosis": PRESENT}),
            ("Den Eltern fiel eine Muskelhypotonie auf.", {"muskelhypotonie": PRESENT}),
            ("Kind von Eltern mit Epilepsie.", {"epilepsie": FAMILY}),
            (
                "Weder Fieber noch Erbrechen, Durchfall seit drei Tagen.",
                {"fieber": EXCLUDED, "erbrechen": EXCLUDED, "durchfall": PRESENT},
            ),
            (
                "Ptosis links und Strabismus, eine Katarakt wurde nicht festgestellt.",
                {"ptosis": PRESENT, "strabismus": PRESENT, "katarakt": EXCLUDED},
            ),
            (
                "Niemals Krampfanfälle, seit 2019 Migräne.",
                {"krampfanfälle": EXCLUDED, "migräne": PRESENT},
            ),
            (
                "Wir berichten über die gemeinsame Patientin, die sich am 12.03.2020 in unserer\nAmbulanz vorstellte. Anamnestisch bestehen seit der frühen Kindheit rezidivierende\nKrampfanfälle. Eine Ataxie wurde von den Kollegen bisher nicht beobachtet. Der ältere\nBruder hat eine Skoliose, die Eltern sind gesund. Klinisch zeigte sich eine\nPtosis beidseits.",
                {
                    "krampfanfälle": PRESENT,
                    "ataxie": EXCLUDED,
                    "skoliose": FAMILY,
                    "ptosis": PRESENT,
                },
            ),
            ("Mutter gesund, Vater Epilepsie.", {"epilepsie": FAMILY}),
            (
                "Mutter mit Epilepsie, Patient mit Ataxie.",
                {"epilepsie": FAMILY, "ataxie": PRESENT},
            ),
            (
                "Bei der Mutter besteht eine Epilepsie, beim Kind eine Mikrozephalie.",
                {"epilepsie": FAMILY, "mikrozephalie": PRESENT},
            ),
            (
                "Familienanamnese: Diabetes; Eigenanamnese: Asthma",
                {"diabetes": FAMILY, "asthma": PRESENT},
            ),
            (
                "Weder Ataxie noch Tremor, deutliche Spastik der Beine.",
                {"ataxie": EXCLUDED, "tremor": EXCLUDED, "spastik": PRESENT},
            ),
            (
                "Der Patient hat nie geraucht, bekannte Hypertonie.",
                {"hypertonie": PRESENT},
            ),
            (
                "Noch nie Krampfanfälle, bekannte Migräne.",
                {"krampfanfälle": EXCLUDED, "migräne": PRESENT},
            ),
            (
                "Keinerlei Fieber, starker Husten.",
                {"fieber": EXCLUDED, "husten": PRESENT},
            ),
            ("Ataxie, die durch Alkohol nie verstärkt wurde.", {"ataxie": PRESENT}),
            ("Patient noch nie operiert, Skoliose bekannt.", {"skoliose": PRESENT}),
            (
                "Er war noch nie in Behandlung wegen seiner Epilepsie.",
                {"epilepsie": PRESENT},
            ),
            (
                "Weder die Skoliose noch die Kyphose wurde bisher operiert.",
                {"skoliose": PRESENT, "kyphose": PRESENT},
            ),
            ("Die Epilepsie wurde früher nicht gesehen.", {"epilepsie": PRESENT}),
            (
                "Bei der Patientin mit Ataxie wurde eine Mutation nicht gefunden.",
                {"ataxie": PRESENT},
            ),
            (
                "Eine Ursache der Kardiomyopathie wurde nicht gefunden.",
                {"kardiomyopathie": PRESENT},
            ),
            (
                "Skoliose, Kyphose und Gelenkkontrakturen; Herzgeräusch nicht vorhanden.",
                {
                    "skoliose": PRESENT,
                    "kyphose": PRESENT,
                    "gelenkkontrakturen": PRESENT,
                    "herzgeräusch": EXCLUDED,
                },
            ),
            (
                "Skoliose und Kyphose, Herzgeräusch nicht vorhanden.",
                {"skoliose": PRESENT, "kyphose": PRESENT, "herzgeräusch": EXCLUDED},
            ),
            (
                "Skoliose, Herzgeräusch nicht vorhanden.",
                {"skoliose": PRESENT, "herzgeräusch": EXCLUDED},
            ),
            (
                "Fieber: nein, Husten: ja, Schnupfen: nein",
                {"fieber": EXCLUDED, "husten": PRESENT, "schnupfen": EXCLUDED},
            ),
            ("Besserung der Ataxie: nein", {"ataxie": PRESENT}),
            (
                "Diabetes mellitus Typ 1 mit Komplikationen: keine",
                {"diabetes": PRESENT},
            ),
            (
                "Epilepsie - bekannt seit 2010, Anfallsfreiheit - nein",
                {"epilepsie": PRESENT},
            ),
            (
                "Ultraschall Niere: Zysten beidseits, Leber: negativ",
                {"zysten": PRESENT},
            ),
            ("Bei Hypotonie Reflexe vorhanden: nein", {"hypotonie": PRESENT}),
            (
                "Diagnosen\nChronische Niereninsuffizienz Stadium 3 bei renaler Hypodysplasie\nDiabetes mellitus Typ MODY 5, derzeit nicht insulinpflichtig\nHyperurikämie\nKein Nachweis einer Leberbeteiligung oder eines Pankreastumors\nHypomagnesiämie",
                {
                    "niereninsuffizienz": PRESENT,
                    "diabetes": PRESENT,
                    "hyperurikämie": PRESENT,
                    "leberbeteiligung": EXCLUDED,
                    "hypomagnesiämie": PRESENT,
                },
            ),
            (
                "Diagnosen:\nChronische Niereninsuffizienz im Stadium 3 bei Nierenzysten.\nArterielle Hypertonie, medikamentös aktuell nicht eingestellt\nDiabetes mellitus Typ 2, aktuell ohne\nInsulin\nHyperurikämie",
                {"hypertonie": PRESENT, "diabetes": PRESENT, "hyperurikämie": PRESENT},
            ),
            (
                "Bei der heutigen Untersuchung keine Ödeme der Beine sichtbar\nAdipositas mit einem BMI von 34, Hirsutismus. Weiterhin\nbestehen Kopfschmerzen.",
                {
                    "ödeme": EXCLUDED,
                    "adipositas": PRESENT,
                    "hirsutismus": PRESENT,
                    "kopfschmerzen": PRESENT,
                },
            ),
            ("Mutter gesund, Vater mit Hypertonie.", {"hypertonie": FAMILY}),
            ("Vater gesund, Mutter mit Migräne.", {"migräne": FAMILY}),
            ("Vater gesund, Mutter Migräne.", {"migräne": FAMILY}),
            ("Eltern gesund, Schwester mit Zöliakie.", {"zöliakie": FAMILY}),
            ("Eltern gesund, Bruder Autismus.", {"autismus": FAMILY}),
            (
                "Der Mutter war eine Trinkschwäche aufgefallen.",
                {"trinkschwäche": PRESENT},
            ),
            ("Den Eltern war ein Strabismus aufgefallen.", {"strabismus": PRESENT}),
            (
                "Seinem Vater ist eine Gangstörung aufgefallen.",
                {"gangstörung": PRESENT},
            ),
            (
                "Den Eltern ist eine Hautveränderung aufgefallen.",
                {"hautveränderung": PRESENT},
            ),
            (
                "Diagnosen:\nCAKUT mit multizystischer Nierendysplasie links\nHNF1B-assoziierter Diabetes mellitus, derzeit nicht insulinpflichtig\nHyperurikämie\nHypomagnesiämie",
                {
                    "nierendysplasie": PRESENT,
                    "diabetes": PRESENT,
                    "hyperurikämie": PRESENT,
                    "hypomagnesiämie": PRESENT,
                },
            ),
            (
                "Diagnosen:\nChronische Niereninsuffizienz KDIGO G3a bei polyzystischer Nierenerkrankung\nArterielle Hypertonie, bislang ohne Hinweis auf Endorganschäden behandelt\nHyperparathyreoidismus\nSteatosis hepatis",
                {
                    "hypertonie": PRESENT,
                    "hyperparathyreoidismus": PRESENT,
                    "steatosis": PRESENT,
                },
            ),
            (
                "Klinischer Befund\nKeine Ödeme, kein Aszites, keine Hepatosplenomegalie tastbar\nHerzinsuffizienz NYHA II\nSkoliose",
                {
                    "hepatosplenomegalie": EXCLUDED,
                    "herzinsuffizienz": PRESENT,
                    "skoliose": PRESENT,
                },
            ),
            (
                "Beurteilung:\nSonographisch kein Nachweis einer Harntransportstörung beidseits\nNephrokalzinose\nHyperkalziurie",
                {
                    "harntransportstörung": EXCLUDED,
                    "nephrokalzinose": PRESENT,
                    "hyperkalziurie": PRESENT,
                },
            ),
            (
                "Sonographie der Nieren:\nDie Nieren sind beidseits verkleinert, kein Harnstau nachweisbar\nNierenzysten beidseits bis 2 cm\nLeber homogen",
                {"harnstau": EXCLUDED, "nierenzysten": PRESENT},
            ),
            (
                "Mentale Entwicklung unauffällig, keine Verhaltensauffälligkeiten berichtet\nMakrozephalie\nKleinwuchs",
                {
                    "verhaltensauffälligkeiten": EXCLUDED,
                    "makrozephalie": PRESENT,
                    "kleinwuchs": PRESENT,
                },
            ),
            (
                "Genetik: Heterozygote Deletion 17q12, bei den Eltern nicht nachgewiesen\nNierenzysten beidseits\nHyperurikämie",
                {"nierenzysten": PRESENT, "hyperurikämie": PRESENT},
            ),
            (
                "Er wurde in der Klinik geboren.\nFamilienanamnese für Nierenerkrankungen und Diabetes unauffällig\nNephrokalzinose bekannt, wird\nregelmäßig kontrolliert.",
                {"nephrokalzinose": PRESENT},
            ),
            (
                "Eine Epilepsie konnte bei normalem EEG ausgeschlossen werden.",
                {"epilepsie": EXCLUDED},
            ),
            (
                "Hepatomegalie bei normalem Tastbefund nicht nachweisbar.",
                {"hepatomegalie": EXCLUDED},
            ),
            (
                "Epilepsie bei unauffälligem EEG ausgeschlossen.",
                {"epilepsie": EXCLUDED},
            ),
            (
                "Ein Kleinwuchs wurde bei normaler Körpergröße nicht festgestellt.",
                {"kleinwuchs": EXCLUDED},
            ),
            (
                "Eine Nephropathie wurde bei normaler Nierenfunktion ausgeschlossen.",
                {"nephropathie": EXCLUDED},
            ),
            (
                "Nierenversagen bei normalem Kreatinin nicht vorhanden.",
                {"nierenversagen": EXCLUDED},
            ),
            (
                "Weder Fieber noch Husten, ausgeprägte Müdigkeit.",
                {"müdigkeit": PRESENT},
            ),
            (
                "Es besteht weder eine Ptosis noch ein Nystagmus, Strabismus rechts.",
                {"ptosis": EXCLUDED, "strabismus": PRESENT},
            ),
            (
                "Weder Fieber noch Husten, seit gestern Kopfschmerzen.",
                {"kopfschmerzen": PRESENT},
            ),
            ("Nie Krampfanfälle, seit der Kindheit Migräne.", {"migräne": PRESENT}),
            (
                "Bislang nie Synkopen, rezidivierende Palpitationen.",
                {"palpitationen": PRESENT},
            ),
            ("Niemals Fieber, chronischer Husten.", {"husten": PRESENT}),
            ("Er hat nie laufen gelernt und zeigt eine Spastik.", {"spastik": PRESENT}),
            (
                "Sie hat nie sprechen gelernt, Epilepsie seit dem 2. Lebensjahr.",
                {"epilepsie": PRESENT},
            ),
            (
                "Freies Laufen wurde nie erreicht bei ausgeprägter Muskelhypotonie.",
                {"muskelhypotonie": PRESENT},
            ),
            ("Sprache wurde nie erworben, Epilepsie.", {"epilepsie": PRESENT}),
            ("Die Epilepsie war nie therapieresistent.", {"epilepsie": PRESENT}),
            (
                "Weder Sprache noch freies Laufen wurden erreicht, Mikrozephalie.",
                {"mikrozephalie": PRESENT},
            ),
            ("Skoliose OP: nein", {"skoliose": PRESENT}),
            ("Progredienz der Skoliose: nein", {"skoliose": PRESENT}),
            (
                "Verschlechterung der Niereninsuffizienz: nein",
                {"niereninsuffizienz": PRESENT},
            ),
            ("Diabetes mellitus mit Endorganschäden: nein", {"diabetes": PRESENT}),
            (
                "Hörgeräteversorgung bei Schwerhörigkeit: nein",
                {"schwerhörigkeit": PRESENT},
            ),
            ("Diabetes insulinpflichtig: nein", {"diabetes": PRESENT}),
            ("Epilepsie familiär bekannt: nein", {"epilepsie": PRESENT}),
            ("Ursache der Hörminderung geklärt: nein", {"hörminderung": PRESENT}),
            ("Impfungen bei Asthma: keine", {"asthma": PRESENT}),
            ("Diabetes - Folgeschäden: keine", {"diabetes": PRESENT}),
            ("ANA: negativ, Arthritis: ja", {"arthritis": PRESENT}),
        ],
    ),
    *_cases(
        "reviewed",
        "fr",
        [
            (
                "Pas d’épilepsie chez ce patient, qui présente un nystagmus.",
                {"épilepsie": EXCLUDED, "nystagmus": PRESENT},
            ),
            (
                "Surdité chez le père, cataracte chez le patient.",
                {"surdité": FAMILY, "cataracte": PRESENT},
            ),
            ("Père sain, mère avec épilepsie.", {"épilepsie": FAMILY}),
            ("Parents sains, frère épileptique avec surdité.", {"surdité": FAMILY}),
            ("Une épilepsie avec EEG normal a été exclue.", {"épilepsie": EXCLUDED}),
            (
                "Ni fièvre ni toux, fatigue importante.",
                {"fièvre": EXCLUDED, "toux": EXCLUDED, "fatigue": PRESENT},
            ),
        ],
    ),
    *_cases(
        "reviewed",
        "nl",
        [
            ("De zoon van patiënte heeft autisme.", {"autisme": FAMILY}),
            (
                "Noch koorts noch braken, diarree sinds drie dagen.",
                {"koorts": EXCLUDED, "braken": EXCLUDED, "diarree": PRESENT},
            ),
            ("Vader gezond, moeder met epilepsie.", {"epilepsie": FAMILY}),
            ("Ouders gezond, broer met autisme.", {"autisme": FAMILY}),
            ("Zoon van patiënt heeft epilepsie.", {"epilepsie": FAMILY}),
            ("Dochter van patiënte met scoliose.", {"scoliose": FAMILY}),
            ("Epilepsie bij normaal EEG werd uitgesloten.", {"epilepsie": EXCLUDED}),
            (
                "Hepatomegalie bij normaal palpatoir onderzoek niet aanwezig.",
                {"hepatomegalie": EXCLUDED},
            ),
            (
                "Noch koorts noch hoest, ernstige vermoeidheid.",
                {"koorts": EXCLUDED, "vermoeidheid": PRESENT},
            ),
        ],
    ),
    *_cases(
        "reviewed",
        "es",
        [
            ("Padre sano, madre con epilepsia.", {"epilepsia": FAMILY}),
            ("Madre sana, padre con hipertensión.", {"hipertensión": FAMILY}),
            ("Epilepsia con EEG normal fue descartada.", {"epilepsia": EXCLUDED}),
        ],
    ),
    *_cases(
        "hedge_and_headings",
        "en",
        [
            (
                "The patient has no ataxia and possible scoliosis.",
                {"ataxia": EXCLUDED, "scoliosis": PRESENT},
            ),
            (
                "The patient has no ataxia, suspected scoliosis.",
                {"ataxia": EXCLUDED, "scoliosis": PRESENT},
            ),
            (
                "No fever, cough, or rash, probable pneumonia.",
                {"cough": EXCLUDED, "rash": EXCLUDED, "pneumonia": PRESENT},
            ),
            ("No evidence of possible seizures.", {"seizures": EXCLUDED}),
            ("No suspicion of epilepsy.", {"epilepsy": EXCLUDED}),
            ("No possible scoliosis.", {"scoliosis": EXCLUDED}),
            ("No definite or possible seizures.", {"seizures": EXCLUDED}),
            (
                "Without ataxia but with a suspected neuropathy.",
                {"ataxia": EXCLUDED, "neuropathy": PRESENT},
            ),
            (
                "No ataxia or suspected scoliosis.",
                {"ataxia": EXCLUDED, "scoliosis": EXCLUDED},
            ),
            (
                "Family history:\nEpilepsy\nBreast cancer\n\nExam:\nAtaxia",
                {"epilepsy": FAMILY, "breast cancer": FAMILY, "ataxia": PRESENT},
            ),
            (
                "Family history:\n- epilepsy\n- diabetes\nPatient history:\n- asthma",
                {"epilepsy": FAMILY, "diabetes": FAMILY, "asthma": PRESENT},
            ),
            (
                "Family history:\nEpilepsy in an uncle.\nHe has ataxia.",
                {"epilepsy": FAMILY, "ataxia": PRESENT},
            ),
            (
                "Family history:\nunremarkable\nSeizures since birth",
                {"seizures": PRESENT},
            ),
            (
                "Negative for:\n- seizures\n- ataxia\n\nScoliosis since age 3.",
                {"seizures": EXCLUDED, "ataxia": EXCLUDED, "scoliosis": PRESENT},
            ),
            (
                "The patient denies:\nchest pain\nfever\n\nExam: scoliosis",
                {"chest pain": EXCLUDED, "fever": EXCLUDED, "scoliosis": PRESENT},
            ),
            (
                "The patient denies:\n- chest pain\n- fever\nDiagnoses:\n- scoliosis",
                {"chest pain": EXCLUDED, "fever": EXCLUDED, "scoliosis": PRESENT},
            ),
            (
                "Short stature w/o scoliosis.",
                {"short stature": PRESENT, "scoliosis": EXCLUDED},
            ),
            (
                "FHx: epilepsy. Exam shows ataxia.",
                {"epilepsy": FAMILY, "ataxia": PRESENT},
            ),
            ("Her siblings have epilepsy.", {"epilepsy": FAMILY}),
            ("A nephew has autism.", {"autism": FAMILY}),
            ("His dad has migraine.", {"migraine": FAMILY}),
            ("Her husband has asthma.", {"asthma": FAMILY}),
            ("She lives with her husband and has asthma.", {"asthma": PRESENT}),
            ("Mum reports seizures.", {"seizures": PRESENT}),
            (
                "Parents are concerned about his speech delay.",
                {"speech delay": PRESENT},
            ),
            ("The parents were worried about seizures.", {"seizures": PRESENT}),
            (
                "Ultrasound revealed no hydronephrosis and a solitary kidney.",
                {"hydronephrosis": EXCLUDED, "solitary kidney": PRESENT},
            ),
            ("No fever and a persistent cough.", {"fever": EXCLUDED, "cough": PRESENT}),
            ("Without a fever or a rash.", {"fever": EXCLUDED, "rash": EXCLUDED}),
            ("Ataxia, tremor and chorea were not observed.", {"chorea": EXCLUDED}),
            ("Her brother has no seizures.", {"seizures": FAMILY_EXCLUDED}),
        ],
    ),
    *_cases(
        "hedge_and_headings",
        "de",
        [
            (
                "Keine Ataxie und möglicherweise einen Nystagmus.",
                {"ataxie": EXCLUDED, "nystagmus": PRESENT},
            ),
            (
                "Der Patient hat keine Ataxie und möglicherweise einen Nystagmus.",
                {"ataxie": EXCLUDED, "nystagmus": PRESENT},
            ),
            (
                "Keine Ataxie, V.a. Epilepsie.",
                {"ataxie": EXCLUDED, "epilepsie": PRESENT},
            ),
            (
                "Keine Ataxie, Verdacht auf Epilepsie.",
                {"ataxie": EXCLUDED, "epilepsie": PRESENT},
            ),
            (
                "Keine Ataxie und Verdacht auf Epilepsie.",
                {"ataxie": EXCLUDED, "epilepsie": PRESENT},
            ),
            ("Kein Verdacht auf Epilepsie.", {"epilepsie": EXCLUDED}),
            ("Kein V.a. Epilepsie.", {"epilepsie": EXCLUDED}),
            (
                "Kein Fieber, kein Verdacht auf Epilepsie.",
                {"fieber": EXCLUDED, "epilepsie": EXCLUDED},
            ),
            ("Keine möglichen Krampfanfälle.", {"krampfanfälle": EXCLUDED}),
            (
                "Ohne Ataxie, wahrscheinlich Migräne.",
                {"ataxie": EXCLUDED, "migräne": PRESENT},
            ),
            (
                "Familienanamnese:\nEpilepsie\nMammakarzinom\n\nBefund:\nSkoliose",
                {"epilepsie": FAMILY, "mammakarzinom": FAMILY, "skoliose": PRESENT},
            ),
            (
                "Familienanamnese:\nMutter mit Migräne.\nVater gesund.\nDer Patient hat eine Ataxie.",
                {"migräne": FAMILY, "ataxie": PRESENT},
            ),
            ("Familienanamnese:\nleer\nEpilepsie seit 2010", {"epilepsie": PRESENT}),
            (
                "Kein Fieber und ein hartnäckiger Husten.",
                {"fieber": EXCLUDED, "husten": PRESENT},
            ),
        ],
    ),
    *_cases(
        "hedge_and_headings",
        "fr",
        [
            (
                "Pas d'ataxie, suspicion de scoliose.",
                {"ataxie": EXCLUDED, "scoliose": PRESENT},
            ),
            (
                "Pas d'ataxie et une possible scoliose.",
                {"ataxie": EXCLUDED, "scoliose": PRESENT},
            ),
            ("Pas de suspicion d'épilepsie.", {"épilepsie": EXCLUDED}),
            (
                "Pas d'ataxie, épilepsie probable.",
                {"ataxie": EXCLUDED, "épilepsie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "hedge_and_headings",
        "es",
        [
            (
                "Sin ataxia, sospecha de escoliosis.",
                {"ataxia": EXCLUDED, "escoliosis": PRESENT},
            ),
            (
                "No tiene ataxia y posible escoliosis.",
                {"ataxia": EXCLUDED, "escoliosis": PRESENT},
            ),
            ("Sin sospecha de epilepsia.", {"epilepsia": EXCLUDED}),
        ],
    ),
    *_cases(
        "hedge_and_headings",
        "nl",
        [
            (
                "Geen ataxie, verdenking op scoliose.",
                {"ataxie": EXCLUDED, "scoliose": PRESENT},
            ),
            (
                "Geen ataxie en mogelijk scoliose.",
                {"ataxie": EXCLUDED, "scoliose": PRESENT},
            ),
            ("Geen verdenking op epilepsie.", {"epilepsie": EXCLUDED}),
        ],
    ),
    *_cases(
        "opposite_errors",
        "en",
        [
            ("No tremor, which was reported earlier, was seen.", {"tremor": EXCLUDED}),
            (
                "There was no evidence of seizures, which the parents had suspected.",
                {"seizures": EXCLUDED},
            ),
            (
                "No history of asthma, eczema or allergies.",
                {"asthma": EXCLUDED, "eczema": EXCLUDED, "allergies": EXCLUDED},
            ),
            ("No drug allergies or rash.", {"allergies": EXCLUDED, "rash": EXCLUDED}),
            ("No surgery for scoliosis has been performed.", {"scoliosis": PRESENT}),
            (
                "No genetic disorder or malformation was found.",
                {"malformation": EXCLUDED},
            ),
            ("No increased bleeding tendency.", {"bleeding": EXCLUDED}),
            ("No test for hearing loss was done.", {"hearing loss": PRESENT}),
            ("Seizures were not observed.", {"seizures": EXCLUDED}),
            (
                "Seizures and ataxia were not observed during follow-up.",
                {"seizures": EXCLUDED, "ataxia": EXCLUDED},
            ),
            ("Signs of cerebellar ataxia were not seen.", {"ataxia": EXCLUDED}),
            ("Hearing loss was not found on audiometry.", {"hearing loss": EXCLUDED}),
            (
                "Cardiac abnormalities were not detected by echocardiography.",
                {"cardiac abnormalities": EXCLUDED},
            ),
            ("Craniosynostosis has not been observed.", {"craniosynostosis": EXCLUDED}),
            (
                "She has short stature and hearing loss was not detected.",
                {"short stature": PRESENT, "hearing loss": EXCLUDED},
            ),
            ("Ataxia was absent.", {"ataxia": EXCLUDED}),
            ("Seizures, fever and rash were absent.", {"rash": EXCLUDED}),
            ("Bowel sounds were absent.", {"bowel sounds": PRESENT}),
            ("Radial pulses were absent.", {"pulses": PRESENT}),
            ("The septum pellucidum was absent.", {"septum": PRESENT}),
            ("Eye contact was absent.", {"eye contact": PRESENT}),
            ("The rash was not itchy.", {"rash": PRESENT}),
            ("He cannot hear, and has cataracts.", {"cataracts": PRESENT}),
            ("He cannot walk or stand.", {"walk": EXCLUDED}),
            ("Neither parent has epilepsy.", {"epilepsy": FAMILY_EXCLUDED}),
            (
                "Neither ataxia nor tremor was found.",
                {"ataxia": EXCLUDED, "tremor": EXCLUDED},
            ),
            (
                "Neither ataxia, nor tremor, nor chorea was found.",
                {"ataxia": EXCLUDED, "tremor": EXCLUDED, "chorea": EXCLUDED},
            ),
            (
                "There is neither a cleft lip nor a cleft palate.",
                {"cleft lip": EXCLUDED, "cleft palate": EXCLUDED},
            ),
            ("Fever: no\nCough: yes", {"fever": EXCLUDED, "cough": PRESENT}),
            ("History of febrile seizures: no", {"febrile seizures": EXCLUDED}),
            ("Any hearing loss? No", {"hearing loss": EXCLUDED}),
            ("Does the patient have asthma? No.", {"asthma": EXCLUDED}),
            ("Shortness of breath: denied", {"shortness of breath": EXCLUDED}),
            ("Loss of consciousness - no", {"loss of consciousness": EXCLUDED}),
            ("Easy bruising: no", {"bruising": EXCLUDED}),
            ("Rectal bleeding: none", {"bleeding": EXCLUDED}),
            ("Seizures present: no", {"seizures": EXCLUDED}),
            ("Developmental delay? no", {"developmental delay": EXCLUDED}),
            ("Blood in urine: negative", {"blood in urine": EXCLUDED}),
            ("Mother healthy, unrelated father has asthma.", {"asthma": FAMILY}),
            (
                "Healthy, non-consanguineous parents. Ataxia since birth.",
                {"ataxia": PRESENT},
            ),
            (
                "First child of healthy, unrelated parents with microcephaly.",
                {"microcephaly": PRESENT},
            ),
            ("Parents healthy, ataxia since age 3.", {"ataxia": PRESENT}),
            ("Mother noted a squint at 6 months.", {"squint": PRESENT}),
            ("Her sister noticed a tremor in her hands.", {"tremor": PRESENT}),
            (
                "Born to parents of Turkish origin with hypotonia.",
                {"hypotonia": PRESENT},
            ),
            ("The son of our patient has epilepsy.", {"epilepsy": FAMILY}),
            ("The patient's daughter has epilepsy.", {"epilepsy": FAMILY}),
            ("Epilepsy with normal MRI.", {"epilepsy": PRESENT}),
            (
                "Seizures with a normal EEG could not be ruled out.",
                {"seizures": PRESENT},
            ),
            (
                "The patient was seen for\nMarfan syndrome.",
                {"marfan syndrome": PRESENT},
            ),
            (
                "On examination there was no evidence of\nMarfan syndrome or scoliosis.",
                {"marfan syndrome": EXCLUDED, "scoliosis": EXCLUDED},
            ),
            (
                "The girl was admitted at the age of three years because there was no\nweight gain and because she had recurrent vomiting since birth.",
                {"vomiting": PRESENT},
            ),
            ("No murmur, rubs, or a gallop.", {"gallop": EXCLUDED}),
            ("No fever, but possible sepsis.", {"fever": EXCLUDED, "sepsis": PRESENT}),
            (
                "Denies chest pain, likely reflux.",
                {"chest pain": EXCLUDED, "reflux": PRESENT},
            ),
        ],
    ),
    *_cases(
        "opposite_errors",
        "de",
        [
            ("Keine Epilepsie bekannt.", {"epilepsie": EXCLUDED}),
            (
                "Keine Ataxie, kein Tremor und keine Spastik.",
                {"ataxie": EXCLUDED, "tremor": EXCLUDED, "spastik": EXCLUDED},
            ),
            ("Keine Hepatomegalie, die tastbar wäre.", {"hepatomegalie": EXCLUDED}),
            (
                "Bei dem Patienten konnte eine Hepatomegalie nicht nachgewiesen werden.",
                {"hepatomegalie": EXCLUDED},
            ),
            (
                "Nierenzysten waren sonographisch nicht nachweisbar.",
                {"nierenzysten": EXCLUDED},
            ),
            ("Klinisch wurde eine Ataxie nicht beobachtet.", {"ataxie": EXCLUDED}),
            ("Im MRT wurden Heterotopien nicht gefunden.", {"heterotopien": EXCLUDED}),
            (
                "Herzfehler und Nierenfehlbildungen wurden nicht festgestellt.",
                {"herzfehler": EXCLUDED, "nierenfehlbildungen": EXCLUDED},
            ),
            (
                "Ptosis nicht vorhanden, Strabismus vorhanden.",
                {"ptosis": EXCLUDED, "strabismus": PRESENT},
            ),
            (
                "Eine Skoliose mit Rippenbuckel wurde nicht gesehen.",
                {"skoliose": EXCLUDED},
            ),
            (
                "Der Patient hat eine Epilepsie, Auslöser wurden nicht gefunden.",
                {"epilepsie": PRESENT},
            ),
            ("Er hatte noch nie einen Krampfanfall.", {"krampfanfall": EXCLUDED}),
            (
                "Sie hat nie eine Ataxie, einen Tremor oder eine Spastik gezeigt.",
                {"ataxie": EXCLUDED, "tremor": EXCLUDED, "spastik": EXCLUDED},
            ),
            (
                "Weder Mutter noch Vater haben eine Epilepsie.",
                {"epilepsie": FAMILY_EXCLUDED},
            ),
            (
                "Weder klinisch noch sonographisch fand sich eine Hepatomegalie.",
                {"hepatomegalie": EXCLUDED},
            ),
            (
                "Weder Ataxie, Tremor noch Spastik.",
                {"ataxie": EXCLUDED, "tremor": EXCLUDED, "spastik": EXCLUDED},
            ),
            (
                "Krampfanfälle: nein, Fieber: nein, Husten: ja",
                {"krampfanfälle": EXCLUDED, "fieber": EXCLUDED, "husten": PRESENT},
            ),
            ("Diabetes mellitus: nein", {"diabetes": EXCLUDED}),
            ("Asthma bronchiale: nein", {"asthma": EXCLUDED}),
            ("Arterielle Hypertonie: nein", {"hypertonie": EXCLUDED}),
            ("Krampfanfälle vorhanden: nein", {"krampfanfälle": EXCLUDED}),
            ("Retinitis pigmentosa? Nein.", {"retinitis": EXCLUDED}),
            ("Schmerzen in den Beinen: nein", {"schmerzen": EXCLUDED}),
            ("Hatte der Patient Krampfanfälle? Nein.", {"krampfanfälle": EXCLUDED}),
            ("Mutter gesund, der Patient hat eine Ataxie.", {"ataxie": PRESENT}),
            (
                "Kind gesunder, nicht konsanguiner Eltern mit Mikrozephalie.",
                {"mikrozephalie": PRESENT},
            ),
            ("Die Eltern sorgen sich wegen der Ataxie.", {"ataxie": PRESENT}),
            ("Die Mutter hat eine Ataxie beobachtet.", {"ataxie": PRESENT}),
            ("Die Mutter hat eine Ataxie.", {"ataxie": FAMILY}),
            ("Der Vater fiel durch eine Ataxie auf.", {"ataxie": FAMILY}),
            ("Beim Bruder wurde eine Ataxie beobachtet.", {"ataxie": FAMILY}),
            (
                "Der Bruder hat seit Jahren Krampfanfälle und wird behandelt.",
                {"krampfanfälle": FAMILY},
            ),
            (
                "Der Bruder ist wegen einer Ataxie in Behandlung, die Schwester ist gesund.",
                {"ataxie": FAMILY},
            ),
            (
                "Die Patientin stellte sich mit einer deutlich ausgeprägten und progredienten\nMuskelschwäche vor. Es bestand kein\nFieber.",
                {"muskelschwäche": PRESENT, "fieber": EXCLUDED},
            ),
            (
                "Bei der Untersuchung am 3. Mai zeigte sich kein Hinweis auf vergrößerte\nLymphknoten. Die Leber war\nnicht tastbar vergrößert.",
                {"lymphknoten": EXCLUDED},
            ),
            (
                "Beurteilung:\nKein Nachweis von Nierenzysten beidseits\nHydronephrose rechts\nZustand nach Pyelonephritis.",
                {"nierenzysten": EXCLUDED, "hydronephrose": PRESENT},
            ),
            ("Keine Besserung unter Therapie, zunehmende Ataxie.", {"ataxie": PRESENT}),
            ("Keine Therapie der Epilepsie erforderlich.", {"epilepsie": PRESENT}),
            ("Keine Genmutation und keine Fehlbildungen.", {"fehlbildungen": EXCLUDED}),
            (
                "Kein Diabetes und eine arterielle Hypertonie.",
                {"diabetes": EXCLUDED, "hypertonie": PRESENT},
            ),
        ],
    ),
    *_cases(
        "opposite_errors",
        "fr",
        [
            (
                "Pas de fièvre, toux ou dyspnée.",
                {"fièvre": EXCLUDED, "toux": EXCLUDED, "dyspnée": EXCLUDED},
            ),
            ("Aucun signe d'ataxie, qui était suspectée.", {"ataxie": EXCLUDED}),
            (
                "Ni ataxie, ni tremblement.",
                {"ataxie": EXCLUDED, "tremblement": EXCLUDED},
            ),
            ("Convulsions fébriles : non", {"convulsions": EXCLUDED}),
            (
                "Épilepsie : non, asthme : oui",
                {"épilepsie": EXCLUDED, "asthme": PRESENT},
            ),
            ("Épilepsie contrôlée : non", {"épilepsie": PRESENT}),
            ("Mère saine, père épileptique.", {"épileptique": FAMILY}),
            ("L'épilepsie a été exclue.", {"épilepsie": EXCLUDED}),
            ("L'épilepsie n'a pas été exclue.", {"épilepsie": PRESENT}),
        ],
    ),
    *_cases(
        "opposite_errors",
        "es",
        [
            (
                "No presenta ataxia, temblor o convulsiones.",
                {"ataxia": EXCLUDED, "temblor": EXCLUDED, "convulsiones": EXCLUDED},
            ),
            ("Asma: no, epilepsia: sí", {"asma": EXCLUDED, "epilepsia": PRESENT}),
            ("Epilepsia controlada: no", {"epilepsia": PRESENT}),
            ("Padres sanos, ataxia desde los 3 años.", {"ataxia": PRESENT}),
            ("Sin causa conocida de la epilepsia.", {"epilepsia": PRESENT}),
        ],
    ),
    *_cases(
        "opposite_errors",
        "nl",
        [
            (
                "Geen koorts, hoest of benauwdheid.",
                {"koorts": EXCLUDED, "hoest": EXCLUDED, "benauwdheid": EXCLUDED},
            ),
            ("Een hartafwijking werd niet gevonden.", {"hartafwijking": EXCLUDED}),
            (
                "Bij onderzoek werd een scoliose niet vastgesteld.",
                {"scoliose": EXCLUDED},
            ),
            ("De oorzaak van de epilepsie werd niet gevonden.", {"epilepsie": PRESENT}),
            ("Epilepsie onder controle: nee", {"epilepsie": PRESENT}),
            ("Astma: nee, eczeem: ja", {"astma": EXCLUDED, "eczeem": PRESENT}),
            ("Geen behandeling voor epilepsie.", {"epilepsie": PRESENT}),
        ],
    ),
    # Rules without another guard, and denied findings that were read as present
    *_cases(
        "rule_guards",
        "en",
        [
            (
                "Ataxia, tremor, dystonia, chorea, myoclonus, seizures, ptosis, "
                "nystagmus, strabismus, cataract, deafness, scoliosis and kyphosis "
                "were not observed.",
                {"ataxia": EXCLUDED, "seizures": EXCLUDED, "kyphosis": EXCLUDED},
            ),
            (
                "Hearing loss (tinnitus: no)",
                {"hearing loss": PRESENT, "tinnitus": EXCLUDED},
            ),
            ("Eyes (ptosis: no)", {"ptosis": EXCLUDED}),
            ("Deafness (cochlear implant: no)", {"deafness": PRESENT}),
            ("Epilepsy (controlled: no)", {"epilepsy": PRESENT}),
            ("Is the patient having seizures: no", {"seizures": EXCLUDED}),
            ("Are you experiencing headache? No", {"headache": EXCLUDED}),
            ("Is the hypotonia improving: no", {"hypotonia": PRESENT}),
            ("Ataxia (family history: no)", {"ataxia": PRESENT}),
            ("Family history: no\nEpilepsy since birth", {"epilepsy": PRESENT}),
            ("Family history: none, ataxia since birth", {"ataxia": PRESENT}),
            ("Family history: no epilepsy. Ataxia since birth.", {"ataxia": PRESENT}),
            ("She is the sister of a boy with epilepsy.", {"epilepsy": FAMILY}),
            (  # a narrow column
                "The boy was seen last week.\nHe never had long prolonged\n"
                "generalised seizures before\nthis visit but walked rather\n"
                "slowly because severe marked\nprogressive ataxia was found.",
                {"seizures": EXCLUDED, "ataxia": PRESENT},
            ),
            (  # a heading in capitals, as wide as the lines below it
                "FEATURES THAT THE FAMILY HAS NOT REPORTED\n"
                "seizures. The patient has ataxia as well.",
                {"ataxia": PRESENT, "seizures": PRESENT},
            ),
            ("Initially seizures were not seen.", {"seizures": PRESENT}),
            (
                "Hypotonia improved and seizures were not observed.",
                {"hypotonia": PRESENT, "seizures": EXCLUDED},
            ),
            (
                "Negative for:\nEpilepsy\nAtaxia since 2019",
                {"epilepsy": EXCLUDED, "ataxia": PRESENT},
            ),
            (
                "She has ataxia, and fever was ruled out.",
                {"ataxia": PRESENT, "fever": EXCLUDED},
            ),
            (
                "Hearing loss was ruled out to be the cause of the speech delay.",
                {"hearing loss": PRESENT},
            ),
        ],
    ),
    *_cases(
        "rule_guards",
        "de",
        [
            ("Epilepsie (Fieberkr\u00e4mpfe: nein)", {"fieberkr\u00e4mpfe": EXCLUDED}),
            ("Ataxie (Familienanamnese: nein)", {"ataxie": PRESENT}),
            (
                "Der Onkel m\u00fctterlicherseits hatte Epilepsie.",
                {"epilepsie": FAMILY},
            ),
        ],
    ),
    *_cases(
        "rule_guards",
        "fr",
        [("Est la toux productive: non", {"toux": PRESENT})],
    ),
]

# Findings that were read correctly before the rules of this release.
REGRESSION_CASES: list[tuple[str, str, dict[str, str]]] = [
    ("en", "Ptosis was seen in her brother.", {"ptosis": FAMILY}),
    ("en", "Ptosis is also present in his mother.", {"ptosis": FAMILY}),
    (
        "en",
        "A girl with ataxia was found to carry a translocation which was also "
        "present in her father.",
        {"ataxia": PRESENT},
    ),
    ("en", "The father reportedly has ptosis.", {"ptosis": FAMILY}),
    ("en", "He was seen with his mother and has ptosis.", {"ptosis": PRESENT}),
    ("en", "Brother with epilepsy, sister healthy.", {"epilepsy": FAMILY}),
    ("en", "She is the daughter of a man with deafness.", {"deafness": FAMILY}),
    ("en", "No fever. Mother\nhealthy, father with epilepsy.", {"epilepsy": FAMILY}),
    ("de", "Eine Ptosis kommt bei der Mutter vor.", {"ptosis": FAMILY}),
    ("de", "Eine Ptosis wurde bei dem Vater beobachtet.", {"ptosis": FAMILY}),
    ("de", "Von der Mutter wurde eine Ptosis bemerkt.", {"ptosis": PRESENT}),
    ("nl", "Ptosis komt ook voor bij zijn moeder.", {"ptosis": FAMILY}),
    ("en", "He is not on treatment for epilepsy.", {"epilepsy": PRESENT}),
    ("de", "Nie operierte Gaumenspalte.", {"gaumenspalte": PRESENT}),
    ("en", "Ataxia - new symptoms: none", {"ataxia": PRESENT}),
    ("en", "Epilepsy EEG: negative", {"epilepsy": PRESENT}),
    (
        "en",
        "Seizures not present, ataxia present.",
        {"seizures": EXCLUDED, "ataxia": PRESENT},
    ),
    (
        "en",
        "Hypotonia improved and seizures were not seen.",
        {"hypotonia": PRESENT, "seizures": EXCLUDED},
    ),
    (
        "en",
        "Negative for seizures, positive for ataxia.",
        {"seizures": EXCLUDED, "ataxia": PRESENT},
    ),
    (
        "fr",
        "Pas de toux, suspicion d'ataxie.",
        {"toux": EXCLUDED, "ataxie": PRESENT},
    ),
]
REVIEW_CASES += [Case("regression", *row) for row in REGRESSION_CASES]
