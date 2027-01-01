"""Apply the ontology guard to finding candidates and resolved findings."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from phentrieve.llm.modifier_spans import (
    attach_converted_modifier_finding,
    terms_are_colocated,
)
from phentrieve.llm.ontology_guard import (
    check_finding_term,
    check_modifier_term,
    is_non_phenotypic_abnormality,
    load_guard_map,
)
from phentrieve.llm.pipeline_phase2 import (
    append_unique_warnings,
    finding_already_expresses_modifier,
)
from phentrieve.llm.types import LLMPhenotype
from phentrieve.ontology_profiles import (
    HPO_PHENOTYPIC_ABNORMALITY_ROOT,
    OntologyProfile,
    get_default_ontology_profile,
)

logger = logging.getLogger(__name__)


def is_accepted_finding_candidate(
    hpo_id: str,
    *,
    profile: OntologyProfile,
    guard_map: Mapping[str, frozenset[str]],
) -> bool:
    """Check whether ``hpo_id`` is eligible as a finding candidate.

    Delegates to ``is_non_phenotypic_abnormality`` for the default HPO
    Phenotypic abnormality root so callers/tests monkeypatching that symbol
    retain identical behavior; uses ``check_finding_term`` for custom or
    unrestricted ``finding_roots``.
    """
    if profile.roots.finding_roots == (HPO_PHENOTYPIC_ABNORMALITY_ROOT,):
        return not is_non_phenotypic_abnormality(hpo_id, guard_map)
    return check_finding_term(hpo_id, profile=profile, ancestors_map=guard_map).accepted


def apply_ontology_guard(
    *term_lists: list[LLMPhenotype],
    profile: OntologyProfile | None = None,
    guard_map: Mapping[str, frozenset[str]] | None = None,
    extract_modifiers: bool = False,
    text: str = "",
    stats: dict[str, int] | None = None,
) -> tuple[Any, ...]:
    """Guard every list and return them plus the number of dropped terms."""
    active_profile = profile if profile is not None else get_default_ontology_profile()
    active_guard_map = load_guard_map() if guard_map is None else guard_map
    guarded_lists: list[list[LLMPhenotype]] = []
    dropped = 0
    converted = 0

    use_legacy_default_guard = (
        not extract_modifiers
        and active_profile.roots.finding_roots == (HPO_PHENOTYPIC_ABNORMALITY_ROOT,)
    )

    for terms in term_lists:
        accepted: list[LLMPhenotype] = []
        modifier_candidates: list[LLMPhenotype] = []
        for term in terms:
            if use_legacy_default_guard:
                if is_non_phenotypic_abnormality(term.term_id, active_guard_map):
                    logger.debug(
                        "ontology guard dropped non-phenotype term %s (%s)",
                        term.term_id,
                        term.label,
                    )
                    dropped += 1
                else:
                    accepted.append(term)
                continue
            decision = check_finding_term(
                term.term_id,
                profile=active_profile,
                ancestors_map=active_guard_map,
            )
            if decision.accepted:
                append_unique_warnings(term, decision.warnings)
                accepted.append(term)
            elif decision.is_modifier_term and extract_modifiers:
                modifier_candidates.append(term)
            else:
                logger.debug(
                    "ontology guard dropped non-finding term %s (%s)",
                    term.term_id,
                    term.label,
                )
                dropped += 1

        for mod_term in modifier_candidates:
            targets = [
                candidate
                for candidate in accepted
                if (
                    candidate.experiencer,
                    candidate.assertion,
                    candidate.temporality,
                )
                == (
                    mod_term.experiencer,
                    mod_term.assertion,
                    mod_term.temporality,
                )
                and terms_are_colocated(mod_term, candidate)
            ]
            if len(targets) != 1:
                logger.debug(
                    "ontology guard dropped modifier-as-finding %s (%s): targets=%d",
                    mod_term.term_id,
                    mod_term.label,
                    len(targets),
                )
                dropped += 1
                continue
            target = targets[0]
            mod_decision = check_modifier_term(
                mod_term.term_id,
                profile=active_profile,
                ancestors_map=active_guard_map,
            )
            if not mod_decision.accepted:
                append_unique_warnings(target, mod_decision.warnings)
                dropped += 1
                continue
            if finding_already_expresses_modifier(
                finding_label=target.label,
                modifier_label=mod_term.label,
                modifier_phrase=mod_term.evidence or mod_term.label,
            ):
                dropped += 1
                continue
            attach_converted_modifier_finding(
                mod_term=mod_term,
                target=target,
                text=text,
            )
            converted += 1

        guarded_lists.append(accepted)

    if stats is not None:
        stats["converted_modifier_findings"] = converted
    return tuple(guarded_lists) + (dropped,)
