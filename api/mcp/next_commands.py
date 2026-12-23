"""Builders for ``_meta.next_commands`` entries: ``{tool, arguments}`` steps.

Every successful list/record response and every error envelope carries a small
set of ready-to-call next steps so an LLM client can chain the canonical
workflow without re-reading the capabilities surface.
"""

from __future__ import annotations

from typing import Any

from phentrieve.assertion_vocab import (
    AFFIRMED,
    PROBAND,
    UNKNOWN,
    canonicalize_assertion,
)

# Term fields the exporter writes into the packet or its sidecar.
_EXPORT_DETAIL_KEYS = ("experiencer", "temporality", "certainty", "modifiers")


def cmd(tool: str, **arguments: Any) -> dict[str, Any]:
    """One ready-to-call next step."""
    return {"tool": tool, "arguments": arguments}


def after_search(
    results: list[dict[str, Any]],
    query_assertion_status: str | None = AFFIRMED,
    query_experiencer: str | None = PROBAND,
) -> list[dict[str, Any]]:
    """After search: compare the top hits, or export the single hit.

    Every step is executable from the data already returned -- no free-text
    placeholder the client cannot fill (defect L2). The single hit carries the
    query's assertion, so a search for "no seizures" is not exported as observed;
    when that is unknown the client has to state it. A query about a relative
    ("brother has scoliosis") gets no export step, and one that names both persons
    leaves the experiencer to the client.
    """
    hits = [r for r in results if r.get("hpo_id")]
    if len(hits) >= 2:
        return [
            cmd(
                "compare_hpo_terms",
                term1_id=hits[0]["hpo_id"],
                term2_id=hits[1]["hpo_id"],
            )
        ]
    if not hits or query_experiencer not in (PROBAND, UNKNOWN, None):
        return [cmd("get_capabilities", details=["sample_calls"])]
    top = hits[0]
    assertion = canonicalize_assertion(query_assertion_status)
    return [
        cmd(
            "export_phenopacket",
            case_id="<case-id>",
            phenotypes=[
                {
                    "hpo_id": top["hpo_id"],
                    "label": top.get("label") or top.get("name") or top["hpo_id"],
                    "assertion": "<affirmed|negated|uncertain>"
                    if query_assertion_status is None or assertion == UNKNOWN
                    else assertion,
                    **(
                        {}
                        if query_experiencer == PROBAND
                        else {"experiencer": "<proband|family_history|other>"}
                    ),
                }
            ],
        )
    ]


def after_extract(
    aggregated: list[dict[str, Any]], mode: str = "standard", total: int | None = None
) -> list[dict[str, Any]]:
    """After extract: hand the aggregated terms to the phenopacket exporter.

    Carries ``score`` so the exporter records the real retrieval confidence
    instead of 0.0000 (defect H3), and reads the projected ``assertion`` key
    (falling back to legacy ``status``) so negated findings stay negated.

    R2: ``_meta`` is exempt from response-mode shaping, so the pre-fill must stay
    small: at most 5 terms under the lean modes, 25 otherwise. Beyond that -- or
    when the response itself holds only part of ``total`` terms -- the command
    names the list instead of pre-filling a subset: a ready-to-call export of the
    first five terms would silently drop the rest of the patient's findings.
    """
    if total is not None and total > len(aggregated):
        return [
            cmd(
                "export_phenopacket",
                case_id="<case-id>",
                phenotypes=f"<all {total} aggregated_hpo_terms; this response holds "
                f"only {len(aggregated)}, see _meta.truncated>",
            )
        ]
    terms = [t for t in aggregated if t.get("hpo_id") or t.get("id")]
    if not terms:
        return [cmd("get_capabilities", details=["sample_calls"])]
    if len(terms) > (5 if mode in ("minimal", "compact") else 25):
        return [
            cmd(
                "export_phenopacket",
                case_id="<case-id>",
                phenotypes="<result.aggregated_hpo_terms>",
            )
        ]
    phenotypes: list[dict[str, Any]] = []
    for t in terms:
        # projected terms use hpo_id/label/assertion; raw use id/name/status
        entry: dict[str, Any] = {
            "hpo_id": t.get("hpo_id") or t.get("id"),
            "label": t.get("label") or t.get("name"),
            "assertion": t.get("assertion") or t.get("status") or UNKNOWN,
            "score": t.get("score") or t.get("confidence"),
            # Only a true flag says more than the assertion does.
            "excluded": t.get("excluded") or None,
            **{key: t.get(key) for key in _EXPORT_DETAIL_KEYS},
        }
        phenotypes.append({k: v for k, v in entry.items() if v not in (None, [])})
    return [cmd("export_phenopacket", case_id="<case-id>", phenotypes=phenotypes)]


def after_compare(
    term1_id: str, term2_id: str, formula: str = "hybrid"
) -> list[dict[str, Any]]:
    """After compare: cross-check the same pair with the alternate formula.

    Executable from the ids already supplied -- no free-text placeholder (L2).
    """
    alternate = "simple_resnik_like" if formula == "hybrid" else "hybrid"
    return [
        cmd(
            "compare_hpo_terms",
            term1_id=term1_id,
            term2_id=term2_id,
            formula=alternate,
        )
    ]


def after_chunk(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """After chunk: search HPO terms for a chunk (the client fills in its text)."""
    if not chunks:
        return [cmd("get_capabilities")]
    # Never echo the chunk text: it is caller input (GTS-CORE-TXT-04).
    return [cmd("search_hpo_terms", text="<chunks[0].text>")]


def default_error_next_commands(
    tool_name: str, error_code: str | None = None
) -> list[dict[str, Any]]:
    """A sensible recovery step for any error lacking an explicit fallback.

    D4: for a missing/ambiguous identifier, point at search to resolve it rather
    than the generic capabilities/diagnostics steps.
    """
    if error_code in ("not_found", "ambiguous_query"):
        return [cmd("search_hpo_terms")]
    return [
        cmd("get_capabilities"),
        cmd("get_diagnostics"),
    ]
