"""GA4GH Phenopacket export tool."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

import anyio
from fastmcp.tools import ToolResult
from pydantic import Field

from api.mcp.annotations import READ_ONLY_OPEN_WORLD
from api.mcp.envelope import run_mcp_tool
from api.mcp.resources import recommended_citation
from api.mcp.schemas import PHENOPACKET_SCHEMA
from api.mcp.service_adapters import export_phenopacket_service
from api.mcp.shaping import apply_response_mode, resolve_mode
from api.mcp.tools._common import (
    MAX_TEXT_CHARS,
    ResearchAck,
    ResponseMode,
    require_research_ack,
)

if TYPE_CHECKING:
    from fastmcp import FastMCP

_Phenotypes = Annotated[
    list[dict[str, Any]],
    Field(
        min_length=1,
        max_length=500,
        examples=[
            [{"hpo_id": "HP:0001250", "label": "Seizure", "assertion": "affirmed"}]
        ],
        description="Annotations to serialize: a list of "
        "{hpo_id, label, assertion, experiencer} objects (assertion: "
        "affirmed|negated|uncertain; experiencer: proband (default)"
        "|family_history|other). Unrecognized values are rejected. Uncertain "
        "findings and those of anyone but the patient are left out of the packet "
        "and listed in _meta.dropped_phenotypes. "
        "The raw extractor shape {id, name, assertion_status} is also accepted, "
        "and a per-item score is preserved as the evidence confidence, so you "
        "can hand it the aggregated_hpo_terms from an extract call unchanged.",
    ),
]

_Subject = Annotated[
    dict[str, Any] | None,
    Field(
        description="Optional subject metadata: {id, sex, date_of_birth}. "
        "sex is UNKNOWN_SEX|FEMALE|MALE|OTHER_SEX.",
    ),
]


def register_phenopacket_tools(mcp: FastMCP) -> None:
    """Register the export_phenopacket tool."""

    @mcp.tool(
        name="export_phenopacket",
        title="Export GA4GH Phenopacket",
        annotations=READ_ONLY_OPEN_WORLD,
        output_schema=PHENOPACKET_SCHEMA,
        description=(
            "Serialize an HPO annotation set into a GA4GH Phenopacket v2 "
            "JSON bundle (with optional Phentrieve annotation sidecar). "
            "Research use only; not for clinical record generation."
        ),
    )
    async def export_phenopacket(
        case_id: Annotated[
            str,
            Field(
                min_length=1,
                max_length=256,
                description="Case identifier.",
                examples=["case-001"],
            ),
        ],
        phenotypes: _Phenotypes,
        case_label: Annotated[
            str | None,
            Field(max_length=512, description="Optional human-readable case label."),
        ] = None,
        input_text: Annotated[
            str | None,
            Field(
                max_length=MAX_TEXT_CHARS,
                description="Optional source text the annotations came from.",
            ),
        ] = None,
        subject: _Subject = None,
        include_annotation_sidecar: Annotated[
            bool,
            Field(description="Include the Phentrieve annotation sidecar object."),
        ] = True,
        research_use_acknowledged: ResearchAck = False,
        response_mode: ResponseMode = "compact",
    ) -> dict[str, Any] | ToolResult:
        mode = resolve_mode(response_mode)

        async def call() -> dict[str, Any]:
            require_research_ack(research_use_acknowledged)
            raw = await anyio.to_thread.run_sync(
                lambda: export_phenopacket_service(
                    case_id=case_id,
                    case_label=case_label,
                    input_text=input_text,
                    subject=subject,
                    phenotypes=phenotypes,
                    include_annotation_sidecar=include_annotation_sidecar,
                )
            )
            dropped = raw.pop("dropped_phenotypes", None)
            # The phenopacket and sidecar objects are canonical products: pass
            # them through whole at every mode; only the redundant
            # phenopacket_json blob is gated by verbosity (R1).
            shaped = apply_response_mode(
                raw, mode, opaque_keys=("phenopacket", "annotation_sidecar")
            )
            meta: dict[str, Any] = {
                "next_commands": [],
                "recommended_citation": recommended_citation(),
            }
            if dropped:
                meta["dropped_phenotypes"] = dropped
            shaped["_meta"] = meta
            return shaped

        return await run_mcp_tool(
            "export_phenopacket",
            call,
            response_mode=mode,
        )
