"""Tests for interactive LLM trace graph rendering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_llm_trace_graph  # noqa: E402


def _sample_trace() -> dict:
    return {
        "phase1": {
            "extracted": [
                {
                    "phrase": "frequent nosebleeds",
                    "category": "abnormal",
                    "chunk_ids": [1],
                    "evidence_text": "recurrent frequent nosebleeds",
                    "actionable": True,
                },
                {
                    "phrase": "repeated head banging",
                    "category": "abnormal",
                    "chunk_ids": [2],
                    "evidence_text": "repeated head banging",
                    "actionable": True,
                },
            ],
            "groups": [
                {
                    "group_id": 1,
                    "source_chunk_ids": [1, 2],
                    "status": "completed",
                    "extracted_count": 2,
                    "extracted": [
                        {
                            "phrase": "frequent nosebleeds",
                            "chunk_ids": [1],
                            "evidence_text": "recurrent frequent nosebleeds",
                        },
                        {
                            "phrase": "repeated head banging",
                            "chunk_ids": [2],
                            "evidence_text": "repeated head banging",
                        },
                    ],
                }
            ],
            "initial_mode": "grouped_large",
            "final_mode": "grouped_large",
            "fallback_triggered": False,
            "failure_class": None,
        },
        "phase2a": {
            "candidate_sets": [
                {
                    "phrase": "frequent nosebleeds",
                    "category": "abnormal",
                    "grounded_context": {
                        "chunk_ids": [1],
                        "primary_chunk_text": "9-year-old boy seen for frequent nosebleeds",
                        "neighbor_chunk_texts": [
                            "Over 3 weeks he needed nasal packing twice.",
                        ],
                    },
                    "candidates": [
                        {
                            "id": "HP:0000421",
                            "term": "Epistaxis",
                            "score": 0.91,
                            "matched_text": "frequent nosebleeds",
                            "matched_component": "label",
                        },
                        {
                            "id": "HP:0001892",
                            "term": "Abnormal bleeding",
                            "score": 0.77,
                            "matched_text": "nasal packing",
                            "matched_component": "definition",
                        },
                    ],
                },
                {
                    "phrase": "repeated head banging",
                    "category": "abnormal",
                    "grounded_context": {
                        "chunk_ids": [2],
                        "primary_chunk_text": "His teacher reported repeated head banging in class.",
                        "neighbor_chunk_texts": [],
                    },
                    "candidates": [],
                },
            ]
        },
        "phase2b_local": {
            "resolved": [
                {
                    "phrase": "frequent nosebleeds",
                    "match_type": "matched_text_exact",
                    "hpo_id": "HP:0000421",
                    "term_name": "Epistaxis",
                }
            ],
            "unresolved": [
                {
                    "phrase": "repeated head banging",
                    "category": "abnormal",
                    "candidates": [],
                }
            ],
        },
        "phase2b_llm": {
            "resolved": [
                {
                    "phrase": "repeated head banging",
                    "hpo_id": "HP:0012168",
                    "term_name": "Head-banging",
                }
            ]
        },
        "final_annotations": [
            {
                "hpo_id": "HP:0000421",
                "term_name": "Epistaxis",
                "assertion_status": "present",
                "evidence": [
                    {
                        "phrase": "frequent nosebleeds",
                        "evidence_text": "recurrent frequent nosebleeds",
                        "chunk_ids": [1],
                    }
                ],
            },
            {
                "hpo_id": "HP:0012168",
                "term_name": "Head-banging",
                "assertion_status": "present",
                "evidence": [
                    {
                        "phrase": "repeated head banging",
                        "evidence_text": "repeated head banging",
                        "chunk_ids": [2],
                    }
                ],
            },
        ],
        "projected_predictions": ["HP:0000421", "HP:0012168"],
        "projection": {
            "assertion_projection": {"present": "present"},
        },
    }


def test_build_trace_graph_creates_expected_stage_nodes_and_edges() -> None:
    graph = render_llm_trace_graph.build_trace_graph(_sample_trace(), title="demo_case")

    node_ids = {node["id"] for node in graph["nodes"]}
    assert "document" in node_ids
    assert "chunk:1" in node_ids
    assert "chunk:2" in node_ids
    assert "phrase:frequent nosebleeds" in node_ids
    assert "candidate-summary:frequent nosebleeds" in node_ids
    assert "local:phrase:frequent nosebleeds" in node_ids
    assert "llm:phrase:repeated head banging" in node_ids
    assert "final:HP:0012168:1" in node_ids

    edges = {(edge["from"], edge["to"], edge["label"]) for edge in graph["edges"]}
    assert ("document", "chunk:1", "contains") in edges
    assert ("chunk:1", "phrase:frequent nosebleeds", "phase1") in edges
    assert (
        "phrase:frequent nosebleeds",
        "candidate-summary:frequent nosebleeds",
        "truncated",
    ) in edges
    assert (
        "candidate-summary:frequent nosebleeds",
        "local:phrase:frequent nosebleeds",
        "accepted",
    ) in edges
    assert (
        "phrase:repeated head banging",
        "llm:phrase:repeated head banging",
        "llm resolved",
    ) in edges


def test_build_trace_graph_limits_candidates_and_skips_neighbors_by_default() -> None:
    graph = render_llm_trace_graph.build_trace_graph(
        _sample_trace(),
        title="demo_case",
    )
    node_ids = {node["id"] for node in graph["nodes"]}
    assert "candidate:phrase:frequent nosebleeds:HP:0000421:0" not in node_ids
    assert "candidate:phrase:frequent nosebleeds:HP:0001892:1" not in node_ids
    assert "candidate-summary:frequent nosebleeds" in node_ids
    assert not any(node["group"] == "neighbor_chunk" for node in graph["nodes"])


def test_build_trace_graph_can_render_inline_candidates_when_requested() -> None:
    graph = render_llm_trace_graph.build_trace_graph(
        _sample_trace(),
        title="demo_case",
        max_candidates_per_phrase=1,
    )
    node_ids = {node["id"] for node in graph["nodes"]}
    assert "candidate:phrase:frequent nosebleeds:HP:0000421:0" in node_ids
    assert "candidate:phrase:frequent nosebleeds:HP:0001892:1" not in node_ids


def test_build_trace_graph_unwraps_prediction_record_shape() -> None:
    wrapped = {"case_id": "demo_case", "trace": _sample_trace()}
    graph = render_llm_trace_graph.build_trace_graph(wrapped, title="wrapped")
    node_ids = {node["id"] for node in graph["nodes"]}
    assert "phrase:repeated head banging" in node_ids


def test_render_html_embeds_graph_payload_and_vis_network_loader() -> None:
    graph = render_llm_trace_graph.build_trace_graph(_sample_trace(), title="demo_case")
    html = render_llm_trace_graph.render_trace_html(graph, title="demo_case")

    assert "vis-network" in html
    assert "Trace Viewer: demo_case" in html
    assert "GRAPH_PAYLOAD" in html
    assert "matched_text_exact" in html
    assert "Inline candidates per phrase" in html
    assert "hideEdgesOnDrag" in html

    start = html.index("const GRAPH_PAYLOAD = ") + len("const GRAPH_PAYLOAD = ")
    end = html.index(";\n", start)
    payload = json.loads(html[start:end])
    assert payload["meta"]["title"] == "demo_case"
    assert len(payload["nodes"]) == len(graph["nodes"])


def test_build_trace_graph_accepts_string_evidence_in_final_annotations() -> None:
    trace = _sample_trace()
    trace["final_annotations"] = [
        {
            "hpo_id": "HP:0000421",
            "term_name": "Epistaxis",
            "assertion_status": "present",
            "evidence": "frequent nosebleeds",
        }
    ]
    graph = render_llm_trace_graph.build_trace_graph(trace, title="demo_case")
    edges = {(edge["from"], edge["to"], edge["label"]) for edge in graph["edges"]}
    assert (
        ("local:phrase:frequent nosebleeds", "final:HP:0000421:0", "final") in edges
        or ("llm:phrase:frequent nosebleeds", "final:HP:0000421:0", "final") in edges
        or ("phrase:frequent nosebleeds", "final:HP:0000421:0", "final") in edges
    )


def test_build_trace_graph_accepts_benchmark_term_id_and_label_shape() -> None:
    trace = _sample_trace()
    trace["final_annotations"] = [
        {
            "term_id": "HP:0000421",
            "label": "Epistaxis",
            "assertion": "present",
            "evidence": "frequent nosebleeds",
        }
    ]
    graph = render_llm_trace_graph.build_trace_graph(trace, title="demo_case")
    final_nodes = [
        node for node in graph["nodes"] if node["group"] == "final_annotation"
    ]
    assert len(final_nodes) == 1
    assert final_nodes[0]["id"] == "final:HP:0000421:0"
    assert final_nodes[0]["label"] == "Epistaxis\nHP:0000421"
