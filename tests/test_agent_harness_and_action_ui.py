# -*- coding: utf-8 -*-
"""Comprehensive verification tests for the Upgraded Action Layer & 11-Agent Harness UI."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_triad_independent_votes_unanimous_and_split_hitl(tmp_path: Path):
    from agents.triad_council_engine import ForensicFactManifest, TriadCouncilEngine
    from forensics_kernel.action_trace_store import load_recent_action_traces

    trace_file = tmp_path / "traces.jsonl"

    # 1. Unanimous DEEPFAKE (AI art / C2PA + strong artifacts)
    ev_fake = {
        "dim1_passive_vit": {"score": 0.96},
        "dim2_frequency_fft": {"score": 0.62},
        "dim3_sensor_prnu": {"score": 0.58},
        "dim4_spatial_inconsistency": {"score": 0.64},
        "dim5_corneal_reflection": {"score": 0.0, "status": "BYPASS_NO_EYES"},
    }
    m_fake = ForensicFactManifest.build(
        media_type="image",
        filename="chatgpt_test.jpg",
        composite_risk=0.95,
        has_human=True,
        scene_context={"category": "Tạo Sinh AI", "is_ai_art": True},
        evidence_matrix=ev_fake,
        tau_optimal=0.8118,
    )
    res_fake = TriadCouncilEngine.conduct_debate(m_fake, emit_trace=True, trace_file=trace_file)
    assert res_fake["consensus_verdict"] == "CONFIRMED_DEEPFAKE"
    assert res_fake["action_layer"]["consensus_type"] == "UNANIMOUS_3_3"
    assert res_fake["action_layer"]["requires_hitl_review"] is False
    assert all(v["vote"] == "DEEPFAKE" for v in res_fake["action_layer"]["votes"].values())

    # 2. Unanimous REALISM
    ev_real = {
        "dim1_passive_vit": {"score": 0.12},
        "dim2_frequency_fft": {"score": 0.10},
        "dim3_sensor_prnu": {"score": 0.12},
        "dim4_spatial_inconsistency": {"score": 0.11},
        "dim5_corneal_reflection": {"score": 0.0, "status": "BYPASS_NO_EYES"},
    }
    m_real = ForensicFactManifest.build(
        media_type="image",
        filename="real_photo.jpg",
        composite_risk=0.14,
        has_human=True,
        scene_context={"category": "General Media", "is_ai_art": False},
        evidence_matrix=ev_real,
        tau_optimal=0.8118,
    )
    res_real = TriadCouncilEngine.conduct_debate(m_real, emit_trace=True, trace_file=trace_file)
    assert res_real["consensus_verdict"] == "VERIFIED_AUTHENTIC_REALISM"
    assert res_real["action_layer"]["consensus_type"] == "UNANIMOUS_3_3"
    assert res_real["action_layer"]["requires_hitl_review"] is False

    # 3. Split vote / HITL escalation: high passive risk near threshold, strongly natural physics
    ev_split = {
        "dim1_passive_vit": {"score": 0.78},
        "dim2_frequency_fft": {"score": 0.18},
        "dim3_sensor_prnu": {"score": 0.14},
        "dim4_spatial_inconsistency": {"score": 0.16},
        "dim5_corneal_reflection": {"score": 0.0, "status": "BYPASS_NO_EYES"},
    }
    m_split = ForensicFactManifest.build(
        media_type="image",
        filename="edge_compression.jpg",
        composite_risk=0.78,
        has_human=True,
        scene_context={"category": "General Media", "is_ai_art": False},
        evidence_matrix=ev_split,
        tau_optimal=0.8118,
    )
    # Force Gemini & Muse to disagree cleanly with a borderline margin:
    # With risk=0.82 (above tau=0.8118, margin=0.008 < 0.08), Gemini=DEEPFAKE, Muse=REALISM, Claude=ABSTAIN -> HUNG_ESCALATE_HITL!
    m_split["calibration_and_decision"]["composite_risk_score"] = 0.82
    res_split = TriadCouncilEngine.conduct_debate(m_split, emit_trace=True, trace_file=trace_file)
    al = res_split["action_layer"]
    assert al["votes"]["gemini"]["vote"] == "DEEPFAKE"
    assert al["votes"]["meta_muse"]["vote"] == "REALISM"
    assert al["votes"]["claude"]["vote"] == "ABSTAIN"
    assert al["consensus_type"] == "HUNG_ESCALATE_HITL"
    assert al["requires_hitl_review"] is True
    assert res_split["consensus_verdict"] == "ESCALATED_HITL_SPLIT_VOTE"

    traces = load_recent_action_traces(limit=10, action_type="TRIAD_VOTE", trace_file=trace_file, include_seeds_if_empty=False)
    assert len(traces) == 3


def test_calibration_council_hard_veto_out_of_bounds(tmp_path: Path):
    from agents.calibration_deliberation_council import CalibrationDeliberationCouncil
    from forensics_kernel.action_trace_store import load_recent_action_traces

    trace_file = tmp_path / "calib_traces.jsonl"

    # Safe proposal
    ok = CalibrationDeliberationCouncil.conduct_deliberation(
        requested_alpha=0.62,
        emit_trace=True,
        archive_report=False,
        trace_file=trace_file,
        override_ece=0.018,
    )
    assert ok["consensus_verdict"] == "APPROVED"
    assert ok["is_approved_for_training"] is True
    assert ok["veto_reasons"] == []
    assert ok["clamped_safe_fallback"] is None

    # Out-of-bounds proposal (alpha=0.90 violates alpha ceiling AND max delta_alpha AND ECE > 0.025)
    vetoed = CalibrationDeliberationCouncil.conduct_deliberation(
        requested_alpha=0.90,
        emit_trace=True,
        archive_report=False,
        trace_file=trace_file,
        override_ece=0.035,
    )
    assert vetoed["consensus_verdict"] == "VETOED_OUT_OF_BOUNDS"
    assert vetoed["is_approved_for_training"] is False
    assert len(vetoed["veto_reasons"]) >= 2
    fb = vetoed["clamped_safe_fallback"]
    assert fb is not None
    assert 0.45 <= fb["alpha_human"] <= 0.70

    veto_traces = load_recent_action_traces(limit=10, action_type="DETERMINISTIC_VETO", trace_file=trace_file, include_seeds_if_empty=False)
    assert len(veto_traces) == 1
    assert veto_traces[0]["decision"] == "VETOED_OUT_OF_BOUNDS"


def test_action_trace_store_record_filter_summarize(tmp_path: Path):
    from forensics_kernel.action_trace_store import (
        load_recent_action_traces,
        record_action_trace,
        summarize_action_traces,
    )

    tf = tmp_path / "store.jsonl"
    record_action_trace({"action_type": "TRIAD_VOTE", "decision": "ESCALATED_HITL_SPLIT_VOTE", "outputs_summary": {"requires_hitl_review": True}}, trace_file=tf)
    record_action_trace({"action_type": "WEIGHT_PROPOSAL", "decision": "APPROVED"}, trace_file=tf)
    record_action_trace({"action_type": "DETERMINISTIC_VETO", "decision": "ROLLED_BACK_REGRESSION", "outputs_summary": {"rolled_back": True}}, trace_file=tf)

    all_t = load_recent_action_traces(limit=10, trace_file=tf, include_seeds_if_empty=False)
    assert len(all_t) == 3
    summary = summarize_action_traces(all_t)
    assert summary["counts_by_type"]["TRIAD_VOTE"] == 1
    assert summary["counts_by_type"]["WEIGHT_PROPOSAL"] == 1
    assert summary["counts_by_type"]["DETERMINISTIC_VETO"] == 1
    assert summary["triad_split_count"] == 1
    assert summary["veto_count"] == 1
    assert summary["rollback_count"] == 1

    only_veto = load_recent_action_traces(limit=10, action_type="DETERMINISTIC_VETO", trace_file=tf, include_seeds_if_empty=False)
    assert len(only_veto) == 1


def test_agent_harness_model_11_agents_and_simulation():
    from forensics_kernel.agent_harness_model import (
        build_agent_harness_payload,
        run_action_layer_simulation,
    )

    payload = build_agent_harness_payload(project_root=PROJECT_ROOT)
    assert payload["formal_model"]["agent_count"] == 11
    assert payload["formal_model"]["tier_count"] == 4
    agent_ids = {a["id"] for a in payload["agents"]}
    assert {"A0", "A1", "A2_G", "A2_M", "A2_C", "A3", "A4", "A5", "A6", "A7", "A8"}.issubset(agent_ids)
    assert len(payload["harness_planes"]) == 4

    sim = run_action_layer_simulation({
        "risk": 0.82,
        "p_vit": 0.82,
        "prnu": 0.14,
        "spatial": 0.15,
        "fft": 0.18,
        "requested_alpha": 0.88,
        "ece": 0.032,
        "acc_before": 0.94,
        "acc_after": 0.81,
        "fpr_after": 0.21,
        "zero_leakage": False,
    })
    assert sim["triad_vote"]["consensus_type"] == "HUNG_ESCALATE_HITL"
    assert sim["weight_proposal"]["verdict"] == "VETOED_OUT_OF_BOUNDS"
    assert sim["veto_layers"]["L1_pre_action_invariants"]["status"] == "VETO"
    assert sim["veto_layers"]["L2_backtest_metric_gate"]["status"] == "VETO_BLOCK_PROMOTION"
    assert sim["veto_layers"]["L3_post_apply_rollback"]["status"] == "VETO_ROLLBACK"
    assert len(sim["dills_trace"]["operation_spans"]) >= 6


def test_flask_harness_routes():
    from web_ui.app import app as flask_app

    client = flask_app.test_client()

    for path in ("/agentic-ai", "/dfagent/agentic-ai", "/df/agentic-ai"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert b"actionLayerVisualizer" in r.data

    r_model = client.get("/api/agentic/model")
    assert r_model.status_code == 200
    mdata = r_model.get_json()
    assert mdata["formal_model"]["agent_count"] == 11
    assert "action_layer" in mdata

    r_tr = client.get("/api/harness/traces?limit=10")
    assert r_tr.status_code == 200
    tdata = r_tr.get_json()
    assert tdata["status"] == "ok"
    assert "summary" in tdata and "traces" in tdata

    r_sim = client.post("/api/harness/simulate-action", json={"requested_alpha": 0.90, "ece": 0.03})
    assert r_sim.status_code == 200
    sdata = r_sim.get_json()
    assert sdata["status"] == "ok"
    assert sdata["weight_proposal"]["verdict"] == "VETOED_OUT_OF_BOUNDS"


def test_ui_templates_synced_and_cockpit_integrated():
    p_web = PROJECT_ROOT / "web_ui" / "templates" / "agentic_ai_model.html"
    p_obs = PROJECT_ROOT / "observability" / "static" / "agentic_ai_model.html"
    p_obs_dir = PROJECT_ROOT / "observability" / "static" / "agentic-ai" / "index.html"

    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (p_web, p_obs, p_obs_dir)}
    assert len(hashes) == 1, "All 3 copies of agentic_ai_model.html must stay byte-for-byte identical"

    cockpit_html = (PROJECT_ROOT / "observability" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="tab-harness-actions"' in cockpit_html
    assert 'id="nav-harness-actions"' in cockpit_html
    assert "loadHarnessActionCenter" in cockpit_html
    assert "runCockpitActionPreset" in cockpit_html
