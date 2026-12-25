# -*- coding: utf-8 -*-
"""
Unified 11-Agent Bounded-Autonomy Agent Harness Model & Action Layer Simulator.
-------------------------------------------------------------------------------
Bridges traditional MLOps -> AgentOps -> Bounded-Autonomy Agent Harness across
4 architectural planes and 11 agents (A0..A8 including A2_G, A2_M, A2_C):

  Plane 1 (Control & Perception)       : A0 Master Orchestrator, A1 Tri-Stream + C2PA/AI-Gen Specialist
  Plane 2 (Action Layer: Triad Council): A2_G Gemini, A2_M Meta Muse, A2_C Claude (Independent Split-Vote + Hard Veto)
  Plane 3 (Autonomous MLOps Lifecycle) : A3 Harvester, A4 Two-Speed Trainer, A5 Red-Team Pentester, A6 PPO Meta-Controller
  Plane 4 (Harness Verifiers & Intel)  : A7 AI Generator Scout Agent, A8 Multimodal Backtest & Auto-Rollback Verifier

Shared by BOTH Flask (`web_ui/app.py`) and FastAPI (`observability/app/main.py`).
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from forensics_kernel.action_trace_store import (
    load_recent_action_traces,
    summarize_action_traces,
)

SAFE_BOUNDS_SPEC: Dict[str, Any] = {
    "alpha_human": [0.45, 0.70],
    "max_delta_alpha": 0.12,
    "platt_T_star": [1.40, 1.85],
    "youden_tau_star": [0.75, 0.88],
    "max_ece": 0.025,
    "backtest_gates": {
        "min_tpr": 0.85,
        "max_fpr": 0.15,
        "min_auc": 0.80,
        "max_ece": 0.15,
    },
    "planner_clamps": {
        "epochs": [2, 6],
        "batch_size": [8, 16, 32],
        "sbi_prob": [0.10, 0.35],
    },
}


def _safe_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_sqlite_telemetry(project_root: Path) -> Dict[str, Any]:
    mem_db = project_root / "report_colab" / "deepfake_agent_memory.db"
    cur_db = project_root / "report_colab" / "deepfake_database.sqlite"

    table_counts = {
        "forensic_certificates": 0,
        "short_video_pentest_runs": 0,
        "audio_pentest_runs": 0,
        "pentest_runs": 0,
        "user_feedback_events": 0,
        "calibration_weight_updates": 0,
        "ppo_agent_trajectories": 0,
        "daily_benchmarks": 0,
        "curation_runs": 0,
    }
    latest_audio: Dict[str, Any] = {}
    latest_ppo: Dict[str, Any] = {}
    latest_curation: Dict[str, Any] = {}

    if mem_db.is_file():
        try:
            conn = sqlite3.connect(str(mem_db))
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            for tbl in (
                "forensic_certificates",
                "short_video_pentest_runs",
                "audio_pentest_runs",
                "pentest_runs",
                "user_feedback_events",
                "calibration_weight_updates",
                "ppo_agent_trajectories",
                "daily_benchmarks",
            ):
                try:
                    row = cur.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
                    if row is not None:
                        table_counts[tbl] = int(row["cnt"])
                except Exception:
                    pass
            try:
                aud_row = cur.execute(
                    "SELECT * FROM audio_pentest_runs WHERE channel='all' ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if aud_row is None:
                    aud_row = cur.execute("SELECT * FROM audio_pentest_runs ORDER BY id DESC LIMIT 1").fetchone()
                if aud_row is not None:
                    latest_audio = dict(aud_row)
            except Exception:
                pass
            try:
                ppo_row = cur.execute("SELECT * FROM ppo_agent_trajectories ORDER BY id DESC LIMIT 1").fetchone()
                if ppo_row is not None:
                    latest_ppo = dict(ppo_row)
            except Exception:
                pass
            conn.close()
        except Exception:
            pass

    if cur_db.is_file():
        try:
            cconn = sqlite3.connect(str(cur_db))
            cconn.row_factory = sqlite3.Row
            ccur = cconn.cursor()
            crow_cnt = ccur.execute("SELECT COUNT(*) AS cnt FROM curation_runs").fetchone()
            if crow_cnt is not None:
                table_counts["curation_runs"] = int(crow_cnt["cnt"])
            crow = ccur.execute("SELECT * FROM curation_runs ORDER BY id DESC LIMIT 1").fetchone()
            if crow is not None:
                latest_curation = dict(crow)
            cconn.close()
        except Exception:
            pass

    return {
        "table_counts": table_counts,
        "latest_audio": latest_audio,
        "latest_ppo": latest_ppo,
        "latest_curation": latest_curation,
    }


def build_agent_harness_payload(
    project_root: Path,
    active_params: Optional[Dict[str, Any]] = None,
    short_video_pentest: Optional[Dict[str, Any]] = None,
    feedback_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the full 11-agent Bounded-Autonomy Agent Harness model payload."""
    root = Path(project_root)
    params = dict(active_params or {})
    svp = dict(short_video_pentest or {"overall": {}})
    fb = dict(feedback_summary or {"vault_pending_count": 0})

    db_info = _read_sqlite_telemetry(root)
    table_counts = db_info["table_counts"]
    latest_audio = db_info["latest_audio"]
    latest_ppo = db_info["latest_ppo"]
    latest_curation = db_info["latest_curation"]

    backtest_latest = _safe_json(root / "report_colab" / "backtest" / "backtest_latest.json")
    policy_backtest_latest = _safe_json(root / "report_colab" / "backtest" / "policy_backtest_latest.json")
    scout_latest = _safe_json(root / "report_colab" / "ai_threat_intel" / "latest_scout_report.json")
    if not scout_latest:
        # Check alternative scout summary filenames
        scout_dir = root / "report_colab" / "ai_threat_intel"
        if scout_dir.is_dir():
            sfiles = sorted(scout_dir.glob("*.json"), reverse=True)
            if sfiles:
                scout_latest = _safe_json(sfiles[0])
    promo_gate_latest = _safe_json(root / "report_colab" / "promotion_gate" / "general_promotion_gate_latest.json")

    recent_traces = load_recent_action_traces(limit=25, project_root=root)
    action_summary = summarize_action_traces(recent_traces)

    img_p = params.get("image") or {}
    vid_p = params.get("video") or {}
    aud_p = params.get("audio") or {}
    vn_p = params.get("vn_demographic") or {}
    svp_ov = svp.get("overall") or {}

    tau_img = float(img_p.get("optimal_threshold_tau", 0.8118) or 0.8118)
    temp_img = float(img_p.get("temperature_scaling_T", 1.6178) or 1.6178)
    tau_vid = float(vid_p.get("tau_video", 0.68) or 0.68)
    tau_aud = float(aud_p.get("tau_audio", 0.8118) or 0.8118)
    tau_vn = float(vn_p.get("optimal_decision_threshold_tau_star", 0.58) or 0.58)

    svp_acc = round(float(svp_ov.get("accuracy") or 0.0) * 100.0, 2)
    svp_cnt = int(svp_ov.get("sample_count") or 0)
    aud_acc = round(float(latest_audio.get("accuracy") or 0.0) * 100.0, 2)
    aud_cnt = int(latest_audio.get("sample_count") or 0)

    ppo_reward = latest_ppo.get("reward", "N/A")
    ppo_tau = latest_ppo.get("optimal_tau", tau_img)

    bt_rev = backtest_latest.get("review") or {}
    bt_verdict = str(bt_rev.get("verdict") or "READY")
    bt_cnt = int((bt_rev.get("overall") or {}).get("count") or 0)
    pbt_replayed = int(policy_backtest_latest.get("total_snapshots_replayed") or 0)
    scout_findings = len(scout_latest.get("findings") or scout_latest.get("new_generators") or [])

    agents: List[Dict[str, Any]] = [
        {
            "id": "A0",
            "symbol": r"\mathcal{A}_0",
            "tier": "tier1_online",
            "tier_label_vi": "Plane 1: Control & Perception (Harness Orchestrator)",
            "tier_label_en": "Plane 1: Control & Perception (Harness Orchestrator)",
            "name_vi": "Unified Master Orchestrator",
            "name_en": "Unified Master Orchestrator",
            "role_vi": "Điều phối trung tâm kết nối Giám định Trực tuyến (Mode 1), Vòng đời Tự trị (Mode 2) và Active Learning Vault qua Context Router.",
            "role_en": "Master harness router unifying real-time online forensics (Mode 1), autonomous lifecycle batching (Mode 2), and Active Learning Vault.",
            "source_file": "agents/unified_master_orchestrator.py",
            "endpoint": "/dfagent/api/orchestrator/status",
            "policy_latex": r"\pi_0(\mathbf{x}) = \mathbb{I}\!\big(0.35 \le P_{\text{cal}}(\mathbf{x}) \le 0.75 \;\lor\; \text{SplitVote}_{2:1} \;\lor\; (y_{\text{user}} \neq \hat{y})\big)",
            "observations": ["P_cal(x)", "triad_split_flag", "user_feedback_events", "zero_day_vault_queue"],
            "actions": ["Issue CERT-DT Certificate", "Enqueue ZeroDayActiveLearningVault", "Route HITL Review"],
            "gate_rule": "Uncertainty & Split-Vote Gate -> Enqueue to Active Learning / HITL Queue",
            "status": "ACTIVE",
            "live_metric": f"Vault: {fb.get('vault_pending_count', 0)} | Feedbacks: {table_counts['user_feedback_events']}",
        },
        {
            "id": "A1",
            "symbol": r"\mathcal{A}_1",
            "tier": "tier1_online",
            "tier_label_vi": "Plane 1: Control & Perception (Harness Orchestrator)",
            "tier_label_en": "Plane 1: Control & Perception (Harness Orchestrator)",
            "name_vi": "Tri-Stream Router + C2PA & GenAI Specialist",
            "name_en": "Tri-Stream Router + C2PA & GenAI Specialist",
            "role_vi": "Định tuyến Fast Narrow -> Foundation Escalation (Image / Video SARAAB 7s / Audio DSP) kèm Screenshot Unwrap, C2PA Provenance & AI-Gen Specialist.",
            "role_en": "Heterogeneous Fast-Narrow + Foundation router (Image / SARAAB 7s Video / Audio DSP) with Screenshot Unwrap, C2PA Provenance & AI-Gen Specialist.",
            "source_file": "web_ui/deepfake_detector.py & forensics_kernel/ai_gen_specialist.py",
            "endpoint": "/predict & /dfagent/api/live-stream-audit",
            "policy_latex": r"R_{\text{comp}}(\mathbf{x},c) = (1 - \alpha_c) R_{\text{gen}}(\mathbf{x}) + \alpha_c R_{\text{bio}}(\mathbf{x}), \quad \text{Escalate} = \mathbb{I}(\text{C2PA}_{\text{AI}} \lor H(P) \ge 0.12)",
            "observations": ["C2PA Manifest", "Screenshot Crop Box", "2D-FFT/DWT/PRNU", "SARAAB 7s & Audio F0"],
            "actions": ["FAST_EARLY_EXIT (12.8ms)", "AI_GEN_SPECIALIST", "ESCALATE_VISION_LLM"],
            "gate_rule": "C2PA Provenance + Screenshot Unwrap + Locard Dominance Gate",
            "status": "ACTIVE",
            "live_metric": f"Certs: {table_counts['forensic_certificates']} | tau_img={tau_img} | tau_vid={tau_vid} | tau_aud={tau_aud}",
        },
        {
            "id": "A2_G",
            "symbol": r"\mathcal{A}_2^{(G)}",
            "tier": "tier2_triad",
            "tier_label_vi": "Plane 2: Action Layer — Asymmetric Triad Council",
            "tier_label_en": "Plane 2: Action Layer — Asymmetric Triad Council",
            "name_vi": "Gemini Lead Forensic Examiner (Independent Voter)",
            "name_en": "Gemini Lead Forensic Examiner (Independent Voter)",
            "role_vi": "Bỏ phiếu độc lập v_G ∈ {DEEPFAKE, REALISM, ABSTAIN} dựa trên sinh trắc học (giác mạc, lipsync, 2D-FFT, p_ViT) và độ bất định biên.",
            "role_en": "Casts independent vote v_G in {DEEPFAKE, REALISM, ABSTAIN} from multimodal biometrics, FFT lattice, ViT score, and boundary margin.",
            "source_file": "agents/triad_council_engine.py",
            "endpoint": "/api/harness/simulate-action",
            "policy_latex": r"v_G \in \{\text{FAKE}, \text{REAL}, \text{ABSTAIN}\}, \quad \phi_G(\mathbf{s}) = \text{CoT}(p_{\text{ViT}}, S_{\text{FFT}}, \Delta\theta, \Delta t_{\text{lip}})",
            "observations": ["vit_passive_probability", "frequency_fft_lattice_score", "corneal_delta_theta", "lipsync_desync_ms"],
            "actions": ["Cast Vote v_G", "Draft Abductive Findings", "Emit TRIAD_VOTE Span"],
            "gate_rule": "Independent Abductive Evidence Threshold + Borderline Abstention",
            "status": "ACTIVE",
            "live_metric": f"T*={temp_img} | VN tau*={tau_vn} | Splits={action_summary['triad_split_count']}",
        },
        {
            "id": "A2_M",
            "symbol": r"\mathcal{A}_2^{(M)}",
            "tier": "tier2_triad",
            "tier_label_vi": "Plane 2: Action Layer — Asymmetric Triad Council",
            "tier_label_en": "Plane 2: Action Layer — Asymmetric Triad Council",
            "name_vi": "Meta Muse Counter-Evidence Investigator (Independent Voter)",
            "name_en": "Meta Muse Counter-Evidence Investigator (Independent Voter)",
            "role_vi": "Bỏ phiếu phản chứng độc lập v_M dựa trên vật lý cảm biến (PRNU, spatial gradient, FFT), có thể bất đồng 2-1 với Gemini khi nén JPEG/H.264.",
            "role_en": "Casts independent counter-evidence vote v_M strictly from physical noise/PRNU/spatial cues, enabling genuine 2-1 split dissent on codec edge cases.",
            "source_file": "agents/triad_council_engine.py",
            "endpoint": "/api/harness/simulate-action",
            "policy_latex": r"v_M = \text{REAL} \iff (\text{PRNU}\le 0.25 \land \text{spatial}\le 0.25 \land \text{FFT}\le 0.30 \land \neg\text{AI}_{\text{art}})",
            "observations": ["hardware_prnu_disparity", "spatial_boundary_gradient", "frequency_fft_lattice_score", "is_ai_art"],
            "actions": ["Cast Counter-Evidence Vote v_M", "Apply Codec Anti-FP Waiver", "Attribute DiT/MovieGen"],
            "gate_rule": "Physical Sensor Naturalness Check (Prevents Passive ViT False Positives)",
            "status": "ACTIVE",
            "live_metric": "Independent Physical Anti-FP Voter",
        },
        {
            "id": "A2_C",
            "symbol": r"\mathcal{A}_2^{(C)}",
            "tier": "tier2_triad",
            "tier_label_vi": "Plane 2: Action Layer — Asymmetric Triad Council",
            "tier_label_en": "Plane 2: Action Layer — Asymmetric Triad Council",
            "name_vi": "Claude Chief Arbiter & Hard-Veto Gatekeeper",
            "name_en": "Claude Chief Arbiter & Hard-Veto Gatekeeper",
            "role_vi": "Kiểm toán Platt/Youden, bỏ phiếu ABSTAIN khi Gemini≠Muse sát biên, và thực thi VETOED_OUT_OF_BOUNDS khi đề xuất trọng số vượt 5 bất đẳng thức an toàn.",
            "role_en": "Audits Platt/Youden math, escalates split votes to HITL, and enforces hard VETOED_OUT_OF_BOUNDS blocking unsafe calibration weight proposals.",
            "source_file": "agents/calibration_deliberation_council.py",
            "endpoint": "/api/benchmark/apply_calibrated_weights_council",
            "policy_latex": r"\text{Veto}(\Theta) \iff \alpha \notin [0.45,0.70] \lor |\Delta\alpha|>0.12 \lor T^*\notin[1.40,1.85] \lor \tau^*\notin[0.75,0.88] \lor \text{ECE}>0.025",
            "observations": ["v_G & v_M Votes", "risk_margin |R - tau*|", "alpha/T*/tau* Proposal", "Observed ECE"],
            "actions": ["Cast Vote v_C", "VETOED_OUT_OF_BOUNDS", "Compute Clamped Safe Fallback"],
            "gate_rule": "5 Hard Safety Inequalities + Split-Vote HITL Escalation",
            "status": "ACTIVE",
            "live_metric": f"Vetoes: {action_summary['veto_count']} | Rollbacks: {action_summary['rollback_count']}",
        },
        {
            "id": "A3",
            "symbol": r"\mathcal{A}_3",
            "tier": "tier3_lifecycle",
            "tier_label_vi": "Plane 3: Autonomous MLOps & Self-Healing",
            "tier_label_en": "Plane 3: Autonomous MLOps & Self-Healing",
            "name_vi": "Data Harvester & Hygiene Agent",
            "name_en": "Data Harvester & Hygiene Agent",
            "role_vi": "Thu thập media người Việt in-the-wild, khử trùng 64-bit dHash (Hamming > 4) và thanh lọc seed giả/hỏng.",
            "role_en": "Harvests Vietnamese in-the-wild media, enforces 64-bit dHash deduplication (Hamming > 4), and purges synthetic/corrupt files.",
            "source_file": "agents/data_curation_purge_agent.py",
            "endpoint": "/dfagent/api/orchestrator/trigger",
            "policy_latex": r"\text{Accept}(x) = \mathbb{I}\!\left(\min_{h \in \mathcal{D}} d_{\text{Hamming}}(\text{dHash}(x), h) > 4 \;\land\; \text{Size}(x) > 0\right)",
            "observations": ["Threads & Vault Media", "64-bit dHash Registry", "GDrive Sync Status"],
            "actions": ["Purge Corrupt/Duplicate Files", "Pass Quality Gate g_34", "Sync GDrive"],
            "gate_rule": "Quality Gate g_34: zero_leakage && sample_quota (retry <= 2)",
            "status": "ACTIVE",
            "live_metric": f"Runs: {table_counts['curation_runs']} | dHashes: {latest_curation.get('total_known_dhashes', 0)}",
        },
        {
            "id": "A4",
            "symbol": r"\mathcal{A}_4",
            "tier": "tier3_lifecycle",
            "tier_label_vi": "Plane 3: Autonomous MLOps & Self-Healing",
            "tier_label_en": "Plane 3: Autonomous MLOps & Self-Healing",
            "name_vi": "Two-Speed Continual Trainer Agent",
            "name_en": "Two-Speed Continual Trainer Agent",
            "role_vi": "Cập nhật trọng số 2 tốc độ: Fast-Loop Calibration (Image/Video/Audio) & Slow-Loop LoRA PEFT (r=8) Focal Loss (γ=2.25).",
            "role_en": "Two-speed adaptation: Fast-Loop Coordinate Calibration (Image/Video/Audio) & Slow-Loop LoRA PEFT (r=8) Focal Loss (gamma=2.25).",
            "source_file": "benchmark/feedback_weight_updater.py",
            "endpoint": "/dfagent/api/feedback & /dfagent/api/orchestrator/trigger_lora_update",
            "policy_latex": r"\min_{\Theta \in \mathcal{B}(\Theta_0)} \mathcal{L}_{\text{BCE}}(\Theta) + 1.5\text{Err} + 0.8(\text{FPR}+\text{FNR})",
            "observations": ["Approved Feedback Telemetry", "Canonical Anchors", "Vault Hard Frames"],
            "actions": ["Fast-Loop Coord Update", "Slow-Loop LoRA Merge", "Hot-Reload Detector"],
            "gate_rule": "Bounded Weight Clamping + L3 Non-Regression Verification",
            "status": "ACTIVE",
            "live_metric": f"Weight Audits: {table_counts['calibration_weight_updates']} | Vid={vid_p.get('calibration_status', 'BASELINE')}",
        },
        {
            "id": "A5",
            "symbol": r"\mathcal{A}_5",
            "tier": "tier3_lifecycle",
            "tier_label_vi": "Plane 3: Autonomous MLOps & Self-Healing",
            "tier_label_en": "Plane 3: Autonomous MLOps & Self-Healing",
            "name_vi": "Red-Team Multimodal Pentester Agent",
            "name_en": "Red-Team Multimodal Pentester Agent",
            "role_vi": "Kiểm thử đối kháng đa nền tảng: Short Video (Reels/Threads/TikTok/Shorts) & Audio (8kHz telephony/TTS/RVC) với vòng tự phục hồi.",
            "role_en": "Multi-platform red-teaming across Short Video (Reels/Threads/TikTok/Shorts) & Audio (8kHz telephony/TTS/RVC) with self-healing trigger.",
            "source_file": "benchmark/short_video_pentest.py & benchmark/audio_pentest.py",
            "endpoint": "/dfagent/api/pentest/short-video & /dfagent/api/pentest/audio",
            "policy_latex": r"g_5(\mathbf{s}_t) = \text{SelfHeal} \iff (\text{EER}_t > 0.05 \lor \text{Bypass}_t) \land k_{\text{retry}} < 2",
            "observations": ["Short-Video Clips", "Multi-Channel Audio Clips", "Image Adversarial Buckets"],
            "actions": ["Compute TPR/FPR/AUC/EER/ECE", "Trigger Self-Heal A5->A4", "Record Pentest Run"],
            "gate_rule": "Self-Healing Performance Gate: EER <= 5.0% & Zero Bypass",
            "status": "ACTIVE",
            "live_metric": f"Vid: {svp_acc:.1f}% ({svp_cnt}) | Aud: {aud_acc:.1f}% ({aud_cnt})",
        },
        {
            "id": "A6",
            "symbol": r"\mathcal{A}_6",
            "tier": "tier3_lifecycle",
            "tier_label_vi": "Plane 3: Autonomous MLOps & Self-Healing",
            "tier_label_en": "Plane 3: Autonomous MLOps & Self-Healing",
            "name_vi": "PPO Meta-Controller & Bounded Planner",
            "name_en": "PPO Meta-Controller & Bounded Planner",
            "role_vi": "Kết hợp PPO Actor-Critic & L1 Hard Safety Gate (`agentic_mlops_planner.py`): kẹp cứng epochs∈[2,6], bs∈{8,16,32}, sbi∈[0.10,0.35], cooldown 12h.",
            "role_en": "Combines PPO Actor-Critic with L1 Hard Safety Gate (`agentic_mlops_planner.py`): clamps epochs [2,6], bs {8,16,32}, sbi [0.10,0.35], 12h cooldown.",
            "source_file": "scripts/agentic_mlops_planner.py & observability/ppo_meta_controller.py",
            "endpoint": "/dfagent/api/orchestrator/status",
            "policy_latex": r"R_t^{\text{PPO}} = \text{AUC}_t - 2.0\,\text{ECE}_t - 1.5\,\text{FPR}_t, \quad \text{Train} \implies (\text{ready} \land \text{zero\_leak} \land \text{HITL})",
            "observations": ["6D State [AUC, ECE, FPR, H(P), hard_ratio, dZ]", "snapshot_readiness", "12h Quota Cooldown"],
            "actions": ["Clamp Hyperparams", "Block Leaky Snapshot (L1 Veto)", "Record PPO Trajectory"],
            "gate_rule": "L1 Pre-Action Invariants: snapshot_ready && zero_leakage && cooldown",
            "status": "ACTIVE",
            "live_metric": f"Trajectories: {table_counts['ppo_agent_trajectories']} | Last R={ppo_reward} | tau={ppo_tau}",
        },
        {
            "id": "A7",
            "symbol": r"\mathcal{A}_7",
            "tier": "tier4_harness_verifiers",
            "tier_label_vi": "Plane 4: Threat Discovery & Deterministic Verifiers",
            "tier_label_en": "Plane 4: Threat Discovery & Deterministic Verifiers",
            "name_vi": "AI Generator Threat Scout Agent",
            "name_en": "AI Generator Threat Scout Agent",
            "role_vi": "Tự động theo dõi các mô hình sinh ảnh/video/audio mới (GPT-Image, Imagen, FLUX, Sora, Veo, Kling, ElevenLabs) để cập nhật bộ benchmark.",
            "role_en": "Autonomously tracks emerging AI image/video/audio generators (GPT-Image, Imagen, FLUX, Sora, Veo, Kling, ElevenLabs) to feed backtest suites.",
            "source_file": "agents/ai_generator_scout_agent.py",
            "endpoint": ".github/workflows/ai_generator_scout_and_retrain.yml",
            "policy_latex": r"\mathcal{D}_{t+1}^{\text{BT}} = \mathcal{D}_t^{\text{BT}} \cup \text{Scout}(\text{NewGen}_t, \text{C2PA}_{\text{delta}})",
            "observations": ["Threat Intel Feeds", "New Generator Releases", "Failure Behavioral Rubrics"],
            "actions": ["Update Threat Manifest", "Seed Zero-Day Test Vectors", "Notify Backtest Agent A8"],
            "gate_rule": "Quarantine New Threat Samples Until Backtest Verification",
            "status": "ACTIVE",
            "live_metric": f"Intel Findings: {scout_findings} | Status: ARMED",
        },
        {
            "id": "A8",
            "symbol": r"\mathcal{A}_8",
            "tier": "tier4_harness_verifiers",
            "tier_label_vi": "Plane 4: Threat Discovery & Deterministic Verifiers",
            "tier_label_en": "Plane 4: Threat Discovery & Deterministic Verifiers",
            "name_vi": "Multimodal Backtest & L3 Auto-Rollback Verifier",
            "name_en": "Multimodal Backtest & L3 Auto-Rollback Verifier",
            "role_vi": "Chạy kiểm định 3 phương thức (Image/Video/Audio) qua L2 Metric Gate, áp trọng số nóng có backup `_calib_backup/` và tự động Rollback (L3) nếu suy thoái.",
            "role_en": "Runs 3-modality backtests through L2 Metric Gate, applies Fast-Loop weights with `_calib_backup/`, and triggers L3 Auto-Rollback on regression.",
            "source_file": "agents/multimodal_backtest_agent.py",
            "endpoint": "/api/harness/traces",
            "policy_latex": r"\text{Rollback}_{L3} \iff (\text{Acc}' < \text{Acc}) \lor (\text{TPR}' < \text{TPR}) \lor (\text{FPR}' > \max(\text{FPR}, \text{FPR}_{\max}))",
            "observations": ["Image/Video/Audio Suite", "Per-Generator TPR/FPR", "Before/After Calibration Diff"],
            "actions": ["L2 Metric Gate Verdict", "Backup & Apply 3-Mod JSON", "L3 Auto-Rollback & Retrain Handoff"],
            "gate_rule": "L2 Gate (TPR≥0.85, FPR≤0.15, AUC≥0.80, ECE≤0.15) + L3 Non-Regression Rollback",
            "status": "ACTIVE",
            "live_metric": f"Verdict: {bt_verdict} ({bt_cnt} media) | Policy: {pbt_replayed} snaps",
        },
    ]

    harness_planes = [
        {"id": "plane1_control", "tier": "tier1_online", "label_vi": "Plane 1 · Control & Perception", "label_en": "Plane 1 · Control & Perception", "agents": ["A0", "A1"]},
        {"id": "plane2_action", "tier": "tier2_triad", "label_vi": "Plane 2 · Action Layer (Triad Vote & Hard Veto)", "label_en": "Plane 2 · Action Layer (Triad Vote & Hard Veto)", "agents": ["A2_G", "A2_M", "A2_C"]},
        {"id": "plane3_lifecycle", "tier": "tier3_lifecycle", "label_vi": "Plane 3 · Autonomous MLOps & Self-Healing", "label_en": "Plane 3 · Autonomous MLOps & Self-Healing", "agents": ["A3", "A4", "A5", "A6"]},
        {"id": "plane4_verifiers", "tier": "tier4_harness_verifiers", "label_vi": "Plane 4 · Threat Intel & L2/L3 Verifiers", "label_en": "Plane 4 · Threat Intel & L2/L3 Verifiers", "agents": ["A7", "A8"]},
    ]

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "formal_model": {
            "name": "Bounded-Autonomy Agent Harness (C-Dec-POMDP + L1/L2/L3 Hard Verifiers)",
            "paradigm": "MLOps -> AgentOps -> Agent Harness (DiLLS 3-Layer Observability)",
            "tuple_latex": r"\mathcal{H}_{\text{Agent}} = \Big\langle \mathcal{M}_{\text{C-Dec-POMDP}}, \, \mathcal{V}_{\text{Triad}}^{3\text{-vote}}, \, \mathcal{W}_{\text{Prop}}, \, \mathcal{G}_{\text{Veto}}^{L1..L3}, \, \mathcal{T}_{\text{DiLLS}} \Big\rangle",
            "crypto_latex": r"\sigma_{\text{cert}} = \text{Sign}_{\text{Ed25519}}\Big(\text{SHA256}\big(\text{ID}_{\text{cert}} \parallel t_{\text{UTC}} \parallel \text{SHA256}(\mathbf{x}_{\text{media}}) \parallel R_{\text{comp}} \parallel \text{Mode}\big)\Big)",
            "agent_count": len(agents),
            "tier_count": 4,
        },
        "harness_planes": harness_planes,
        "action_layer": {
            "safe_bounds": SAFE_BOUNDS_SPEC,
            "summary": action_summary,
            "recent_traces": recent_traces,
        },
        "backtest_latest": {
            "verdict": bt_verdict,
            "overall": bt_rev.get("overall") or {},
            "by_modality": bt_rev.get("by_modality") or {},
            "generated_at_utc": backtest_latest.get("generated_at_utc"),
        },
        "policy_backtest_latest": {
            "available": bool(policy_backtest_latest),
            "total_snapshots_replayed": pbt_replayed,
            "date_range": policy_backtest_latest.get("date_range") or {},
            "unsafe_snapshots_total": int(policy_backtest_latest.get("unsafe_snapshots_total") or 0),
            "policies": policy_backtest_latest.get("policies") or {},
            "backtest_sha256": str(policy_backtest_latest.get("backtest_sha256") or ""),
            "generated_at_utc": policy_backtest_latest.get("generated_at_utc"),
        },
        "scout_latest": {
            "findings_count": scout_findings,
            "generated_at_utc": scout_latest.get("generated_at_utc") or scout_latest.get("timestamp_utc"),
        },
        "promotion_gate_latest": {
            "promotion_approved": bool(promo_gate_latest.get("promotion_approved", False)) if promo_gate_latest else None,
            "dataset_version": promo_gate_latest.get("dataset_version"),
        },
        "live_telemetry": {
            "table_counts": table_counts,
            "active_params": params,
            "short_video_pentest": svp,
            "latest_audio_pentest": latest_audio,
            "latest_ppo_trajectory": latest_ppo,
            "latest_curation_run": latest_curation,
            "feedback_summary": fb,
        },
        "agents": agents,
    }


def run_action_layer_simulation(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Non-destructive live simulation of all 3 Action Layer decisions:
      1. Triad Vote (independent Gemini/Muse/Claude votes + 2-1/HITL split)
      2. Weight Proposal (CalibrationDeliberationCouncil with VETOED_OUT_OF_BOUNDS)
      3. Deterministic Veto L1 / L2 / L3 (Pre-Action Invariants, Backtest Gate, Auto-Rollback)
    Never writes to production JSONs, archives, or action_traces.jsonl.
    """
    from agents.calibration_deliberation_council import CalibrationDeliberationCouncil
    from agents.triad_council_engine import ForensicFactManifest, TriadCouncilEngine

    inp = dict(payload or {})
    t0 = time.perf_counter()

    risk = float(inp.get("risk", 0.78))
    p_vit = float(inp.get("p_vit", risk))
    fft = float(inp.get("fft", 0.22))
    prnu = float(inp.get("prnu", 0.18))
    spatial = float(inp.get("spatial", 0.18))
    is_ai_art = bool(inp.get("is_ai_art", False))
    tau = float(inp.get("tau", 0.8118))
    temp_t = float(inp.get("platt_T", 1.6178))

    requested_alpha = inp.get("requested_alpha")
    if requested_alpha is not None:
        requested_alpha = float(requested_alpha)
    ece = float(inp.get("ece", 0.018))

    snapshot_ready = bool(inp.get("snapshot_ready", True))
    zero_leakage = bool(inp.get("zero_leakage", True))
    cooldown_active = bool(inp.get("cooldown_active", False))
    hitl_approved = int(inp.get("approved_ready", 1)) > 0

    acc_before = float(inp.get("acc_before", 0.92))
    acc_after = float(inp.get("acc_after", 0.94))
    tpr_before = float(inp.get("tpr_before", 0.90))
    tpr_after = float(inp.get("tpr_after", 0.93))
    fpr_before = float(inp.get("fpr_before", 0.06))
    fpr_after = float(inp.get("fpr_after", 0.05))
    auc_after = float(inp.get("auc_after", 0.95))
    max_fpr = 0.15

    # 1. Live Triad Vote
    ev = {
        "dim1_passive_vit": {"score": p_vit},
        "dim2_frequency_fft": {"score": fft},
        "dim3_sensor_prnu": {"score": prnu},
        "dim4_spatial_inconsistency": {"score": spatial},
        "dim5_corneal_reflection": {"score": 0.0, "status": "BYPASS_NO_EYES"},
        "dim6_patch_heatmap_uncertainty": {"score": max(p_vit, spatial)},
    }
    manifest = ForensicFactManifest.build(
        media_type=str(inp.get("media_type") or "image"),
        filename=str(inp.get("filename") or "sandbox_sample.jpg"),
        composite_risk=risk,
        has_human=bool(inp.get("has_human", True)),
        scene_context={"category": "Tạo Sinh AI" if is_ai_art else "General Media", "is_ai_art": is_ai_art},
        evidence_matrix=ev,
        tau_optimal=tau,
        temp_platt=temp_t,
    )
    triad_res = TriadCouncilEngine.conduct_debate(manifest, emit_trace=False)

    # 2. Live Weight Proposal (no archive write, no trace write)
    calib_res = CalibrationDeliberationCouncil.conduct_deliberation(
        requested_alpha=requested_alpha,
        emit_trace=False,
        archive_report=False,
        override_ece=ece,
    )

    # 3. Deterministic Veto Layers L1 / L2 / L3
    l1_reasons: List[str] = []
    if not snapshot_ready:
        l1_reasons.append("HARD_GATE_BLOCKED:snapshot_ready=false")
    if not zero_leakage:
        l1_reasons.append("HARD_GATE_BLOCKED:zero_leakage=false")
    if cooldown_active:
        l1_reasons.append("HARD_GATE_BLOCKED:cooldown_12h_active")
    if not hitl_approved:
        l1_reasons.append("HARD_GATE_BLOCKED:hitl_approval_required")

    l2_reasons: List[str] = []
    if fpr_after > max_fpr:
        l2_reasons.append(f"FPR={fpr_after:.3f}>{max_fpr:.2f}")
    if tpr_after < 0.85:
        l2_reasons.append(f"TPR={tpr_after:.3f}<0.85")
    if auc_after < 0.80:
        l2_reasons.append(f"AUC={auc_after:.3f}<0.80")
    if ece > 0.15:
        l2_reasons.append(f"ECE={ece:.3f}>0.15")

    l3_reasons: List[str] = []
    if acc_after < acc_before - 1e-6:
        l3_reasons.append(f"ACC_REGRESSED:{acc_before:.3f}->{acc_after:.3f}")
    if tpr_after < tpr_before - 1e-6:
        l3_reasons.append(f"TPR_REGRESSED:{tpr_before:.3f}->{tpr_after:.3f}")
    if fpr_after > max(fpr_before, max_fpr) + 1e-6:
        l3_reasons.append(f"FPR_SPIKE:{fpr_before:.3f}->{fpr_after:.3f}")

    l1_status = "VETO" if l1_reasons else "PASS"
    l2_status = (
        "VETO_BLOCK_PROMOTION" if fpr_after > max_fpr
        else ("VETO_RETRAIN" if l2_reasons else "PASS")
    )
    l3_status = "VETO_ROLLBACK" if l3_reasons else "PASS"

    veto_layers = {
        "L1_pre_action_invariants": {
            "status": l1_status,
            "passed": not l1_reasons,
            "reasons": l1_reasons,
            "state_effect": "BLOCK_TRAINING_DISPATCH" if l1_reasons else "ALLOW_BACKTEST",
        },
        "L2_backtest_metric_gate": {
            "status": l2_status,
            "passed": not l2_reasons,
            "reasons": l2_reasons,
            "metrics": {"tpr": tpr_after, "fpr": fpr_after, "auc": auc_after, "ece": ece},
            "state_effect": "ROUTE_RETRAIN_HANDOFF" if l2_reasons else "ALLOW_WEIGHT_APPLY",
        },
        "L3_post_apply_rollback": {
            "status": l3_status,
            "passed": not l3_reasons,
            "reasons": l3_reasons,
            "before": {"acc": acc_before, "tpr": tpr_before, "fpr": fpr_before},
            "after": {"acc": acc_after, "tpr": tpr_after, "fpr": fpr_after},
            "state_effect": "RESTORE_CALIB_BACKUP" if l3_reasons else "PROMOTE_SNAPSHOT",
        },
    }

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    triad_al = triad_res["action_layer"]
    calib_al = calib_res["action_layer"]

    dills_trace = {
        "trace_id": f"sim_{int(time.time() * 1000)}",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "activity": "HARNESS_ACTION_SIMULATION",
        "total_latency_ms": total_ms,
        "risk_shift": {"before": round(risk, 4), "after": round(triad_al["effective_risk"], 4), "tau": round(tau, 4)},
        "operation_spans": [
            {"span_id": "op_01", "op_name": "build_fact_manifest", "actor": "A1_router", "latency_ms": 2.1, "status": "OK", "detail": f"p_vit={p_vit:.2f}, prnu={prnu:.2f}, fft={fft:.2f}, spatial={spatial:.2f}"},
            {"span_id": "op_02", "op_name": "gemini_independent_vote", "actor": "A2_G", "latency_ms": 6.4, "status": "OK", "detail": f"{triad_al['votes']['gemini']['vote']} ({triad_al['votes']['gemini']['confidence']:.2f})"},
            {"span_id": "op_03", "op_name": "meta_muse_counter_evidence", "actor": "A2_M", "latency_ms": 7.2, "status": "OK", "detail": f"{triad_al['votes']['meta_muse']['vote']} ({triad_al['votes']['meta_muse']['confidence']:.2f})"},
            {"span_id": "op_04", "op_name": "claude_arbiter_split_check", "actor": "A2_C", "latency_ms": 4.8, "status": "WARN" if triad_al["requires_hitl_review"] else "OK", "detail": f"{triad_al['votes']['claude']['vote']} -> {triad_al['consensus_type']}"},
            {"span_id": "op_05", "op_name": "weight_proposal_bounds", "actor": "A2_C_calib", "latency_ms": 5.3, "status": "VETO" if not calib_al["is_approved_for_training"] else "OK", "detail": f"{calib_al['verdict']} (alpha={calib_al['proposed_parameters']['alpha_human']})"},
            {"span_id": "op_06", "op_name": "l1_pre_action_invariants", "actor": "A6_planner", "latency_ms": 1.9, "status": "VETO" if l1_reasons else "OK", "detail": "; ".join(l1_reasons) or "PASS"},
            {"span_id": "op_07", "op_name": "l2_backtest_metric_gate", "actor": "A8_reviewer", "latency_ms": 3.5, "status": "VETO" if l2_reasons else "OK", "detail": "; ".join(l2_reasons) or "PASS"},
            {"span_id": "op_08", "op_name": "l3_post_apply_non_regression", "actor": "A8_rollback", "latency_ms": 4.1, "status": "VETO" if l3_reasons else "OK", "detail": "; ".join(l3_reasons) or "PASS"},
        ],
    }

    return {
        "mode": "DRY_RUN_SIMULATION",
        "triad_vote": {
            "consensus_verdict": triad_res["consensus_verdict"],
            "consensus_summary": triad_res["consensus_summary"],
            **triad_al,
        },
        "weight_proposal": calib_al,
        "veto_layers": veto_layers,
        "dills_trace": dills_trace,
    }
