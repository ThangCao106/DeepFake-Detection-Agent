#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Autonomous Emerging AI Image Generator Scout & Continual Retraining Coordinator.
---------------------------------------------------------------------------------
Pure Python stdlib agent (zero extra deps) that continuously tracks emerging
AI image generators, newly published forensic datasets, SOTA detection papers,
and real production false-negative bursts to trigger bounded retraining through
the existing closed-loop MLOps pipeline (`crawl_training_corpus.yml` ->
`agentic_mlops_planner.py` -> `gpu_train_and_promote_general.yml`).

Discovery Feeds:
  1. HuggingFace Models API (trending text-to-image & image-to-image generators)
  2. HuggingFace Datasets API (new AI-generated image & deepfake forensic datasets)
  3. arXiv Atom API (`cs.CV`) + OpenAlex API (latest AI-image detection research)
  4. Production SQLite Human-Review Feedback Miner (`user_feedback_events`)

Hard Safety Invariants:
  - Never bypasses `scripts/agentic_mlops_planner.py` or locked-test promotion gates.
  - Emits machine-readable `retrain_dispatch_manifest.json` + executive report `.md`.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sqlite3
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "DeepTrace-AIGen-Scout/1.0 (mailto:security@deeptrace.io.vn)"

GENERATOR_KEYWORDS: Dict[str, List[str]] = {
    "OpenAI_GPT_Image": ["chatgpt", "gpt-image", "gpt image", "openai", "dall-e", "dalle", "sora image"],
    "Google_Gemini_Imagen": ["gemini", "imagen", "nano banana", "synthid", "google ai"],
    "FLUX_BFL": ["flux", "black-forest-labs", "bfl", "kontext"],
    "Midjourney": ["midjourney", "mjv6", "mjv7"],
    "SD3_SDXL": ["stable-diffusion-3", "sd3", "sdxl", "sd3.5"],
    "Qwen_Image": ["qwen-image", "qwen image", "qwen2.5-vl"],
    "HiDream_Kolors_OmniGen": ["hidream", "kolors", "omnigen", "seedream", "recraft", "ideogram"],
    "Identity_Preserving_I2I": ["pulid", "instantid", "photomaker", "ip-adapter", "faceid", "faceswap"],
    "Grok_Aurora": ["grok", "aurora", "xai"],
}


def _http_get_json(url: str, timeout: int = 15) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_bytes(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def discover_hf_generators(limit: int = 6) -> List[Dict[str, Any]]:
    discovered: List[Dict[str, Any]] = []
    seen = set()
    for task in ("text-to-image", "image-to-image"):
        try:
            url = (
                "https://huggingface.co/api/models"
                f"?pipeline_tag={task}&sort=likes&direction=-1&limit={limit}"
            )
            items = _http_get_json(url)
            if not isinstance(items, list):
                continue
            for it in items:
                mid = str(it.get("id") or it.get("modelId") or "")
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                discovered.append({
                    "id": mid,
                    "task": task,
                    "likes": int(it.get("likes") or 0),
                    "downloads": int(it.get("downloads") or 0),
                    "last_modified": str(it.get("lastModified") or "")[:10],
                    "url": f"https://huggingface.co/{mid}",
                })
        except Exception as exc:
            print(f"[HF Models Warning ({task})] {exc}", file=sys.stderr)
    discovered.sort(key=lambda x: x["likes"], reverse=True)
    return discovered[: limit * 2]


def discover_hf_datasets(limit: int = 6) -> List[Dict[str, Any]]:
    queries = ["ai generated image", "deepfake image", "gpt-image", "diffusion forensics"]
    datasets: List[Dict[str, Any]] = []
    seen = set()
    for q in queries:
        try:
            url = (
                "https://huggingface.co/api/datasets"
                f"?search={urllib.parse.quote_plus(q)}&sort=downloads&direction=-1&limit={max(2, limit // 2)}"
            )
            items = _http_get_json(url)
            if not isinstance(items, list):
                continue
            for it in items:
                did = str(it.get("id") or "")
                if not did or did in seen:
                    continue
                seen.add(did)
                datasets.append({
                    "id": did,
                    "query": q,
                    "downloads": int(it.get("downloads") or 0),
                    "likes": int(it.get("likes") or 0),
                    "last_modified": str(it.get("lastModified") or "")[:10],
                    "url": f"https://huggingface.co/datasets/{did}",
                })
        except Exception as exc:
            print(f"[HF Datasets Warning ({q})] {exc}", file=sys.stderr)
    datasets.sort(key=lambda x: x["downloads"], reverse=True)
    return datasets[: limit * 2]


def discover_detection_papers(limit: int = 6) -> List[Dict[str, Any]]:
    papers: List[Dict[str, Any]] = []
    seen = set()

    # 1. arXiv cs.CV
    try:
        sq = (
            'all:("AI-generated image detection" OR "diffusion-generated" OR "deepfake detection" OR "synthetic image detection") '
            'AND (cat:cs.CV OR cat:cs.LG)'
        )
        url = (
            f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(sq)}"
            f"&start=0&max_results={limit}&sortBy=submittedDate&sortOrder=descending"
        )
        root = ET.fromstring(_http_get_bytes(url))
        ns = "{http://www.w3.org/2005/Atom}"
        for entry in root.findall(f"{ns}entry"):
            title = re.sub(r"\s+", " ", entry.findtext(f"{ns}title") or "").strip()
            t_key = re.sub(r"[^a-z0-9]", "", title.lower())
            if not t_key or t_key in seen:
                continue
            seen.add(t_key)
            papers.append({
                "source": "arXiv",
                "title": title,
                "year": int((entry.findtext(f"{ns}published") or "2026")[:4]),
                "date": (entry.findtext(f"{ns}published") or "")[:10],
                "url": (entry.findtext(f"{ns}id") or "").strip(),
                "summary": re.sub(r"\s+", " ", entry.findtext(f"{ns}summary") or "").strip()[:350],
            })
    except Exception as exc:
        print(f"[arXiv Warning] {exc}", file=sys.stderr)

    # 2. OpenAlex recent detection papers (2025-2026)
    try:
        flt = (
            'title_and_abstract.search:("AI-generated image detection" OR "GPT-image" OR "FLUX" OR "Imagen") '
            '"deepfake",publication_year:2025-2026'
        )
        url = f"https://api.openalex.org/works?filter={urllib.parse.quote(flt, safe=':,')}&sort=cited_by_count:desc&per-page={limit}"
        data = _http_get_json(url)
        for item in data.get("results", []):
            title = str(item.get("title") or "").strip()
            t_key = re.sub(r"[^a-z0-9]", "", title.lower())
            if not t_key or t_key in seen:
                continue
            seen.add(t_key)
            doi = str(item.get("doi") or "")
            papers.append({
                "source": "OpenAlex",
                "title": title,
                "year": int(item.get("publication_year") or 2026),
                "date": str(item.get("publication_date") or ""),
                "citations": int(item.get("cited_by_count") or 0),
                "url": doi or str((item.get("primary_location") or {}).get("landing_page_url") or ""),
                "summary": "",
            })
    except Exception as exc:
        print(f"[OpenAlex Warning] {exc}", file=sys.stderr)

    return papers[: limit * 2]


def mine_production_false_negatives(db_path: Path) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    recent_samples: List[Dict[str, Any]] = []
    if not db_path.exists():
        return {"db_found": False, "total_human_fn": 0, "generator_fn_counts": {}, "recent_samples": []}
    try:
        con = sqlite3.connect(str(db_path))
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT feedback_id, certificate_id, media_type, predicted_label, true_label, feedback_type, "
            "composite_risk_score, user_note, source_type, review_status, created_at "
            "FROM user_feedback_events "
            "WHERE UPPER(COALESCE(source_type, 'HUMAN_REVIEW')) = 'HUMAN_REVIEW' "
            "ORDER BY id DESC LIMIT 200"
        ).fetchall()
        con.close()
        total_fn = 0
        for r in rows:
            d = dict(r)
            if str(d.get("feedback_type") or "").upper() == "FALSE_NEGATIVE" or (
                str(d.get("true_label") or "").lower() == "deepfake" and str(d.get("predicted_label") or "").lower() != "deepfake"
            ):
                total_fn += 1
                note_low = str(d.get("user_note") or "").lower()
                matched_fam = "Unknown_AI_Generator"
                for fam, kws in GENERATOR_KEYWORDS.items():
                    if any(kw in note_low for kw in kws):
                        matched_fam = fam
                        break
                counts[matched_fam] = counts.get(matched_fam, 0) + 1
                if len(recent_samples) < 15:
                    recent_samples.append({
                        "feedback_id": d.get("feedback_id"),
                        "certificate_id": d.get("certificate_id"),
                        "risk": d.get("composite_risk_score"),
                        "family": matched_fam,
                        "note": str(d.get("user_note") or "")[:120],
                        "status": d.get("review_status"),
                    })
        return {
            "db_found": True,
            "total_human_fn": total_fn,
            "generator_fn_counts": counts,
            "recent_samples": recent_samples,
        }
    except Exception as exc:
        return {"db_found": True, "error": str(exc), "total_human_fn": 0, "generator_fn_counts": {}, "recent_samples": []}


def build_retrain_plan(
    hf_models: List[Dict[str, Any]],
    hf_datasets: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    fn_intel: Dict[str, Any],
    corpus_summary_path: Path,
    min_fn_trigger: int = 2,
) -> Dict[str, Any]:
    corpus_summary = {}
    if corpus_summary_path.exists():
        try:
            corpus_summary = json.loads(corpus_summary_path.read_text(encoding="utf-8"))
        except Exception:
            corpus_summary = {}

    corpus_text = json.dumps(corpus_summary).lower()
    active_families_detected: Dict[str, int] = {}
    for m in hf_models:
        mid_low = m["id"].lower()
        for fam, kws in GENERATOR_KEYWORDS.items():
            if any(kw in mid_low for kw in kws):
                active_families_detected[fam] = active_families_detected.get(fam, 0) + 1

    # Merge with FN counts from production human review queue
    fn_counts: Dict[str, int] = fn_intel.get("generator_fn_counts") or {}
    priority_gaps: List[Dict[str, Any]] = []
    for fam in sorted(set(active_families_detected) | set(fn_counts) | {"OpenAI_GPT_Image", "Google_Gemini_Imagen"}):
        fn_n = int(fn_counts.get(fam, 0))
        hf_n = int(active_families_detected.get(fam, 0))
        covered_in_corpus = any(kw in corpus_text for kw in GENERATOR_KEYWORDS.get(fam, [fam.lower()]))
        gap_score = (fn_n * 35) + (0 if covered_in_corpus else 25) + min(hf_n * 8, 25)
        if gap_score >= 25:
            priority_gaps.append({
                "generator_family": fam,
                "production_fn_count": fn_n,
                "trending_hf_models": hf_n,
                "covered_in_corpus": covered_in_corpus,
                "gap_score": gap_score,
                "recommended_action": (
                    "URGENT_LORA_AND_DATASET_EXPANSION" if fn_n >= min_fn_trigger
                    else ("HARVEST_AND_BENCHMARK" if not covered_in_corpus else "MONITOR")
                ),
            })

    priority_gaps.sort(key=lambda x: x["gap_score"], reverse=True)
    total_fn = int(fn_intel.get("total_human_fn", 0))
    has_urgent = any(g["recommended_action"] == "URGENT_LORA_AND_DATASET_EXPANSION" for g in priority_gaps)
    has_uncovered_emerging = any(not g["covered_in_corpus"] and g["trending_hf_models"] > 0 for g in priority_gaps)
    should_dispatch = bool(has_urgent or (total_fn >= min_fn_trigger) or has_uncovered_emerging)

    return {
        "schema_version": "1.0_ai_generator_retrain_manifest",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "should_dispatch_retrain": should_dispatch,
        "trigger_reason": (
            f"production_fn_burst={total_fn}" if total_fn >= min_fn_trigger
            else ("emerging_uncovered_hf_generators" if has_uncovered_emerging else "scheduled_monitoring_only")
        ),
        "recommended_backend": "kaggle_t4_or_colab",
        "safety_gate": "MUST pass scripts/agentic_mlops_planner.py + locked-test AUC/ECE promotion gate",
        "recommended_training_recipes": [
            "Include C2PA-stripped & JPEG Q=65-90 recompressed copies of every AI generator class",
            "Add synthetic mobile screenshot augmentation (top/bottom dark UI bars, status bar, caption text overlay)",
            "Include identity-preserving I2I portraits (ChatGPT GPT-Image-1, Gemini Imagen, PuLID, InstantID) as hard fakes",
            "Balance warm studio brown/amber real portraits as hard negatives to prevent false positives",
            "Dual-backbone strategy: keep ViT face-swap branch + fine-tune modern AI-gen specialist (ConvNeXt/SigLIP/DINOv2 LoRA)",
        ],
        "priority_generator_gaps": priority_gaps,
        "candidate_hf_datasets": [d["id"] for d in hf_datasets[:8]],
        "latest_detection_papers_count": len(papers),
        "next_workflows": [
            ".github/workflows/crawl_training_corpus.yml",
            ".github/workflows/gpu_train_and_promote_general.yml",
        ],
    }


def write_outputs(
    output_dir: Path,
    hf_models: List[Dict[str, Any]],
    hf_datasets: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    fn_intel: Dict[str, Any],
    manifest: Dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    registry = {
        "updated_at_utc": manifest["generated_at_utc"],
        "trending_hf_generators": hf_models,
        "candidate_hf_datasets": hf_datasets,
        "latest_detection_papers": papers,
        "production_fn_intel": fn_intel,
    }
    (output_dir / "generator_threat_registry.json").write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "retrain_dispatch_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# 🛡️ Autonomous AI Image Generator Threat & Retrain Report",
        "",
        f"- **Updated (UTC):** `{manifest['generated_at_utc']}`",
        f"- **Should Dispatch Retrain:** **`{manifest['should_dispatch_retrain']}`** (`{manifest['trigger_reason']}`)",
        f"- **Production Human False Negatives Mined:** `{fn_intel.get('total_human_fn', 0)}`",
        f"- **Discovered HF Generators / Datasets / Papers:** `{len(hf_models)}` / `{len(hf_datasets)}` / `{len(papers)}`",
        "",
        "## 1. Priority Generator Coverage Gaps",
        "",
        "| Generator Family | Prod FN | HF Trending Models | In Corpus? | Gap Score | Action |",
        "|:---|:---:|:---:|:---:|:---:|:---|",
    ]
    for g in manifest["priority_generator_gaps"]:
        lines.append(
            f"| `{g['generator_family']}` | {g['production_fn_count']} | {g['trending_hf_models']} | "
            f"{'✅' if g['covered_in_corpus'] else '❌'} | **{g['gap_score']}** | `{g['recommended_action']}` |"
        )
    lines.extend(["", "## 2. Candidate Open Datasets (Auto-Ingestion)", ""])
    for d in hf_datasets[:8]:
        lines.append(f"- [`{d['id']}`]({d['url']}) — downloads: {d['downloads']}, updated: {d['last_modified']}")

    lines.extend(["", "## 3. Latest AI-Image Detection Papers (2025–2026)", ""])
    for p in papers[:8]:
        lines.append(f"- **[{p['source']}]** [{p['title']}]({p['url']}) ({p['year']})")

    lines.extend(["", "## 4. Recommended Retraining Recipes", ""])
    for r in manifest["recommended_training_recipes"]:
        lines.append(f"- {r}")

    lines.append("")
    (output_dir / "ai_generator_threat_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous AI Image Generator Threat Scout")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "report_colab" / "ai_threat_intel")
    p.add_argument("--db-path", type=Path, default=PROJECT_ROOT / "report_colab" / "deepfake_agent_memory.db")
    p.add_argument("--corpus-summary", type=Path, default=PROJECT_ROOT / "report_colab" / "corpus" / "corpus_summary.json")
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--min-fn-trigger", type=int, default=2)
    return p.parse_args()


def main() -> None:
    if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    print("=" * 72)
    print("🛰️  AUTONOMOUS AI IMAGE GENERATOR SCOUT & RETRAIN COORDINATOR")
    print("=" * 72)

    hf_models = discover_hf_generators(limit=args.limit)
    print(f"  [1/4] HF Trending Generators -> {len(hf_models)}")
    hf_datasets = discover_hf_datasets(limit=args.limit)
    print(f"  [2/4] HF Forensic Datasets   -> {len(hf_datasets)}")
    papers = discover_detection_papers(limit=args.limit)
    print(f"  [3/4] Detection Papers       -> {len(papers)}")
    fn_intel = mine_production_false_negatives(args.db_path)
    print(f"  [4/4] Production Human FNs   -> {fn_intel.get('total_human_fn', 0)}")

    manifest = build_retrain_plan(
        hf_models=hf_models,
        hf_datasets=hf_datasets,
        papers=papers,
        fn_intel=fn_intel,
        corpus_summary_path=args.corpus_summary,
        min_fn_trigger=args.min_fn_trigger,
    )
    write_outputs(args.output_dir, hf_models, hf_datasets, papers, fn_intel, manifest)
    print(f"✅ Retrain manifest: {args.output_dir / 'retrain_dispatch_manifest.json'}")
    print(f"✅ Threat report:    {args.output_dir / 'ai_generator_threat_report.md'}")
    print(f"🚦 should_dispatch_retrain = {manifest['should_dispatch_retrain']} ({manifest['trigger_reason']})")


if __name__ == "__main__":
    main()
