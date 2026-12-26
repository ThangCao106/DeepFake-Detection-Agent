# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2026-12-26T17:52:26Z` | **SHA-256:** `2761a45166143a0d`
- **Window:** `2026-09-14` → `2026-12-26`
- **Real Snapshots Replayed:** `260` (general=93, human=88, short_video=43, audio=36)
- **Unsafe Snapshots Detected:** `203` / `260` | **Pentest JSON Archive Observed:** `559`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 169 | 34 | 16.8% | 2 | 89 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 203 | 100.0% | 2 | 258 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 203 | 100.0% | 2 | 10 | 248 | 248 | 258 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **55**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **77**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **92**
- `ZERO_AUC_OR_MISSING_FAKES`: **93**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
