# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2026-12-28T04:18:38Z` | **SHA-256:** `677d097d837500ff`
- **Window:** `2026-09-14` → `2026-12-27`
- **Real Snapshots Replayed:** `264` (general=94, human=89, short_video=44, audio=37)
- **Unsafe Snapshots Detected:** `207` / `264` | **Pentest JSON Archive Observed:** `571`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 172 | 35 | 16.9% | 2 | 90 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 207 | 100.0% | 2 | 262 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 207 | 100.0% | 2 | 10 | 252 | 252 | 262 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **56**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **79**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **93**
- `ZERO_AUC_OR_MISSING_FAKES`: **94**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
