# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2026-12-31T07:06:03Z` | **SHA-256:** `869062af17c789b7`
- **Window:** `2026-09-14` → `2026-12-30`
- **Real Snapshots Replayed:** `276` (general=97, human=92, short_video=47, audio=40)
- **Unsafe Snapshots Detected:** `219` / `276` | **Pentest JSON Archive Observed:** `597`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 181 | 38 | 17.3% | 2 | 93 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 219 | 100.0% | 2 | 274 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 219 | 100.0% | 2 | 10 | 264 | 264 | 274 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **59**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **85**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **96**
- `ZERO_AUC_OR_MISSING_FAKES`: **97**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
