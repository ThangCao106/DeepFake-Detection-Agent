# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2026-12-29T20:23:21Z` | **SHA-256:** `6386b53fe7d2d71a`
- **Window:** `2026-09-14` → `2026-12-29`
- **Real Snapshots Replayed:** `272` (general=96, human=91, short_video=46, audio=39)
- **Unsafe Snapshots Detected:** `215` / `272` | **Pentest JSON Archive Observed:** `583`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 178 | 37 | 17.2% | 2 | 92 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 215 | 100.0% | 2 | 270 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 215 | 100.0% | 2 | 10 | 260 | 260 | 270 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **58**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **83**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **95**
- `ZERO_AUC_OR_MISSING_FAKES`: **96**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
