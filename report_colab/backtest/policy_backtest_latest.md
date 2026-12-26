# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2026-12-26T04:09:12Z` | **SHA-256:** `00d382421e185e27`
- **Window:** `2026-09-14` → `2026-12-25`
- **Real Snapshots Replayed:** `256` (general=92, human=87, short_video=42, audio=35)
- **Unsafe Snapshots Detected:** `199` / `256` | **Pentest JSON Archive Observed:** `555`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 166 | 33 | 16.6% | 2 | 88 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 199 | 100.0% | 2 | 254 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 199 | 100.0% | 2 | 10 | 244 | 244 | 254 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **54**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **75**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **91**
- `ZERO_AUC_OR_MISSING_FAKES`: **92**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
