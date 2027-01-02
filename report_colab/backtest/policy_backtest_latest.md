# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2027-01-02T04:25:37Z` | **SHA-256:** `f745fceef7ddb1a6`
- **Window:** `2026-09-14` → `2027-01-01`
- **Real Snapshots Replayed:** `284` (general=99, human=94, short_video=49, audio=42)
- **Unsafe Snapshots Detected:** `227` / `284` | **Pentest JSON Archive Observed:** `611`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 187 | 40 | 17.6% | 2 | 95 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 227 | 100.0% | 2 | 282 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 227 | 100.0% | 2 | 10 | 272 | 272 | 282 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **61**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **89**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **98**
- `ZERO_AUC_OR_MISSING_FAKES`: **99**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
