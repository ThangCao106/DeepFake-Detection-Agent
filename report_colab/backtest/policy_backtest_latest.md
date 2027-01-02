# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2027-01-02T18:45:19Z` | **SHA-256:** `e1e3ee3707668436`
- **Window:** `2026-09-14` → `2027-01-02`
- **Real Snapshots Replayed:** `288` (general=100, human=95, short_video=50, audio=43)
- **Unsafe Snapshots Detected:** `231` / `288` | **Pentest JSON Archive Observed:** `615`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 190 | 41 | 17.8% | 2 | 96 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 231 | 100.0% | 2 | 286 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 231 | 100.0% | 2 | 10 | 276 | 276 | 286 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **62**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **91**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **99**
- `ZERO_AUC_OR_MISSING_FAKES`: **100**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
