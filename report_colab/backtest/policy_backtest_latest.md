# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2027-01-01T07:31:20Z` | **SHA-256:** `0f6630ddd1af3c10`
- **Window:** `2026-09-14` → `2026-12-31`
- **Real Snapshots Replayed:** `280` (general=98, human=93, short_video=48, audio=41)
- **Unsafe Snapshots Detected:** `223` / `280` | **Pentest JSON Archive Observed:** `605`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 184 | 39 | 17.5% | 2 | 94 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 223 | 100.0% | 2 | 278 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 223 | 100.0% | 2 | 10 | 268 | 268 | 278 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **60**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **87**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **97**
- `ZERO_AUC_OR_MISSING_FAKES`: **98**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
