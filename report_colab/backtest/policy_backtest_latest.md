# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2027-01-01T12:19:19Z` | **SHA-256:** `115bc2b349f68d9f`
- **Window:** `2026-09-14` → `2027-01-01`
- **Real Snapshots Replayed:** `281` (general=98, human=94, short_video=48, audio=41)
- **Unsafe Snapshots Detected:** `224` / `281` | **Pentest JSON Archive Observed:** `605`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 184 | 40 | 17.9% | 2 | 95 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 224 | 100.0% | 2 | 279 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 224 | 100.0% | 2 | 10 | 269 | 269 | 279 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **61**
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
