# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2026-12-29T12:07:51Z` | **SHA-256:** `46a2a35aafea6efc`
- **Window:** `2026-09-14` → `2026-12-29`
- **Real Snapshots Replayed:** `271` (general=95, human=91, short_video=46, audio=39)
- **Unsafe Snapshots Detected:** `214` / `271` | **Pentest JSON Archive Observed:** `581`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 177 | 37 | 17.3% | 2 | 92 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 214 | 100.0% | 2 | 269 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 214 | 100.0% | 2 | 10 | 259 | 259 | 269 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **58**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **83**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **94**
- `ZERO_AUC_OR_MISSING_FAKES`: **95**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
