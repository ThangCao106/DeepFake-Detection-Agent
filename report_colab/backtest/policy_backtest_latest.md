# Walk-Forward Historical MLOps Policy Backtest

- **Provenance:** `HISTORICAL_WALK_FORWARD_POLICY_REPLAY`
- **Generated UTC:** `2026-12-25T06:47:42Z` | **SHA-256:** `f7121c4bead258e1`
- **Window:** `2026-09-14` → `2026-12-24`
- **Real Snapshots Replayed:** `252` (general=91, human=86, short_video=41, audio=34)
- **Unsafe Snapshots Detected:** `195` / `252` | **Pentest JSON Archive Observed:** `549`

## Policy Comparison Table (Causal Walk-Forward Replay)

| Policy | Unsafe Promos Allowed | Unsafe Promos Blocked | Safety Veto Rate | Valid Approved | GPU Dispatches | Redundant GPU Saved | Circuit Breaker Trips | Remediations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Static_CI_Baseline` | 163 | 32 | 16.4% | 2 | 87 | 0 | 0 | 0 |
| `Gate_Only_MLOps` | 0 | 195 | 100.0% | 2 | 250 | 0 | 0 | 0 |
| `Bounded_Agent_Harness` | 0 | 195 | 100.0% | 2 | 10 | 240 | 240 | 250 |

## Failure Modes Observed in Historical Snapshots

- `FALLBACK_WEIGHTS`: **53**
- `OPERATING_THRESHOLD_COLLAPSE`: **29**
- `SYNTHETIC_SMOKE_ONLY`: **73**
- `UNVERIFIED_COMMERCIAL_SUMMARY`: **90**
- `ZERO_AUC_OR_MISSING_FAKES`: **91**

## Notable Operating-Threshold Collapse Cases (`AUC` High vs `TPR` Collapsed)

- `2026-11-12` `short_video` (`short_video_benchmark_2026-11-12.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-13` `short_video` (`short_video_benchmark_2026-11-13.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-14` `short_video` (`short_video_benchmark_2026-11-14.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-15` `short_video` (`short_video_benchmark_2026-11-15.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
- `2026-11-16` `short_video` (`short_video_benchmark_2026-11-16.json`): `roc_auc=1.0`, `tpr=0.0`, `fake_positives=24`
