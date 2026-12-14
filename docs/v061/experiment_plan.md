# Controlled experiment matrix

| ID | Selector | Decoder | CSTP | Current state |
| --- | --- | --- | --- | --- |
| E0 | v0.6 Mode C | legacy 2 | original | Historical training and official validation belong to v0.6 only. |
| E1 | v0.6 descriptor with unified Top-12 | legacy 2 | original | NOT IMPLEMENTED; optional diagnostic control. |
| E2 | CSSTrack Top-12 | legacy 2 | original | GPU single-step PASS. |
| E3 | CSSTrack Top-12 | old-input 6 | original | GPU single-step PASS. |
| E4 | CSSTrack Top-12 | full-memory uniform 6 | original | GPU single-step PASS. |
| E5 | CSSTrack Top-12 | full-memory progressive 6, no aggregation | original | GPU single-step PASS. |
| E6 | CSSTrack Top-12 | full-memory progressive 6 and aggregation | original | GPU gates, 100-step overfit, Pilot/resume and online diagnostic PASS; formal 30-epoch result NOT RUN. |
| CSTP-2 | Same as E6 | Same as E6 | enhanced 1+1 | GPU single-step and parity PASS; independent training NOT RUN. |
| CSTP-3/4 | Same as E6 | Same as E6 | enhanced 2+1 / 2+2 | Configured; GPU training NOT RUN. |

An independent training run is needed for every performance comparison. Official HOT2023 validation is reserved for final online testing, not repeated hyperparameter choice.
