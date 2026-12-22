# Preregistered independent experiment matrix

All rows use HOT2023 official training 109 sequences, no internal validation, seed 42, Batch 4, 30 epochs, 10,000 sampled items/epoch, 1 Template + 4 ordered Search, equal domain sampling, AdamW LR `1e-4`, weight decay `1e-4`, grad clip `0.1`, LR drop epoch 24, 128/256 crops, and the same audited AQATrack/ViPT/SAM2 initialization unless the row states otherwise. Save each epoch; report epoch 30 as the predeclared final checkpoint. Official validation per-epoch monitors, if run, are exploratory only. R0a is now running on GPU 2; other long comparisons have not been launched.

| Row | Single variable against | Configuration | Stage |
|---|---|---|---|
| R0a | historical v0.5.1 E0 architecture, new full data | `v052_r0a_hot2023_full_b4` | formal RUNNING on GPU 2; checkpoints 1–5 present, epoch 5 SHA verified |
| R0b | R0a, recurrent temporal | `v052_r0b_hot2023_full_b4` | construct PASS; formal NOT RUN |
| R1a | R0a, GT-center training regression | `v052_r1a_hot2023_full_b4` | construct PASS; formal NOT RUN |
| R1b | R0a, positive-cell size/offset weight 0.1 | `v052_r1b_hot2023_full_b4` | GPU B1/B4 smoke and 100-step fixed-sample optimization PASS; formal NOT RUN |
| R2a | R0a, fixed Search factor 6 | `v052_r2a_hot2023_full_b4` | GPU B1 smoke PASS; formal NOT RUN |
| R2b | R0a, paired local and independent wide context | `v052_r2b_hot2023_full_b4` | CPU geometry, real B1 update and two-frame online smoke PASS; B2/B4 and formal NOT RUN |
| R3a | R0a, dense-part spectral matcher | `v052_r3a_hot2023_full_b4` | construct PASS; formal NOT RUN |
| R3b | R3a, matching loss | `v052_r3b_hot2023_full_b4` | GPU B1 smoke PASS; formal NOT RUN |
| R4–R7 | independently compare state, SAM, grouping, integration | no runnable v0.5.2 config | NOT IMPLEMENTED |

R2a changes the visible crop and thus input distribution, so its single sample loss cannot be compared with another row as a performance metric. Formal structural comparisons require matched full runs; no official validation winner has been selected. Candidate integration R7 waits for independent evidence. If official validation guides later revisions, those results are exploratory and require a fresh independent benchmark for unbiased generalization claims.
