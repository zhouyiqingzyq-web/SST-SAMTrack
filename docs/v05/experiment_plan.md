# v0.5 HOT2023 experiment plan and execution record

Protocol: official `training` in all three domains for optimization; official `validation` for independent online testing only. No internal validation subset or training-time validation loader. All formal comparisons require the same data protocol, 1 template + 4 Search, 128/256 crop sizes, 10000 sampled items/epoch, Batch 4, 30 epochs, AdamW at 1e-4, and the inherited Center Head/evaluator. The official validation set cannot be used to tune the model or choose an unregistered best epoch. Primary result is predefined as epoch 30; epochs 10 and 20 are checkpoints for trajectory reporting.

| Experiment | Purpose | Current status |
| --- | --- | --- |
| E0 v0.4 SCFA full-training control | Fair architecture baseline | NOT RUN; full-training config and manifest checked |
| E1 real frame IDs / sorted sparse slots | Isolate temporal contract | NOT RUN as a 30-epoch independent training |
| E3a concat residual, E3b local refine | P1 fusion effect | One-step switch PASS; formal runs NOT RUN |
| E4a/E4b group temporal and query budget | P2 effect | E4a combined implementation GPU PASS; independent budget controls NOT RUN |
| E5 template conditioning | Target identity effect | GPU PASS in combined branch; isolated run NOT RUN |
| E6 template/Search spectral matching | P3 effect | GPU PASS; E6 combined full-training **RUNNING** as `v05_hot2023_full_sstd_match_b4` |
| E6-L match auxiliary loss | Separate supervision effect | NOT RUN; default loss weight zero |
| E7a direct SAM late fusion | P4 effect | One-step GPU PASS; formal run NOT RUN |
| E7b/c/d backbone adaptation | P4 deeper adaptation | NOT RUN |
| E8a domain normalization, E8b GT-center | P4/P5 effects | GT-center one-step GPU PASS; formal runs NOT RUN |
| E9 final registered combination | Final model | NOT RUN |

After the running E6 training produces a verified checkpoint, evaluate epoch 10, 20 and 30 on all 87 validation sequences and preserve every prediction and per-domain curve. Train E0 independently before claiming v0.5 improves over v0.4. Pilot and fixed-sample overfit diagnose execution only; they are not architecture comparisons.
