# Controlled comparison plan

The new `implicit_slot` configuration is a separate fresh training run. It must use the same HOT2023 training manifest, 1 Template + 4 Search, crop sizes, optimizer and budget as the legacy v0.4 run. Its new TCSA condition and SCTM queries are random at initialization; an old checkpoint cannot be called a strict resume of this topology.

| Model | TCSA | SCTM | Status |
| --- | --- | --- | --- |
| Legacy v0.4 | Box statistics | ROI Anchor and joint bidirectional context | RUNNING, separate experiment |
| Revised v0.4 | Learned spatial attention over masked native windows | Learned visual/spectral queries and slot-prefix context | GPU gates PASS; separate Batch 2 formal training RUNNING |

Use the training-internal held-out split for architecture selection. Official HOT2023 validation is already being evaluated per epoch for the legacy run by earlier user request; those repeated observations must be disclosed when reporting a final selection. No comparison or performance claim is made for the new topology until it has its own checkpoint and evaluation.
