# v0.3 parameter ownership and gradient audit

For the implemented V6 G=2 Tiny configuration (`v03_v6_g2_smoke.yaml`), construction under `SSTtrack_newenv` counted:

| Module | Parameters | Trainable |
| --- | ---: | ---: |
| AQATrack HiViT | 65,953,152 | 0 |
| Original Center Head | 4,704,645 | 4,704,645 |
| TCSA including native Conv3d and smooth group centers | 130,192 | 130,192 |
| BSSI prompts | 98,244 | 98,244 |
| Group fusion | 132,610 | 132,610 |
| SAM2.1 Tiny Hiera/FPN | 27,219,136 | 0 |
| SAM tracking-query injection | 100,033 | 100,033 |
| Query encoder and SCTM | 2,745,227 | 2,744,707 |
| **Total** | **101,083,239** | **7,910,431** |

The unused 520-value optional time-bias embedding in the inherited SCTM is frozen because v0.3 defaults to no frame-id time bias. The inherited optimizer builder checks that every trainable parameter appears in exactly one group. Its `hivit.backbone` parameters are frozen; all trainable adaptation/Head parameters use the main LR. Frozen HiViT and SAM are kept in eval state; autograd remains enabled through them so preceding TCSA and inserted prompts can learn.

Real IMEC16 GPU 1 G=2, B=1, T=4 one-step evidence: `output/v03_v6_g2_gradient_gate/report.json`. Finite gradient norm sums were TCSA `0.149717`, BSSI `0.493856`, SAM injection `0.037271`, SCTM-Query `0.060335`, Head `10.557700`. Each probed module's parameter changed after AdamW; frozen HiViT and SAM probe tensors did not. Peak allocated CUDA memory was `3,885,310,464` bytes. This is an update and gradient check, not a claim of convergence or generalization.

After the group-center revision, a separate real IMEC16 GPU gate passed at `output/v03_v6_g2_diverse_center_gradient_gate/report.json`: `group_center_logits` gradient norm `0.0490082`, `center_shift.weight` `0.0306864`, TCSA `0.2143674`, BSSI `0.1770133`, SAM injection `0.0067469`, SCTM `0.0337263`, Head `9.2477813`. The frozen HiViT and SAM probes remained unchanged; CUDA peak allocated memory was `3,785,752,064` bytes.

Disabled ablation paths are no longer instantiated as trainable TCSA branches. V2 constructs neither the native Conv3d nor SAM input projection; V3/V5 construct the native path but omit SAM projection; V4/V6 construct both. Construction counts in the same environment were V2 `70,689,298` total / `4,736,146` trainable, V3 `71,018,456` / `5,065,304`, V5 `73,763,683` / `7,810,011`, and V6 `101,083,239` / `7,910,431`. One real four-Search original-Trainer GPU update passed for V2, V3 and V5 in their isolated `output/v03_v{2,3,5}_gpu_smoke` directories. These steps verify interface and finite loss; they do not establish ablation accuracy.
