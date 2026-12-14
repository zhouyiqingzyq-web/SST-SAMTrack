# Parameters and memory

Counts after inherited optimizer freeze grouping in `SSTtrack_newenv`:

| Candidate | All parameters | Trainable / optimizer parameters | Real GPU peak allocated |
| --- | ---: | ---: | ---: |
| E6 original CSTP | 147,413,615 | 25,889,839 | B1 3544 MiB; B2 6491 MiB; B4 12312 MiB |
| E6 enhanced CSTP 1+1 | 147,271,791 | 25,748,015 | B1 3554 MiB; B4 12345 MiB |

Counts are logged in `output/v061_validation/parameter_counts.log`; single-step GPU peaks are from the corresponding `V061_REAL_RESULT` lines. Pilot epoch 1 reported about 3.7 samples/s in the inherited Trainer, including its sampled data timing. FLOPs/MACs, peak reserved memory, synchronized stage timing and end-to-end official-validation FPS are NOT RUN.

The three training-video online diagnostic processed 363 post-initial frames in 36.00 s total (about 10.08 frames/s). Its timer starts after `initialize`, includes frame loading and `track`, excludes initial model construction, and performs a final `torch.cuda.synchronize()`. `track` also reads a scalar score each frame, which synchronizes that frame. There was no separate warmup. This is a diagnostic throughput figure, not an official-validation FPS benchmark.
