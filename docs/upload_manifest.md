# Repository upload manifest

The repository contains source, configuration, tests, task specifications, audit documents, the visible conversation transcript, and text validation logs/results. The following locally generated model checkpoints are excluded from normal Git because each file is larger than GitHub’s 100 MB per-file limit. Existing SHA-256 sidecars are included where available. The local files remain untouched.

| Local path | Bytes |
| --- | ---: |
| `output/cpu_probe/step_000001.pt` | 320,489,247 |
| `output/cpu_probe/step_000002.pt` | 320,489,247 |
| `output/gradient_probe/step_000001.pt` | 320,489,247 |
| `output/gradient_probe_v2/step_000001.pt` | 320,489,247 |
| `output/trainer_resume_cpu/checkpoints/train/sst_samtrack/resume_probe/SSTSAMTrack_ep0001.pth.tar` | 340,833,041 |
| `output/trainer_resume_cpu_b2/checkpoints/train/sst_samtrack/resume_probe/SSTSAMTrack_ep0001.pth.tar` | 340,833,041 |
| `output/trainer_resume_cpu_b2_grad/checkpoints/train/sst_samtrack/resume_probe/SSTSAMTrack_ep0001.pth.tar` | 340,833,041 |
| `output/trainer_resume_imec25_cpu/checkpoints/train/sst_samtrack/resume_probe/SSTSAMTrack_ep0001.pth.tar` | 340,833,041 |
| `output/trainer_resume_metadata_cpu/checkpoints/train/sst_samtrack/resume_probe/SSTSAMTrack_ep0001.pth.tar` | 340,837,073 |
| `output/trainer_resume_split_guard_cpu/checkpoints/train/sst_samtrack/resume_probe/SSTSAMTrack_ep0001.pth.tar` | 340,837,073 |
| `output/v02_four_search_cpu_probe/step_000001.pt` | 340,822,437 |
| `output/v02_official_head_probe/step_000001.pt` | 340,822,437 |

Excluded checkpoint count: 12.

The external `output/imec25_subset/airplane15` data symlink and its target are excluded. TensorBoard event files and generated pickle plots are excluded; text JSON, JSONL, TXT and LOG validation artifacts under `output/` are included. SAM2.1 pretrained weights and raw datasets are external to this workspace and are not bundled.

Conversation coverage: `docs/conversation_transcript.md` contains the locally available user and assistant visible messages through the repository upload request. It does not include tool output, hidden reasoning, environment metadata, or the response after that request.
