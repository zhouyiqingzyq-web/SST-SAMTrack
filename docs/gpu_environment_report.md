# GPU execution environment audit — 2026-12-11

The user's remote terminal reports four working RTX 4090s. Codex observations now confirm that the earlier `nvidia-smi` failure was caused by its **ordinary execution sandbox**, not by a broken server driver. Approved execution outside the sandbox sees the host devices and runs CUDA successfully. Hostname alone was insufficient to distinguish these environments.

| Check | Ordinary Codex execution | Approved execution outside sandbox |
| --- | --- | --- |
| Identity and cwd | `4090server2`, `zhouyiqing` (uid/gid 1018), `/data/zhouyiqing/tmp/SST-SAMTrack` | Same |
| `/dev/nvidia*` | Absent | `/dev/nvidia0`–`3`, `nvidiactl`, `nvidia-uvm` and related nodes present |
| `nvidia-smi -L` | Cannot communicate with NVIDIA driver | Four NVIDIA GeForce RTX 4090 devices listed |
| Mount namespace | `mnt:[4026533850]` | `mnt:[4026531841]` |
| PID namespace | `pid:[4026533852]` | `pid:[4026531836]` |
| User namespace | `user:[4026533321]` | `user:[4026531837]` |
| Cgroup | `0::/user.slice/user-1018.slice/session-8.scope` | Same displayed path |
| `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES` | Both unset | Both unset before explicit GPU selection |
| Default `which python`; `which nvidia-smi` | `/data/zhouyiqing/anaconda3/bin/python`; `/usr/bin/nvidia-smi` | Same default paths; required SST interpreter invoked by absolute path |

At the initial approved check, GPU 2 had 24,564 MiB total, 2,379 MiB used and 21,702 MiB free; existing PID 1217502 occupied 2,354 MiB. GPUs 0/3 were heavily occupied. No other process was terminated or modified.

Approved CUDA proof on physical GPU 2:

```bash
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python - <<'PY'
import os, sys, torch
print(sys.executable, torch.__version__, torch.version.cuda)
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
a=torch.randn(512,512,device='cuda:0',requires_grad=True)
b=torch.randn(512,512,device='cuda:0',requires_grad=True)
loss=(a@b).square().mean(); loss.backward(); torch.cuda.synchronize()
print(float(loss), bool(torch.isfinite(a.grad).all()), bool(torch.isfinite(b.grad).all()))
PY
```

Actual result: `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`, Python 3.9.0, PyTorch `2.7.0+cu126`, CUDA runtime 12.6, `torch.cuda.is_available() == True`, one logical device named RTX 4090; matrix forward/backward and finite gradients **PASS**. Logical `cuda:0` maps to physical GPU 2 under `CUDA_VISIBLE_DEVICES=2`. PyTorch reported 22,345,875,456 free of 25,250,627,584 total bytes at that instant, and peak allocated 23,069,184 bytes for the proof. Server IP `10.68.198.99` was supplied by the user; the inspected process did not independently establish an IP-to-host mapping.

Ordinary sandbox GPU commands will still fail. Run future GPU work with the same approved execution mode or in the real remote terminal; do not infer host driver failure from a sandbox-only result.
