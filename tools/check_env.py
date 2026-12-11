import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import torch


def main():
    modules = {x: (importlib.util.find_spec(x).origin if importlib.util.find_spec(x) else None)
               for x in ("torch", "torchvision", "sam2", "yaml", "cv2", "iopath")}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        gpu_info = dict(code=gpu.returncode, stdout=gpu.stdout.strip(), stderr=gpu.stderr.strip())
    except Exception as exc:
        gpu_info = dict(error=repr(exc))
    print(json.dumps(dict(python=sys.version, torch=torch.__version__, cuda_build=torch.version.cuda,
                          cuda_available=torch.cuda.is_available(), device_count=torch.cuda.device_count(),
                          modules=modules, nvidia_smi=gpu_info), indent=2))


if __name__ == "__main__": main()
