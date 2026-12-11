import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sst_samtrack.config import load_config
from sst_samtrack import SSTSAMTrack


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); args = p.parse_args()
    cfg, _, _ = load_config(args.config)
    model = SSTSAMTrack(cfg)
    print(json.dumps(dict(sam2_file=model.backbone.sam2_file, load_report=model.backbone.load_report), indent=2))


if __name__ == "__main__": main()
