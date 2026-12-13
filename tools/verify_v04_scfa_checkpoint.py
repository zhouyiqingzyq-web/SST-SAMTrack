"""Strict old-v0.4 and new-SCFA state reconstruction without writing weights."""
import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from sst_samtrack_v04.config import model_config_from_checkpoint
from sst_samtrack_v04.model import SSTSAMTrackV04


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = deepcopy(base_cfg)
    update_config_from_file(str(args.config), cfg)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    old_config = model_config_from_checkpoint(saved)
    if old_config.scfa_enabled:
        raise ValueError("historical checkpoint unexpectedly enables SCFA")
    old = SSTSAMTrackV04(old_config, cfg, initialize_pretrained=False)
    old.load_state_dict(saved["net"], strict=True)
    if any(name.startswith("scfa.") for name in old.state_dict()):
        raise AssertionError("SCFA-disabled model has extra state keys")
    del old, saved

    new_config = replace(old_config, scfa_enabled=True)
    new = SSTSAMTrackV04(new_config, cfg, initialize_pretrained=False)
    new_state = new.state_dict()
    if not any(name.startswith("scfa.") for name in new_state):
        raise AssertionError("SCFA-enabled state has no SCFA parameters")
    # The real Trainer writes this dataclass into checkpoint metadata. Rebuild
    # the same structure used by its reader and require a strict state load.
    reconstructed = model_config_from_checkpoint({
        "net_type": "SSTSAMTrackV04",
        "net": new_state,
        "sst_samtrack": {"model_config": vars(new_config)},
    })
    if reconstructed != new_config:
        raise AssertionError("SCFA configuration changed during reconstruction")
    restored = SSTSAMTrackV04(reconstructed, cfg, initialize_pretrained=False)
    restored.load_state_dict(new_state, strict=True)
    if not torch.equal(restored.scfa.q.weight, new.scfa.q.weight):
        raise AssertionError("SCFA tensors changed during strict reconstruction")
    print(json.dumps({"status": "PASS", "python": sys.executable,
                      "old_checkpoint": str(args.checkpoint.resolve()),
                      "old_strict": True, "new_strict": True,
                      "new_scfa_parameters": sum(p.numel() for p in new.scfa.parameters())}))


if __name__ == "__main__":
    main()
