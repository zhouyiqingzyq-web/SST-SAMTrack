"""Full-model alpha=0 regression against the SCFA-disabled topology."""
import argparse
import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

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
    if not torch.cuda.is_available():
        raise RuntimeError("full-model SCFA identity check requires CUDA")
    cfg = deepcopy(base_cfg)
    update_config_from_file(str(args.config), cfg)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    enabled_config = model_config_from_checkpoint(saved)
    if not enabled_config.scfa_enabled:
        raise ValueError("checkpoint must contain SCFA")
    enabled = SSTSAMTrackV04(enabled_config, cfg, initialize_pretrained=False)
    enabled.load_state_dict(saved["net"], strict=True)
    disabled = SSTSAMTrackV04(replace(enabled_config, scfa_enabled=False), cfg,
                              initialize_pretrained=False)
    disabled.load_state_dict({key: value for key, value in saved["net"].items()
                              if not key.startswith("scfa.")}, strict=True)
    del saved
    enabled.cuda().eval()
    disabled.cuda().eval()
    generator = torch.Generator().manual_seed(904)
    template = torch.rand((1, 25, 128, 128), generator=generator, device="cpu").cuda()
    searches = torch.rand((1, 4, 25, 256, 256), generator=generator, device="cpu").cuda()
    mask = torch.ones((1, 25), dtype=torch.bool, device="cuda")
    domain = torch.tensor([2], device="cuda")
    calls = {"sam_prior": 0, "scfa": 0, "vit_blocks": [0] * len(enabled.spectral_vit.blocks)}
    def count_named(name):
        def observe(_module, _inputs, _output):
            calls[name] += 1
        return observe
    hooks = [enabled.sam_prior.register_forward_hook(count_named("sam_prior")),
             enabled.scfa.register_forward_hook(count_named("scfa"))]
    for index, block in enumerate(enabled.spectral_vit.blocks):
        def count_block(_module, _inputs, _output, index=index):
            calls["vit_blocks"][index] += 1
        hooks.append(block.register_forward_hook(count_block))
    with torch.no_grad():
        active_output = enabled(template, searches, band_mask=mask, domain=domain)
        for hook in hooks:
            hook.remove()
        enabled.scfa.alpha.zero_()
        z_a, _ = enabled.encode_template(template, band_mask=mask, domain=domain)
        z_b, _ = disabled.encode_template(template, band_mask=mask, domain=domain)
        fused_a, spec_a, _ = enabled._pair_features(z_a, searches, mask, domain)
        fused_b, spec_b, _ = disabled._pair_features(z_b, searches, mask, domain)
        output_a = enabled(template, searches, band_mask=mask, domain=domain)
        output_b = disabled(template, searches, band_mask=mask, domain=domain)
    errors = {
        "pre_temporal_fused": float((fused_a - fused_b).abs().max()),
        "spectral_context": float((spec_a - spec_b).abs().max()),
    }
    for index, (item_a, item_b) in enumerate(zip(output_a, output_b)):
        for key in item_a:
            errors[f"search_{index}_{key}"] = float((item_a[key] - item_b[key]).abs().max())
    active_difference = max(float((active[key] - zero[key]).abs().max())
                            for active, zero in zip(active_output, output_a)
                            for key in active)
    tolerance = 1e-5
    if any(value > tolerance for value in errors.values()):
        raise AssertionError(f"SCFA alpha=0 changed output: {errors}")
    if calls != {"sam_prior": 2, "scfa": 2,
                 "vit_blocks": [1] * len(enabled.spectral_vit.blocks)}:
        raise AssertionError(f"shared encoder call counts differ: {calls}")
    print(json.dumps({"status": "PASS", "tolerance": tolerance,
                      "max_error": max(errors.values()), "errors": errors,
                      "active_vs_zero_max_difference": active_difference,
                      "forward_call_counts": calls,
                      "gpu": torch.cuda.get_device_name(), "python": sys.executable}))


if __name__ == "__main__":
    main()
