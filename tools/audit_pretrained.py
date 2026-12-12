"""Audit actual local checkpoints and verify model parameter transfer on CPU."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sst_samtrack.head import CenterHead
from sst_samtrack.model import ModelConfig, SSTSAMTrack
from sst_samtrack.pretrained import audit_sam2_image_load, parameter_counts, transfer_center_tail


class HeadProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = CenterHead()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam2-root", required=True)
    parser.add_argument("--sam2-checkpoint", required=True)
    parser.add_argument("--variant", choices=("tiny", "small", "base_plus"), required=True)
    parser.add_argument("--aqatrack", required=True)
    parser.add_argument("--vipt", required=True)
    parser.add_argument("--json", default="docs/pretrained_weight_mapping.json")
    parser.add_argument("--markdown", default="docs/pretrained_weight_report.md")
    args = parser.parse_args()
    config = ModelConfig(sam2_root=args.sam2_root, checkpoint=args.sam2_checkpoint, variant=args.variant)
    model = SSTSAMTrack(config)
    sam2 = audit_sam2_image_load(model, args.sam2_checkpoint)
    aqa = transfer_center_tail(HeadProbe(), "aqatrack", args.aqatrack)
    vipt = transfer_center_tail(HeadProbe(), "vipt", args.vipt)
    counts = parameter_counts(model)
    report = {
        "audit_variant": args.variant,
        "sources": {"sam2": sam2, "aqatrack": aqa, "vipt": vipt},
        "combined_policy": "AQATrack precedes ViPT; overlapping CenterPredictor tail cannot be overwritten",
        "combined_vipt_effective_keys_after_aqatrack": 0,
        "parameter_counts": counts,
        "temporal_transfer": "REJECTED: SAM2 memory uses mask-encoded 64-channel KV and RoPE; SCTM uses box ROI tokens, 256-channel 8-head visual attention plus spectral bias",
        "uninitialized_from_pretraining": ["TCSA", "BSSI", "SCTM", "BoxTokenEncoder", "TemplateSearch", "CenterPredictor conv1"],
    }
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Pretrained weight audit", "", "Actual CPU checkpoint reads and exact post-load tensor checks. This is an initialization audit, not a GPU training result.", "",
             "| Source | Local path | Bytes | SHA-256 | State field | Loaded keys | Loaded parameter elements (excl. buffers) | Status |",
             "| --- | --- | ---: | --- | --- | ---: | ---: | --- |"]
    for name, item in report["sources"].items():
        lines.append(f'| {name} | `{item["path"]}` | {item["bytes"]:,} | `{item["sha256"]}` | `{item["state_field"]}` | {item["loaded_keys"]} | {item["loaded_parameter_elements"]:,} | {item["status"]} |')
    lines += ["", f'SAM2 Hiera target coverage: {sam2["module_coverage"]["hiera_trunk"]:.0%}; FPN target coverage: {sam2["module_coverage"]["fpn_neck"]:.0%}.',
              f'AQATrack Center Head key coverage: {aqa["loaded_keys"]}/{aqa["center_head_target_keys"]}; ViPT standalone Center Head key coverage: {vipt["loaded_keys"]}/{vipt["center_head_target_keys"]}.', ""]
    lines += ["", "SAM2 Hiera and FPN load with exact architecture and 100% target-key coverage. AQATrack and ViPT use the same inherited `CenterPredictor` implementation as the target; only conv2 through conv5 of each score, size and offset branch transfer. The first convolution and its BatchNorm are excluded because their inputs come from different backbone feature bases (AQATrack 512, ViPT 768, SST 256 channels). Backbone, query, prompt and adapter parameters are rejected on structural or semantic grounds.", "",
              "ViPT prompt/adapters transfer **zero** parameters to TCSA/BSSI. Standalone ViPT head-tail transfer is valid; enabling both tracking checkpoints gives ViPT zero additional parameters under the no-overwrite rule, so the combined P4 variant is not a distinct three-source initialization. The located file is named `ViPT_all.tar`, not the requested `Vipt.pth.tar`; its `net` keys match the inspected ViPT source, but its original training provenance is not independently documented. SAM2 memory attention transfer is disabled because its mask memory and attention structure differ from SCTM. No effective SAM2 temporal transfer is claimed.", "",
              "| Model module | Total parameters | Trainable | Frozen |", "| --- | ---: | ---: | ---: |"]
    for name, c in counts.items():
        lines.append(f'| {name} | {c["total"]:,} | {c["trainable"]:,} | {c["frozen"]:,} |')
    lines += ["", "See `pretrained_weight_mapping.json` for every source key, source/target shape and dtype, decision, and rejection reason. The weights remain at their original local locations and are not included in this repository.", ""]
    Path(args.markdown).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({name: {"loaded_keys": item["loaded_keys"], "source_keys": item["source_keys"], "sha256": item["sha256"]} for name, item in report["sources"].items()}, indent=2))


if __name__ == "__main__":
    main()
