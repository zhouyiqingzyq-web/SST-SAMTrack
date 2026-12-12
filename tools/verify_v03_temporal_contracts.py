"""Deterministic SCTM-Query batch isolation and slot-equivalence checks."""
import json
from pathlib import Path

import torch

from sst_samtrack.temporal import MemoryEntry, HistoryState
from sst_samtrack_v03.query_temporal import QueryTemporal


def main():
    torch.manual_seed(319)
    module = QueryTemporal(context_drop=.1).eval()
    batch, slots, pixels = 2, 4, 16
    dense = torch.randn(batch, slots, pixels, 512, requires_grad=True)
    spectral = torch.randn(batch, slots, pixels, 128, requires_grad=True)
    anchor = MemoryEntry(torch.randn(batch,4,512), torch.randn(batch,4,128),
                         torch.zeros(batch,4), torch.full((batch,),-1,dtype=torch.long),
                         torch.ones(batch,dtype=torch.bool))
    out, _ = module.joint(dense,spectral,anchor)
    perm = torch.tensor([2,0,3,1])
    permuted, _ = module.joint(dense[:,perm],spectral[:,perm],anchor)
    permutation_error = float((out[:,perm]-permuted).abs().max())
    changed = dense.detach().clone(); changed[0] += 7
    isolated, _ = module.joint(changed,spectral.detach(),anchor)
    isolation_error = float((out[1]-isolated[1]).abs().max())
    out[0,0].sum().backward()
    other_slot_gradient = float(dense.grad[0,1].abs().sum())
    other_sample_gradient = float(dense.grad[1].abs().sum())
    one, _ = module.joint(dense.detach()[:,:1],spectral.detach()[:,:1],anchor)
    two, _ = module.joint(dense.detach()[:,:2],spectral.detach()[:,:2],anchor)
    if not (torch.isfinite(one).all() and torch.isfinite(two).all() and torch.isfinite(out).all()):
        raise RuntimeError("nonfinite output for variable Search count")
    if permutation_error > 1e-6 or isolation_error != 0 or other_slot_gradient <= 0 or other_sample_gradient != 0:
        raise RuntimeError("SCTM-Query set/isolated-sample contract failed")
    report={"status":"PASS","device":"cpu","permutation_max_abs":permutation_error,
            "sample_isolation_max_abs":isolation_error,
            "other_slot_gradient_l1":other_slot_gradient,
            "other_sample_gradient_l1":other_sample_gradient,
            "slot_counts_tested":[1,2,4]}
    target=Path("output/v03_temporal_contracts.json")
    target.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
