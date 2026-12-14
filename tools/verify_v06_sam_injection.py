"""Prove P3 stage-2 SAM injection reaches later frozen Hiera blocks and FPN."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from sst_samtrack_v03.sam_prior import SAMSpatialPrior
from sst_samtrack_v06.bssa import StagedSAM


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(11)
    prior = SAMSpatialPrior('/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2', 'tiny',
                            'pretrained_models/sam2.1_hiera_tiny.pt').cuda().eval()
    staged = StagedSAM(prior)
    image = torch.rand(1,3,256,256,device='cuda')
    with torch.no_grad():
        x0, out0 = staged.prepare(image)
        x0, out0 = staged.run(x0, out0, 0, 3)
        x0, out0 = staged.run(x0, out0, 3, 10)
        x0, out0 = staged.run(x0, out0, 10, 12)
        baseline = staged.finish(out0)
    x1, out1 = staged.prepare(image)
    x1, out1 = staged.run(x1, out1, 0, 3)
    delta = torch.full_like(x1, .01, requires_grad=True)
    x1, out1 = staged.replace_last(x1 + delta, out1)
    x1, out1 = staged.run(x1, out1, 3, 10)
    x1, out1 = staged.run(x1, out1, 10, 12)
    injected = staged.finish(out1)
    difference = float((injected-baseline).abs().max())
    injected.square().mean().backward()
    gradient = float(delta.grad.abs().sum())
    if difference <= 0 or gradient <= 0 or len(out1) != 4:
        raise AssertionError('SAM stage injection did not affect downstream Hiera/FPN')
    print('V06_SAM_INJECTION ' + json.dumps(dict(
        python=sys.executable, visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu=torch.cuda.get_device_name(0), stage_ends=prior.trunk.stage_ends,
        fpn_max_difference=difference, injected_delta_gradient=gradient,
        output_shape=list(injected.shape))))


if __name__ == '__main__':
    main()
