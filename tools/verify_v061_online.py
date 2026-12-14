"""Real three-Search/online parity and strict checkpoint roundtrip for P1."""
import dataclasses
import argparse
import json
import os
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lib.config.sst_samtrack.config import cfg as base_cfg, update_config_from_file
from lib.train.base_functions import update_settings, build_dataloaders
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v06.pretrained import load_aqatrack_hivit
from sst_samtrack_v061.config import model_config_from_cfg, model_config_from_checkpoint
from sst_samtrack_v061.model import SSTSAMTrackV061


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='experiments/sst_samtrack/v061_e6_top12_progressive6_agg_b1.yaml')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(2)
    cfg = deepcopy(base_cfg)
    update_config_from_file(args.config, cfg)
    cfg.TRAIN.BATCH_SIZE = 1
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    loader, val = build_dataloaders(cfg, settings)
    sample = next(iter(loader)).to('cuda')
    model = SSTSAMTrackV061(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    load_aqatrack_hivit(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
    load_vipt_blocks(model.spectral_vit, cfg.MODEL.V04.VIPT_CHECKPOINT)
    model.cuda().eval()
    z = sample['template_images'][0]
    x = sample['search_images'].permute(1, 0, 2, 3, 4)
    ids = sample['search_frame_ids'].permute(1, 0).long()
    mask = sample['band_mask'].squeeze(0).bool()
    domain = sample['domain_id'].squeeze(0).long()
    with torch.no_grad():
        joint = model(z, x, band_mask=mask, domain=domain, frame_ids=ids)
        state, history = model.encode_template(z, band_mask=mask, domain=domain)
        diffs = {}
        for slot in range(3):
            step, context = model.forward_step(x[:, slot], state, history, mask, domain, ids[:, slot])
            for key in ('pred_boxes', 'score_map', 'size_map', 'offset_map'):
                diffs[f'{slot}:{key}'] = float((step[key] - joint[slot][key]).abs().max())
            history = model.append_history(history, context, None, None, ids[:, slot])
    # cuDNN/attention kernels differ between Bx3 flattened and Bx1 online.
    if max(diffs.values()) > 2e-4:
        raise AssertionError('P1 joint/online parity failure: ' + str(diffs))
    saved = dict(net_type='SSTSAMTrackV061', net={k: v.detach().cpu() for k, v in model.state_dict().items()},
                 sst_samtrack={'model_config': dataclasses.asdict(model.config)})
    with tempfile.TemporaryDirectory(prefix='sst_v061_', dir='/tmp') as tmp:
        path = Path(tmp) / 'p1_roundtrip.pth.tar'
        torch.save(saved, path)
        restored = torch.load(path, map_location='cpu', weights_only=False)
        rebuilt = SSTSAMTrackV061(model_config_from_checkpoint(restored), cfg, initialize_pretrained=False)
        rebuilt.load_state_dict(restored['net'], strict=True)
        equal = all(torch.equal(value.cpu(), rebuilt.state_dict()[key])
                    for key, value in model.state_dict().items())
        checkpoint_bytes = path.stat().st_size
    if not equal:
        raise AssertionError('P1 strict checkpoint roundtrip mismatch')
    print('V061_ONLINE_RESULT ' + json.dumps(dict(
        python=sys.executable, visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu=torch.cuda.get_device_name(0), domain=domain.tolist(),
        frame_ids=ids.tolist(), max_difference=max(diffs.values()),
        strict_checkpoint_equal=equal, checkpoint_bytes=checkpoint_bytes)))


if __name__ == '__main__':
    main()
