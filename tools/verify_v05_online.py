"""Real-data v0.5 sequential/parallel equality and strict model checkpoint test."""
import dataclasses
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
from sst_samtrack_v03.pretrained import load_aqatrack
from sst_samtrack_v04.spectral_vit import load_vipt_blocks
from sst_samtrack_v05.config import model_config_from_cfg, model_config_from_checkpoint
from sst_samtrack_v05.model import SSTSAMTrackV05


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    cfg = deepcopy(base_cfg)
    update_config_from_file('experiments/sst_samtrack/v05_hot2023_full_sstd_match_b4.yaml', cfg)
    cfg.TRAIN.BATCH_SIZE = 1
    cfg.TRAIN.NUM_WORKER = 0
    cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 1
    settings = SimpleNamespace(script_name='sst_samtrack', local_rank=-1)
    update_settings(settings, cfg)
    loader, val = build_dataloaders(cfg, settings)
    assert val is None
    sample = next(iter(loader)).to('cuda')
    model = SSTSAMTrackV05(model_config_from_cfg(cfg), cfg, initialize_pretrained=True)
    load_aqatrack(model, cfg.MODEL.PRETRAIN.AQATRACK_PATH)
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
        max_diff = 0.0
        differences = {}
        for slot in range(x.shape[1]):
            step, context = model.forward_step(x[:, slot], state, history, mask, domain, ids[:, slot])
            for key in ('pred_boxes', 'score_map', 'size_map', 'offset_map', 'spectral_response'):
                diff = (step[key] - joint[slot][key]).abs().max().item()
                max_diff = max(max_diff, diff)
                differences[f'{slot}:{key}'] = diff
            history = model.append_history(history, context, None, None, ids[:, slot])
        if max_diff > 5e-3:
            raise AssertionError(f'parallel/online output difference too large: {differences}')
    saved = dict(net_type='SSTSAMTrackV05', net={k: v.detach().cpu() for k, v in model.state_dict().items()},
                 sst_samtrack={'model_config': dataclasses.asdict(model.config)})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'v05_roundtrip.pth.tar'
        torch.save(saved, path)
        loaded = torch.load(path, map_location='cpu', weights_only=False)
        rebuilt = SSTSAMTrackV05(model_config_from_checkpoint(loaded), cfg,
                                 initialize_pretrained=False)
        rebuilt.load_state_dict(loaded['net'], strict=True)
        equal = all(torch.equal(value.cpu(), rebuilt.state_dict()[key])
                    for key, value in model.state_dict().items())
        if not equal:
            raise AssertionError('strict model checkpoint roundtrip differs')
        size = path.stat().st_size
    print('V05_ONLINE_RESULT ' + json.dumps(dict(python=sys.executable,
          gpu=torch.cuda.get_device_name(0), visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
          domain=domain.tolist(), frame_ids=ids.tolist(), max_output_difference=max_diff,
          output_differences=differences,
          strict_checkpoint_equal=equal, checkpoint_bytes=size)))


if __name__ == '__main__':
    main()
