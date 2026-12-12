"""Inherited evaluation runner entry with explicit SST checkpoint and device."""
import argparse
import os
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
from lib.test.evaluation import get_dataset
from lib.test.evaluation.running import run_dataset
from lib.test.evaluation.tracker import Tracker

torch.set_num_threads(1)


def run_tracker(tracker_name, tracker_param, save_name, run_id=None, dataset_name='otb',
                sequence=None, debug=0, threads=0, num_gpus=8, checkpoint_path='',
                device='auto'):
    if tracker_name == 'sst_samtrack':
        if device != 'auto':
            requested = torch.device(device)
            if requested.type == 'cuda':
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA evaluation requested but no usable GPU is visible')
                index = requested.index if requested.index is not None else 0
                if index >= torch.cuda.device_count():
                    raise ValueError('requested CUDA device index is unavailable')
            os.environ['SST_TRACK_DEVICE'] = device
        elif 'SST_TRACK_DEVICE' not in os.environ:
            os.environ['SST_TRACK_DEVICE'] = 'auto'
    dataset = get_dataset(dataset_name)
    if sequence is not None:
        dataset = [dataset[sequence]]
    trackers = [Tracker(tracker_name, tracker_param, dataset_name, save_name, run_id)]
    run_dataset(dataset, trackers, debug, threads, num_gpus=num_gpus,
                checkpoint_path=checkpoint_path)


def main():
    parser = argparse.ArgumentParser(description='Run the inherited tracker evaluation.')
    parser.add_argument('--tracker_name', default='csstrack')
    parser.add_argument('--tracker_param', default='CSSTrack-ep30-s256')
    parser.add_argument('--save_name', default='hivitb_224_ep30')
    parser.add_argument('--runid', type=int, default=None)
    parser.add_argument('--dataset_name', default='hot2020')
    parser.add_argument('--sequence', default=None)
    parser.add_argument('--debug', type=int, default=0)
    parser.add_argument('--threads', type=int, default=0)
    parser.add_argument('--num_gpus', type=int, default=1)
    parser.add_argument('--checkpoint_path', default='')
    parser.add_argument('--device', default='auto',
                        help='auto, cpu, cuda, or cuda:N; formal SST GPU tests use cuda')
    args = parser.parse_args()
    sequence = args.sequence
    if sequence is not None and sequence.isdecimal():
        sequence = int(sequence)
    run_tracker(args.tracker_name, args.tracker_param, args.save_name, args.runid,
                args.dataset_name, sequence, args.debug, args.threads,
                num_gpus=args.num_gpus, checkpoint_path=args.checkpoint_path,
                device=args.device)


if __name__ == '__main__':
    main()
