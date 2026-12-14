"""Detach a versioned v0.6.1 epoch evaluator on a separate GPU."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SST_PYTHON = Path('/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python')
VALIDATION = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation')
SAM2_ROOT = Path('/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='v061_e6_hot2023_full_b4')
    parser.add_argument('--run-dir', type=Path, default=PROJECT / 'output/v061_e6_hot2023_full_b4')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--min-epoch', type=int, default=30)
    parser.add_argument('--max-epoch', type=int, default=30)
    parser.add_argument('--monitor-name', default='epoch_eval_monitor')
    parser.add_argument('--save-prefix', default='v061_e6_full')
    args = parser.parse_args()
    if Path(sys.executable).resolve() != SST_PYTHON.resolve():
        raise RuntimeError('Use SSTtrack_newenv Python')
    if args.gpu == 3:
        raise ValueError('GPU 3 is reserved for v0.6.1 training')
    if args.min_epoch < 1 or args.max_epoch < args.min_epoch:
        raise ValueError('invalid evaluation epoch range')
    if not args.monitor_name.replace('_', '').isalnum():
        raise ValueError('monitor name must use letters, numbers and underscores')
    if not args.save_prefix.replace('_', '').isalnum():
        raise ValueError('save prefix must use letters, numbers and underscores')
    config = PROJECT / 'experiments/sst_samtrack' / (args.config + '.yaml')
    for required in (config, args.run_dir, VALIDATION, SAM2_ROOT):
        if not required.exists():
            raise FileNotFoundError(required)
    run_dir = args.run_dir.resolve()
    monitor_dir = run_dir / args.monitor_name
    monitor_dir.mkdir(exist_ok=True)
    pid_file = monitor_dir / 'launcher.pid'
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text().strip()), 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('evaluation monitor is already running')
    command = [str(SST_PYTHON), '-u', 'tools/monitor_epoch_eval.py',
               '--run-dir', str(run_dir), '--config', args.config,
               '--tracker-param', args.config, '--checkpoint-type', 'SSTSAMTrackV061',
               '--dataset-name', 'sst_hot2023_all', '--save-prefix', args.save_prefix,
               '--test-root', str(VALIDATION), '--sam2-root', str(SAM2_ROOT),
               '--python', str(SST_PYTHON), '--gpu', str(args.gpu),
               '--min-epoch', str(args.min_epoch), '--max-epoch', str(args.max_epoch),
               '--monitor-dir', str(monitor_dir), '--poll-seconds', '30']
    log_path = monitor_dir / 'monitor.log'
    with log_path.open('ab', buffering=0) as stream:
        child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    pid_file.write_text(str(child.pid) + '\n')
    (monitor_dir / 'launch_metadata.json').write_text(json.dumps({
        'command': command, 'pid': child.pid, 'log': str(log_path),
        'physical_gpu': args.gpu, 'test_split': str(VALIDATION),
        'evaluation_epochs': [args.min_epoch, args.max_epoch],
    }, indent=2) + '\n')
    print(f'evaluation_monitor_pid={child.pid} log={log_path}', flush=True)


if __name__ == '__main__':
    main()
