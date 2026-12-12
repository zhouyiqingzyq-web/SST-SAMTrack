"""Start the inherited v0.4 training entry in a detached, versioned process."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args()
    if sys.executable != '/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python':
        raise RuntimeError('v0.4 formal training requires SSTtrack_newenv Python')
    config = PROJECT / 'experiments' / 'sst_samtrack' / (args.config + '.yaml')
    if not config.is_file():
        raise FileNotFoundError(config)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pid_file = output / 'launcher.pid'
    if pid_file.exists():
        old = int(pid_file.read_text().strip())
        try:
            os.kill(old, 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('training launcher PID is already active: {}'.format(old))
    command = [sys.executable, '-u', 'tracking/train.py', '--script', 'sst_samtrack',
               '--config', args.config, '--save_dir', str(output), '--mode', 'single',
               '--use_wandb', '0']
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    environment['MPLCONFIGDIR'] = '/tmp/sst-v04-mpl'
    log_path = output / 'launch.log'
    with log_path.open('ab', buffering=0) as stream:
        child = subprocess.Popen(command, cwd=PROJECT, env=environment,
                                 stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    pid_file.write_text(str(child.pid) + '\n')
    (output / 'launch_metadata.json').write_text(json.dumps({
        'command': command, 'python': sys.executable, 'physical_gpu': args.gpu,
        'pid': child.pid, 'log': str(log_path)}, indent=2) + '\n')
    print('launcher_pid={} log={}'.format(child.pid, log_path))


if __name__ == '__main__':
    main()
