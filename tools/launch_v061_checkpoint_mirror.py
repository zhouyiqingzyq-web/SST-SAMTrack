"""Detach a CPU-only checkpoint mirror for the v0.6.1 full run."""
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / 'output/v061_e6_hot2023_full_b4'
SOURCE = RUN / 'checkpoints/train/sst_samtrack/v061_e6_hot2023_full_b4'
DESTINATION = Path('/tmp/SST-SAMTrack-v061-checkpoint-mirror/v061_e6_hot2023_full_b4')


def main():
    if sys.executable != '/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python':
        raise RuntimeError('SSTtrack_newenv interpreter is required')
    if not RUN.is_dir():
        raise FileNotFoundError(RUN)
    os.umask(0o077)
    DESTINATION.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(DESTINATION, 0o700)
    pid_file = DESTINATION / 'mirror.pid'
    if pid_file.is_file():
        try:
            os.kill(int(pid_file.read_text().strip()), 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('checkpoint mirror is already running')
    command = [sys.executable, '-u', 'tools/mirror_verified_checkpoints.py',
               '--source', str(SOURCE), '--destination', str(DESTINATION),
               '--checkpoint-type', 'SSTSAMTrackV061', '--max-epoch', '30',
               '--poll-seconds', '30']
    with (DESTINATION / 'console.log').open('ab', buffering=0) as stream:
        process = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    pid_file.write_text(str(process.pid) + '\n')
    (DESTINATION / 'launch_metadata.json').write_text(json.dumps({
        'command': command, 'pid': process.pid, 'source': str(SOURCE),
        'destination': str(DESTINATION), 'python': sys.executable}, indent=2) + '\n')
    print(f'mirror_pid={process.pid} destination={DESTINATION}')


if __name__ == '__main__':
    main()
