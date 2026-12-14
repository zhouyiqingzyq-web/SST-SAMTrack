"""Evaluate distinct completed epochs with isolated outputs and bounded GPU use."""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from monitor_epoch_eval import completed_checkpoint_digest, evaluate, gpu_free_mib, log


PROJECT = Path(__file__).resolve().parents[1]


def worker(args, epoch, checkpoint, digest, output_dir, slots):
    epoch_dir = output_dir / "epoch_{:04d}".format(epoch)
    status_path = epoch_dir / "status.json"
    if status_path.is_file():
        try:
            if json.loads(status_path.read_text()).get("status") == "PASS":
                log("epoch {} already PASS; skipping".format(epoch))
                return
        except (OSError, ValueError):
            pass
    # Each process owns a distinct checkpoint and output directory. Limit the
    # number of simultaneous CUDA models on the shared physical GPU.
    with slots:
        while True:
            try:
                free_mib = gpu_free_mib(args.gpu)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                log("epoch {}: GPU query failed: {}; retrying".format(epoch, exc))
                free_mib = 0
            if free_mib >= args.min_free_mib:
                break
            log("epoch {} waiting: GPU {} has {} MiB free; requires {} MiB".format(
                epoch, args.gpu, free_mib, args.min_free_mib))
            time.sleep(30)
        evaluate(args, checkpoint, epoch, digest, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tracker-param", required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--sam2-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--first-epoch", type=int, default=1)
    parser.add_argument("--last-epoch", type=int, default=10)
    parser.add_argument("--max-concurrent", type=int, default=3)
    parser.add_argument("--min-free-mib", type=int, default=6144)
    parser.add_argument("--stagger-seconds", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=21600)
    parser.add_argument("--save-prefix", default="v04_implicit_b4_s10k_validation")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve(strict=True)
    args.test_root = args.test_root.resolve(strict=True)
    args.sam2_root = args.sam2_root.resolve(strict=True)
    args.python = args.python.resolve(strict=True)
    if not args.python.is_file() or args.test_root.name != "validation":
        parser.error("an existing Python and official HOT2023 validation root are required")
    if not (1 <= args.first_epoch <= args.last_epoch <= 30):
        parser.error("epoch range must be within 1..30")
    if not (1 <= args.max_concurrent <= args.last_epoch - args.first_epoch + 1):
        parser.error("max-concurrent exceeds the requested epoch count")
    if args.min_free_mib < 4096 or args.stagger_seconds < 0:
        parser.error("unsafe GPU memory threshold or negative stagger")
    args.dataset_name = "sst_hot2023_all"
    output_dir = args.run_dir / ("parallel_epoch_eval_{:02d}_{:02d}".format(
        args.first_epoch, args.last_epoch))
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = (output_dir / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("this epoch range already has a live launcher")
    lock.write(str(os.getpid()) + "\n")
    lock.flush()
    checkpoint_dir = (args.run_dir / "checkpoints" / "train" /
                      "sst_samtrack" / args.config)
    ready = []
    for epoch in range(args.first_epoch, args.last_epoch + 1):
        checkpoint = checkpoint_dir / "SSTSAMTrackV04_ep{:04d}.pth.tar".format(epoch)
        if not checkpoint.is_file():
            parser.error("missing checkpoint: {}".format(checkpoint))
        digest = completed_checkpoint_digest(checkpoint)
        if digest is None:
            parser.error("checkpoint SHA-256 verification failed: {}".format(checkpoint))
        ready.append((epoch, checkpoint, digest))
    context = mp.get_context("spawn")
    slots = context.Semaphore(args.max_concurrent)
    workers = []
    for epoch, checkpoint, digest in ready:
        process = context.Process(target=worker, name="epoch_{:04d}".format(epoch),
                                  args=(args, epoch, checkpoint, digest, output_dir, slots))
        process.start()
        workers.append(process)
        log("epoch {} worker PID {} started".format(epoch, process.pid))
        if args.stagger_seconds:
            time.sleep(args.stagger_seconds)
    (output_dir / "workers.json").write_text(json.dumps({
        "launcher_pid": os.getpid(), "physical_gpu": args.gpu,
        "max_concurrent": args.max_concurrent,
        "workers": {str(epoch): process.pid for (epoch, _, _), process in zip(ready, workers)},
    }, indent=2) + "\n")
    for process in workers:
        process.join()
    statuses = {}
    for epoch, _, _ in ready:
        status_path = output_dir / "epoch_{:04d}".format(epoch) / "status.json"
        statuses[str(epoch)] = json.loads(status_path.read_text()).get("status") if status_path.is_file() else "FAIL"
    (output_dir / "summary_status.json").write_text(json.dumps(statuses, indent=2) + "\n")
    log("finished: {}".format(statuses))
    if any(status != "PASS" for status in statuses.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
