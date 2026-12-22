"""Watch completed Trainer checkpoints and run the inherited GPU evaluator once each."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


def log(message):
    print("[{}] {}".format(datetime.now().astimezone().isoformat(timespec="seconds"),
                           message), flush=True)


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def completed_checkpoint_digest(checkpoint):
    sidecar = Path(str(checkpoint) + ".sha256")
    if not sidecar.is_file():
        return None
    expected = sidecar.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        return None
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        return None
    return expected


def gpu_free_mib(gpu_index):
    command = ["nvidia-smi", "--id={}".format(gpu_index),
               "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return int(result.stdout.strip().splitlines()[0])


def run_command(command, environment, output, timeout_seconds):
    with output.open("w") as stream:
        stream.write("Command: {}\n".format(" ".join(command)))
        stream.flush()
        completed = subprocess.run(command, cwd=PROJECT, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   timeout=timeout_seconds, check=False)
    return completed.returncode


def evaluate(args, checkpoint, epoch, digest, monitor_dir):
    save_name = "{}_ep{:04d}".format(args.save_prefix, epoch)
    epoch_dir = monitor_dir / "epoch_{:04d}".format(epoch)
    epoch_dir.mkdir(exist_ok=True)
    metrics_path = epoch_dir / "metrics.json"
    status_path = epoch_dir / "status.json"
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "SST_SAVE_DIR": str(args.run_dir),
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(epoch_dir / "matplotlib_cache"),
    })
    if args.sam2_root is not None:
        environment['SAM2_ROOT'] = str(args.sam2_root)
    if args.dataset_name == "sst_hot2023_internal_all":
        environment["SST_V04_MANIFEST"] = str(args.manifest)
    elif args.dataset_name == "sst_hot2023_development_all":
        environment["SST_V07_MANIFEST"] = str(args.manifest)
    elif args.dataset_name == "sst_hot2023_v051_development_all":
        environment["SST_V051_MANIFEST"] = str(args.manifest)
    elif args.dataset_name == "sst_hot2023_all":
        environment["SST_HOT2023_VALIDATION"] = str(args.test_root)
    else:
        environment["SST_HOT2020_TEST"] = str(args.test_root)
    started = datetime.now(timezone.utc).isoformat()
    status = {
        "status": "RUNNING", "epoch": epoch, "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest, "physical_gpu": args.gpu,
        "started_at_utc": started, "test_root": str(args.test_root),
        "test_log": str(epoch_dir / "test.log"),
        "metrics_log": str(epoch_dir / "metrics.log"),
        "metrics_json": str(metrics_path),
    }
    atomic_json(status_path, status)

    test_command = [str(args.python), "tracking/test_epoch.py",
                    "--tracker_name", "sst_samtrack", "--tracker_param", args.tracker_param,
                    "--save_name", save_name, "--dataset_name", args.dataset_name,
                    "--num_gpus", "1", "--threads", "0",
                    "--checkpoint_path", str(checkpoint), "--device", "cuda"]
    metrics_command = [str(args.python), "-m", "tools.summarize_epoch_metrics",
                       "--run-dir", str(args.run_dir), "--save-name", save_name,
                       "--tracker-param", args.tracker_param,
                       "--epoch", str(epoch), "--checkpoint", str(checkpoint),
                       "--checkpoint-sha256", digest,
                       "--test-root", str(args.test_root),
                       "--dataset-name", args.dataset_name,
                       "--output", str(metrics_path)]
    log("epoch {}: checkpoint verified; evaluating {} on physical GPU {}".format(
        epoch, args.test_root, args.gpu))
    try:
        test_code = run_command(test_command, environment, epoch_dir / "test.log",
                                args.timeout_seconds)
        if test_code:
            raise RuntimeError("original test runner exited {}".format(test_code))
        metric_code = run_command(metrics_command, environment, epoch_dir / "metrics.log",
                                  args.timeout_seconds)
        if metric_code:
            raise RuntimeError("original metric extraction exited {}".format(metric_code))
        if not metrics_path.is_file():
            raise RuntimeError("metric extraction did not create metrics.json")
        metrics = json.loads(metrics_path.read_text())
        status["status"] = "PASS"
        status["auc_percent"] = metrics["auc_percent"]
        status["dp20_percent"] = metrics["dp20_percent"]
        status["sequence_count"] = metrics["sequence_count"]
        log("epoch {} PASS: AUC {:.2f}%, DP@20 {:.2f}% over {} sequences".format(
            epoch, metrics["auc_percent"], metrics["dp20_percent"],
            metrics["sequence_count"]))
    except Exception as exc:
        status["status"] = "FAIL"
        status["error"] = str(exc)
        log("epoch {} FAIL: {}".format(epoch, exc))
    finally:
        status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(status_path, status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", default="base_plus_gpu_imec16_b4_s20k")
    parser.add_argument("--tracker-param", default="base_plus")
    parser.add_argument("--checkpoint-type", choices=("SSTSAMTrack", "SSTSAMTrackV03", "SSTSAMTrackV04", "SSTSAMTrackV05", "SSTSAMTrackV051", "SSTSAMTrackV052", "SSTSAMTrackV06", "SSTSAMTrackV061", "SSTSAMTrackV07"),
                        default="SSTSAMTrack")
    parser.add_argument("--dataset-name", choices=("sst_hot2020", "sst_hot2023_internal_all", "sst_hot2023_development_all", "sst_hot2023_v051_development_all", "sst_hot2023_all"),
                        default="sst_hot2020")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--save-prefix", default="imec16_s20k")
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--sam2-root", type=Path,
                        help="Required only for configurations that construct SAM2")
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--min-free-mib", type=int, default=8192)
    parser.add_argument("--allow-training-gpu", action="store_true",
                        help="Explicitly permit GPU sharing; the free-memory gate still applies")
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--timeout-seconds", type=int, default=21600)
    parser.add_argument("--max-epoch", type=int, default=30)
    parser.add_argument("--min-epoch", type=int, default=1,
                        help="First checkpoint to evaluate; useful for a final-epoch-only official test")
    parser.add_argument("--monitor-dir", type=Path,
                        help="Independent status/lock directory for another epoch range")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.test_root = args.test_root.resolve()
    if args.sam2_root is not None:
        args.sam2_root = args.sam2_root.resolve()
    elif args.config != 'v052_r0c_no_sam_hot2023_full_b4':
        parser.error('--sam2-root is required for SAM2 configurations')
    args.python = args.python.resolve()
    if args.dataset_name == "sst_hot2023_internal_all":
        if args.checkpoint_type != "SSTSAMTrackV04" or args.manifest is None:
            parser.error("v0.4 internal HOT2023 evaluation requires V04 checkpoint type and --manifest")
        args.manifest = args.manifest.resolve(strict=True)
        manifest = json.loads(args.manifest.read_text())
        if Path(manifest["root"]).resolve() != args.test_root or args.test_root.name != "training":
            parser.error("internal evaluation requires manifest root equal to HOT2023 training root")
        if not all(manifest["domains"][domain]["val"] for domain in ("RedNIR", "VIS", "NIR")):
            parser.error("internal manifest must contain all three domain validation splits")
    if args.dataset_name == "sst_hot2023_development_all":
        if args.checkpoint_type != "SSTSAMTrackV07" or args.manifest is None:
            parser.error("v0.7 development evaluation requires V07 checkpoint and --manifest")
        args.manifest = args.manifest.resolve(strict=True)
        manifest = json.loads(args.manifest.read_text())
        if (manifest.get('protocol') != 'internal_development' or
                Path(manifest['root']).resolve() != args.test_root or
                args.test_root.name != 'training' or
                not all(manifest['domains'][domain]['development'] for domain in ('RedNIR', 'VIS', 'NIR'))):
            parser.error('v0.7 development manifest/root mismatch')
    if args.dataset_name == "sst_hot2023_v051_development_all":
        if args.checkpoint_type != "SSTSAMTrackV051" or args.manifest is None:
            parser.error("v0.5.1 development evaluation requires V051 checkpoint and --manifest")
        args.manifest = args.manifest.resolve(strict=True)
        manifest = json.loads(args.manifest.read_text())
        if (manifest.get('protocol') != 'v051_internal_development' or
                Path(manifest['root']).resolve() != args.test_root or
                args.test_root.name != 'training' or
                not all(manifest['domains'][domain]['development']
                        for domain in ('RedNIR', 'VIS', 'NIR'))):
            parser.error('v0.5.1 development manifest/root mismatch')
    if args.dataset_name == "sst_hot2023_all":
        if args.checkpoint_type not in ("SSTSAMTrackV04", "SSTSAMTrackV05", "SSTSAMTrackV051", "SSTSAMTrackV052", "SSTSAMTrackV06", "SSTSAMTrackV061", "SSTSAMTrackV07") or args.test_root.name != "validation":
            parser.error("official HOT2023 evaluation requires V04–V07 checkpoints and validation root")
    checkpoint_name = re.compile(r"^" + re.escape(args.checkpoint_type) + r"_ep(\d{4})\.pth\.tar$")
    launch_metadata = args.run_dir / "launch_metadata.json"
    if launch_metadata.is_file():
        try:
            training_gpu = json.loads(launch_metadata.read_text()).get("physical_gpu")
        except (OSError, ValueError) as exc:
            parser.error("cannot read training GPU from {}: {}".format(launch_metadata, exc))
        if training_gpu is not None and args.gpu == int(training_gpu) and not args.allow_training_gpu:
            parser.error("physical GPU {} is used by training".format(args.gpu))
    for path in (args.run_dir, args.test_root, args.python, *([args.sam2_root] if args.sam2_root is not None else [])):
        if not path.exists():
            parser.error("missing required path: {}".format(path))
    if args.poll_seconds < 1 or args.min_epoch < 1 or args.max_epoch < args.min_epoch:
        parser.error("poll-seconds must be positive and epoch range must be valid")

    checkpoint_dir = (args.run_dir / "checkpoints" / "train" /
                      "sst_samtrack" / args.config)
    monitor_dir = (args.monitor_dir.resolve() if args.monitor_dir is not None else
                   args.run_dir / "epoch_eval_monitor")
    monitor_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (monitor_dir / "monitor.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("an epoch evaluation monitor is already running")
    lock_file.write(str(os.getpid()) + "\n")
    lock_file.flush()
    log("watching {} (epochs {}-{}); test on physical GPU {}".format(
        checkpoint_dir, args.min_epoch, args.max_epoch, args.gpu))
    if args.allow_training_gpu:
        log("training-GPU sharing enabled; evaluation waits for at least {} MiB free memory; GPU compute contention may slow training".format(
            args.min_free_mib))
    last_memory_log = 0.0
    training_finished_seen = None
    while True:
        pending = []
        unready = []
        for checkpoint in sorted(checkpoint_dir.glob(args.checkpoint_type + "_ep*.pth.tar")):
            match = checkpoint_name.fullmatch(checkpoint.name)
            if match is None:
                continue
            epoch = int(match.group(1))
            if epoch < args.min_epoch or epoch > args.max_epoch:
                continue
            status_file = monitor_dir / "epoch_{:04d}".format(epoch) / "status.json"
            if status_file.exists():
                try:
                    if json.loads(status_file.read_text()).get("status") in ("PASS", "FAIL"):
                        continue
                except (OSError, ValueError):
                    pass
            digest = completed_checkpoint_digest(checkpoint)
            if digest is not None:
                pending.append((checkpoint.resolve(), epoch, digest))
            else:
                unready.append(checkpoint)
        if pending:
            try:
                free_mib = gpu_free_mib(args.gpu)
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                log("GPU memory query failed; will retry: {}".format(exc))
                free_mib = 0
            if free_mib >= args.min_free_mib:
                checkpoint, epoch, digest = pending[0]
                evaluate(args, checkpoint, epoch, digest, monitor_dir)
                continue
            if time.monotonic() - last_memory_log > 300:
                log("evaluation waits: GPU {} has {} MiB free, requires {} MiB".format(
                    args.gpu, free_mib, args.min_free_mib))
                last_memory_log = time.monotonic()
        if args.once:
            log("one scan finished")
            return
        completed = 0
        for epoch in range(args.min_epoch, args.max_epoch + 1):
            status_file = monitor_dir / "epoch_{:04d}".format(epoch) / "status.json"
            if status_file.is_file():
                try:
                    if json.loads(status_file.read_text()).get("status") in ("PASS", "FAIL"):
                        completed += 1
                except (OSError, ValueError):
                    pass
        requested_count = args.max_epoch - args.min_epoch + 1
        if completed == requested_count:
            log("all {} requested epochs have terminal evaluation status".format(requested_count))
            return
        if (args.run_dir / "exit_status.txt").exists():
            if training_finished_seen is None:
                training_finished_seen = time.monotonic()
            if not pending and not unready:
                log("training process ended; no ready checkpoints remain")
                return
            if unready and time.monotonic() - training_finished_seen > 300:
                log("training ended but checkpoint sidecars remain absent or invalid: {}".format(
                    ", ".join(str(p) for p in unready)))
                return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
