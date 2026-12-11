#!/usr/bin/env python3
"""Run a list of shell jobs on the local GPUs, several per GPU, skipping finished ones.

Jobs file: one job per line, `<done-marker path> | <shell command>`; `#` starts a comment.
A job is skipped when its marker exists, so the queue can be re-run after any
interruption. Each job's output goes to <log-dir>/<job index>.log.

    python scripts/run_queue.py jobs.txt --per-gpu 4 --log-dir logs/queue
"""
from __future__ import annotations
import argparse
import os
import subprocess
import time
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("jobs", type=Path)
    p.add_argument("--per-gpu", type=int, default=4)
    p.add_argument("--gpus", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    p.add_argument("--log-dir", type=Path, required=True)
    a = p.parse_args()
    a.log_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, line in enumerate(a.jobs.read_text().splitlines()):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        marker, cmd = (s.strip() for s in line.split("|", 1))
        if not Path(marker).exists():
            jobs.append((i, marker, cmd))
    slots = [g for g in a.gpus.split(",") for _ in range(a.per_gpu)]
    print(f"{len(jobs)} jobs to run on {len(slots)} slots", flush=True)
    running: dict[str, tuple] = {}
    failed = []
    while jobs or running:
        for slot_id in [s for s in range(len(slots)) if str(s) not in running]:
            if not jobs:
                break
            i, marker, cmd = jobs.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=slots[slot_id])
            log = open(a.log_dir / f"{i:04d}.log", "w")
            log.write(f"# {cmd}\n")
            log.flush()
            proc = subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[str(slot_id)] = (proc, i, marker, log)
        time.sleep(2)
        for s, (proc, i, marker, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                ok = proc.returncode == 0 and Path(marker).exists()
                print(f"[{'ok' if ok else 'FAIL'}] job {i} rc={proc.returncode} ({len(jobs)} queued)", flush=True)
                if not ok:
                    failed.append(i)
                del running[s]
    print("failed jobs:", failed if failed else "none", flush=True)


if __name__ == "__main__":
    main()
