"""Run the CPU trainer (train.py) on Modal, on more cores than this machine has.

train_mjx.py on a GPU is the default (modal_train.py). What only train.py knows — a ginga whose spot moves and that
a partner pushes (--roams, --shoves), a move started at any moment of the ginga (--window) — trains here, with
one environment per core. Checkpoints and the log go to the same Modal volume as the GPU runs, so
`modal_train.py::tail` and `modal_train.py::fetch` watch a run and bring it home.

    uv run modal run --detach modal_cpu.py --out runs/roam_ginga1 --init runs/expert_ginga6/last.pt --minutes 120 \
        --args "--skill ginga --roams 0.3 --shoves 150 --lr 5e-5"
"""

from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys

import modal

HERE = Path(__file__).resolve().parent
CORES = 32
MODULES = ["env.py", "env_choreo.py", "env_clips.py", "env_consts.py", "env_math.py", "env_reset.py", "env_reward.py", "train.py", "train_log.py"]
DATA = ["ginga_ref.npz", "kicks.npz", "esquiva.npz", "floor.npz", "falls.npz"]

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "mujoco==3.15.0", "numpy>=1.26,<2.3", "scipy>=1.13", "gymnasium>=1.0", "torch>=2.4", extra_index_url="https://download.pytorch.org/whl/cpu"
)
image = image.add_local_file(HERE / "humanoid.xml", "/workspace/humanoid.xml")
for name in MODULES:
    image = image.add_local_file(HERE / name, f"/workspace/{name}")
# Beside the shipped references: the recorded hand-backs (--handbacks, once handbacks.py has written them), and every
# set under trial (--variant <name>: the same files named <file>_<name>.npz).
OPTIONAL = [path.name for stem in ["handbacks", *(name[:-4] for name in DATA)] for pattern in (f"{stem}.npz", f"{stem}_*.npz") for path in (HERE / "data").glob(pattern)]
for name in sorted(set(DATA + OPTIONAL)):
    image = image.add_local_file(HERE / "data" / name, f"/workspace/data/{name}")

vol = modal.Volume.from_name("capoeira-mjx-runs", create_if_missing=True)
app = modal.App("capoeira-cpu", image=image)


def trained(log: Path) -> float:
    """Minutes of training a run's log holds: each start counts its own clock from zero, so the starts add up."""
    import json

    total = last = 0.0
    for line in log.read_text().splitlines() if log.exists() else []:
        minutes = json.loads(line).get("minutes") if line.startswith("{") else None
        if minutes is None:
            continue
        total += last if minutes < last else 0.0
        last = minutes
    return total + last


@app.function(cpu=CORES, memory=16384, timeout=60 * 60 * 5, volumes={"/runs": vol})
def remote_train(run_name: str, minutes: float, args: str, init_bytes: bytes | None) -> None:
    import os
    import time

    os.chdir("/workspace")
    out_dir = Path("/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Modal may restart the container mid-run: the run then goes on from its own last checkpoint, for the minutes left.
    resumed = out_dir / "last.pt"
    left = minutes - trained(out_dir / "log.jsonl") if resumed.exists() else minutes
    if left <= 0:
        return
    cmd = [sys.executable, "train.py", "--envs", str(CORES), "--steps", "1e12", "--minutes", str(left), "--out", str(out_dir), *shlex.split(args)]
    if resumed.exists():
        cmd += ["--init", str(resumed)]
    elif init_bytes is not None:
        Path("/tmp/init.pt").write_bytes(init_bytes)
        cmd += ["--init", "/tmp/init.pt"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    last_commit = time.time()
    for line in proc.stdout:
        print(line, end="", flush=True)
        if time.time() - last_commit >= 180.0:
            vol.commit()
            last_commit = time.time()
    status = proc.wait()
    vol.commit()
    if status != 0:
        raise RuntimeError(f"train.py exited with status {status}")


@app.local_entrypoint()
def main(out: str, minutes: float = 15.0, init: str = "", args: str = "") -> None:
    init_bytes = (HERE / init).read_bytes() if init else None
    run_name = Path(out).name
    call = remote_train.spawn(run_name, minutes, args, init_bytes)
    print(f"Started {run_name} on {CORES} Modal cores (call {call.object_id}); `modal_train.py::fetch --run {run_name}` brings it home.")
