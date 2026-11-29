"""ERA-Det dropout fine-tune (Paper 11, E03): ERA-Det fine-tuned from its released PKU-DAVIS-SOD seed-0 weights with
frame and event dropout, by ERA-Flex's own training code imported read-only.

  python hosts/era/train_era_dropout.py --entry era_pku_ft --seed S [--max-steps N] [--gpu 0] [--export-only]

Normally started by scripts/p11.sh (STAGE=train) or hosts/era/run_train_era.sh: the base python, ERA_ROOT
(/root/ERA-Flex) imported read-only, one GPU named by GPUS. torch and ERA-Flex are imported inside main only, so the
self-test imports this file on a laptop without them.

Settings come from the entry of config/training.yaml (era_pku_ft: init candidates, recipe sod_era, overrides
training.class_map=null and model.era.recalibrate=false, max_steps 2000, data). The Hydra configuration is composed
from ERA-Flex's config folder with recipe=<recipe>, dataset=sod, dataset.path, training.init_checkpoint, the entry's
overrides, training.max_steps, seed, hardware.gpus and output_dir=$P11_ROOT/<run_dir>. Then the steps of ERA-Flex's
train.main follow (seed_everything, TF32, sharing strategy, dynamically_modify_inference_config, a full resolution of
the configuration), with train.Module replaced by DropoutModule before train.build. No ERA-Flex file is edited.

Dropout (contract section 5): for every training sample and time step p11.probecommon.dropout_plan(seed, global step,
time index, batch) draws u ~ U(0, 1); u < p_frame gives the blank frame (ERA_BLANK_BGR, the BGR fill that normalizes
to zero; the image tensor of that time index becomes float32, uint8 values convert exactly), p_frame <= u < p_frame +
p_events zeroes both event tensors of the row, and no row loses both inputs at one step. The recipe keeps its own
frame-lag schedule (lag 0 with probability 0.5, else 1 to 4 frames, drawn per window); the sidecar records it.

Outputs: Lightning writes below the run folder only, which p11.guard checks first; a run folder with
checkpoints/last.ckpt is resumed (its record p11_train.json must show the same design). A finished run (global step
equal to the schedule) is exported: last.ckpt is copied to the entry's export path ($P11_ROOT/weights/
era_pku_ft_s<S>.ckpt, never over an existing file) with its dropout sidecar <ckpt>.p11_dropout.json.

era_dsec_hr_ft, the conditional gate C fallback, raises NotImplementedError (see DSEC_NOT_WRITTEN).
"""
import argparse
import hashlib
import json
import os
import sys
import time

ERA_ROOT = os.environ.get("ERA_ROOT", "/root/ERA-Flex")
HERE = os.path.dirname(os.path.abspath(__file__))
P11_CODE = os.path.dirname(os.path.dirname(HERE))
if P11_CODE not in sys.path:
    sys.path.insert(0, P11_CODE)

import numpy as np  # noqa: E402

from p11 import guard, probecommon  # noqa: E402

TRAINING_YAML = os.path.join(P11_CODE, "config", "training.yaml")
ANALYSIS_YAML = os.path.join(P11_CODE, "config", "analysis.yaml")
RECORD = "p11_train.json"
LOG_EVERY = 50
DSEC_NOT_WRITTEN = (
    "era_dsec_hr_ft is not implemented in this round (brief decision 13, contract open question 13). It is trained "
    "only if the CAFR DSEC-Det fine-tune fails acceptance. Its 0 to 150 ms stale-frame schedule (lag 0 with "
    "probability 0.5, else 1 to 3 frames, per window) needs a subclass of ERA-Flex's DSEC dataset "
    "(data/dsec_utils/dsec_data.py) that returns the frame of index (window start - L); ERA-Flex's DSEC loader has "
    "no frame-lag option (only data/sod/dataset.py has one). Write that subclass here, register the schedule and "
    "max_steps of config/training.yaml, then remove this error.")
# keys of the run record that define the design of a run folder (a resume must repeat them)
DESIGN_KEYS = ("entry", "seed", "steps", "recipe", "overrides", "init_sha256", "data", "p_frame", "p_events",
               "exclusive", "blank_fill", "code_sha256")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--entry", required=True, choices=("era_pku_ft", "era_dsec_hr_ft"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=0, help="0: the registered schedule of the entry")
    ap.add_argument("--gpu", type=int, default=0, help="device index after CUDA_VISIBLE_DEVICES (GPUS) is applied")
    ap.add_argument("--workers", type=int, default=8, help="DataLoader workers of the training data")
    ap.add_argument("--export-only", action="store_true", help="export a finished run folder and write its sidecar")
    ap.add_argument("--config", default=TRAINING_YAML)
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------------- pure helpers
def load_entry(name, path=TRAINING_YAML):
    import yaml
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if name not in cfg:
        raise SystemExit("[!] {}: no entry {!r}".format(path, name))
    entry = dict(cfg[name])
    if entry.get("host") != "era":
        raise SystemExit("[!] entry {} is for host {!r}, not era".format(name, entry.get("host")))
    return entry


def resolve(path, seed, root=None):
    """Entry paths: absolute, or relative to P11_ROOT; {seed} is replaced."""
    p = str(path).replace("{seed}", str(int(seed)))
    return p if os.path.isabs(p) or p.startswith("/") else os.path.join(root or guard.P11_ROOT, p)


def first_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def stale_schedule(lag_p0, max_lag):
    """Frame-lag schedule of ERA-Flex's SOD loader (data/sod/dataset.py L159-L160): lag 0 with probability lag_p0,
    else uniform on 1..max_lag, drawn per window."""
    m = int(max_lag)
    if m <= 0:
        return {"lags": [0], "probs": [1.0]}
    p0 = float(lag_p0)
    return {"lags": list(range(m + 1)), "probs": [p0] + [(1.0 - p0) / m] * m}


def quote(v):
    """A Hydra override value in single quotes: the override parser rejects an unquoted '=' (step=N.ckpt)."""
    s = str(v)
    if "'" in s:
        raise ValueError("a path with a single quote cannot be passed to Hydra: {}".format(s))
    return "'{}'".format(s)


def hydra_overrides(recipe, data, init, entry_overrides, steps, seed, gpu, run_dir, workers, resume=None):
    """Overrides of ERA-Flex's train config, in the order train.py's launcher (scripts/experiments.py) writes them."""
    ov = ["dataset=sod", "dataset.path=" + quote(data), "recipe=" + str(recipe), "seed={}".format(int(seed)),
          "output_dir=" + quote(run_dir), "hardware.gpus={}".format(int(gpu)),
          "hardware.num_workers.train={}".format(int(workers)), "hardware.num_workers.eval=4",
          "training.init_checkpoint=" + quote(init)]
    ov += [str(o) for o in (entry_overrides or [])]
    ov.append("training.max_steps={}".format(int(steps)))
    if resume:
        ov.append("resume=" + quote(resume))
    return ov


def apply_plan_numpy(images_uint8, events, frame_rows, event_rows, fill=probecommon.ERA_BLANK_BGR):
    """numpy mirror of the tensor edit of one time index. images (B, 3, H, W) uint8 BGR; events: one array (B, ...) or
    a list of them; frame_rows, event_rows bool (B,). Frame rows become the BGR fill (the image array is float32 when
    any row is blank, uint8 values convert exactly), event rows become zero in every event array, other rows stay.
    Returns (images, events) with events of the same form as given; the inputs are not changed."""
    fr = np.asarray(frame_rows, dtype=bool).reshape(-1)
    er = np.asarray(event_rows, dtype=bool).reshape(-1)
    img = np.asarray(images_uint8)
    if fr.shape != (img.shape[0],) or er.shape != fr.shape:
        raise ValueError("row masks must have the batch length {}".format(img.shape[0]))
    if np.any(fr & er):
        raise ValueError("a row loses both inputs at one step")
    if fr.any():
        img = img.astype(np.float32)
        img[fr] = np.asarray(fill, dtype=np.float32).reshape(1, -1, 1, 1)
    else:
        img = img.copy()
    single = isinstance(events, np.ndarray)
    evs = [np.array(e, copy=True) for e in ([events] if single else events)]
    for e in evs:
        e[er] = 0
    return img, (evs[0] if single else evs)


def apply_plan_torch(img, ev_a, ev_b, frame_rows, event_rows, fill=probecommon.ERA_BLANK_BGR):
    """The same edit on the tensors of one time index (new tensors; the batch's own tensors are not changed)."""
    import torch
    fr = np.asarray(frame_rows, dtype=bool)
    er = np.asarray(event_rows, dtype=bool)
    if np.any(fr & er):
        raise ValueError("a row loses both inputs at one step")
    if fr.any():
        idx = torch.as_tensor(np.nonzero(fr)[0], device=img.device)
        img = img.to(dtype=torch.float32, copy=True)
        img[idx] = torch.as_tensor(fill, dtype=torch.float32, device=img.device).view(1, -1, 1, 1)
    if er.any():
        idx = torch.as_tensor(np.nonzero(er)[0], device=ev_a.device)
        ev_a, ev_b = ev_a.clone(), ev_b.clone()
        ev_a[idx] = 0
        ev_b[idx] = 0
    return img, ev_a, ev_b


def same_design(old, new):
    """Keys of DESIGN_KEYS whose values differ between two run records."""
    return [k for k in DESIGN_KEYS if json.dumps(old.get(k), sort_keys=True) != json.dumps(new.get(k), sort_keys=True)]


def sidecar_fields(record, steps, exported_from, ckpt_sha256):
    """The dropout sidecar of an exported checkpoint (contract section 5) from the run record."""
    return {
        "schema": probecommon.DROPOUT_SCHEMA, "host": "era", "dataset": record["dataset"],
        "p_frame": float(record["p_frame"]), "p_events": float(record["p_events"]), "exclusive": True,
        "unit": "per sample and time step",
        "blank_frame": {"kind": "fill", "values": [float(v) for v in record["blank_fill"]], "channel_order": "BGR",
                        "space": "network input before normalization"},
        "blank_events": "zeros", "stale_schedule": record["stale_schedule"],
        "init": {"path": record["init"], "bytes": int(record["init_bytes"]), "sha256": record["init_sha256"]},
        "seed": int(record["seed"]), "steps": int(steps), "recipe": record["recipe"],
        "overrides": list(record["overrides"]), "train_recordings": int(record["train_recordings"]),
        "code_sha256": dict(record["code_sha256"]), "entry": record["entry"], "workers": record.get("workers"),
        "exported_from": exported_from,
        "ckpt_sha256": ckpt_sha256, "dropout_seed": "probecommon.dropout_plan(seed, global_step, tidx, batch)",
    }


def code_hashes():
    return {"hosts/era/train_era_dropout.py": probecommon.sha256_file(os.path.abspath(__file__)),
            "p11/probecommon.py": probecommon.sha256_file(os.path.join(P11_CODE, "p11", "probecommon.py"))}


def registration_frozen(path=ANALYSIS_YAML):
    import yaml
    with open(path, encoding="utf-8") as f:
        reg = (yaml.safe_load(f) or {}).get("registration") or {}
    return reg.get("frozen") is True


# ----------------------------------------------------------------------------------------------- export
def _copy_new(src, dst):
    """Copy src to dst through the write guard: hidden temporary file, then a hard link that never replaces a file."""
    p = guard.check_write(dst)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = guard._tmp_name(p)
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            b = fi.read(1 << 24)
            if not b:
                break
            fo.write(b)
    guard._publish(tmp, p, allow_existing=False)
    return p


def export(run_dir, dst, steps):
    """Copy the finished run's last.ckpt to dst and write its sidecar; repeated calls are no-ops once both exist."""
    import torch
    last = os.path.join(run_dir, "checkpoints", "last.ckpt")
    rec_path = os.path.join(run_dir, RECORD)
    if not os.path.exists(last) or not os.path.exists(rec_path):
        raise SystemExit("[!] {}: no checkpoints/last.ckpt or no {}: nothing to export".format(run_dir, RECORD))
    with open(rec_path, encoding="utf-8") as f:
        record = json.load(f)
    step = int(torch.load(last, map_location="cpu", weights_only=False).get("global_step", -1))
    if step < int(steps):
        raise SystemExit("[!] {} stopped at step {} of {}: run the training again (it resumes)".format(last, step,
                                                                                                       steps))
    sha_last = probecommon.sha256_file(last)
    side = probecommon.sidecar_path(dst)
    if os.path.exists(dst):
        sha_dst = probecommon.sha256_file(dst)
        if sha_dst != sha_last:
            raise SystemExit("[!] {} exists and is not the last.ckpt of {}: it is never overwritten".format(dst,
                                                                                                         run_dir))
        if os.path.exists(side):
            print("[era-train] {} and its sidecar exist (sha256 {})".format(dst, sha_dst[:16]), flush=True)
            return dst
    else:
        _copy_new(last, dst)
        if probecommon.sha256_file(dst) != sha_last:
            raise SystemExit("[!] the copy {} differs from {}".format(dst, last))
    probecommon.write_sidecar(dst, sidecar_fields(record, step, last, sha_last))
    print("[era-train] exported {} (step {}, sha256 {}) with {}".format(dst, step, sha_last[:16], side), flush=True)
    return dst


# ----------------------------------------------------------------------------------------------- training
def make_dropout_module(base, seed, p_frame, p_events, fill=probecommon.ERA_BLANK_BGR, log_every=LOG_EVERY):
    """Subclass of ERA-Flex's detection module whose training step applies the dropout plan before the base step."""
    from data.utils.types import DataType
    from modules.utils.detection import merge_mixed_batches

    class DropoutModule(base):
        """ERA-Flex's Module with frame and event dropout per sample and time step (contract section 5)."""

        def training_step(self, batch, batch_idx):
            merged = merge_mixed_batches(batch)
            data = self.get_data_from_batch(merged)
            imgs = list(data[DataType.IMAGE])
            ev_a = list(data[DataType.EV_REPR_A])
            ev_b = list(data[DataType.EV_REPR_B])
            step = int(self.global_step)
            c = self.__dict__.setdefault("_p11_counts", {"rows": 0, "frame": 0, "events": 0, "logged": -1})
            for tidx in range(len(imgs)):
                n = int(imgs[tidx].shape[0])
                fr, er = probecommon.dropout_plan(seed, step, tidx, n, p_frame, p_events)
                imgs[tidx], ev_a[tidx], ev_b[tidx] = apply_plan_torch(imgs[tidx], ev_a[tidx], ev_b[tidx], fr, er, fill)
                c["rows"] += n
                c["frame"] += int(fr.sum())
                c["events"] += int(er.sum())
            data[DataType.IMAGE], data[DataType.EV_REPR_A], data[DataType.EV_REPR_B] = imgs, ev_a, ev_b
            if step % log_every == 0 and c["logged"] != step:
                c["logged"] = step
                r = max(c["rows"], 1)
                print("[dropout] step {}: {} sample steps, blank frame {} ({:.3f}), zero events {} ({:.3f})".format(
                    step, c["rows"], c["frame"], c["frame"] / r, c["events"], c["events"] / r), flush=True)
            return base.training_step(self, merged, batch_idx)

    return DropoutModule


def train(a, entry, seed, steps, run_dir, dst):
    sys.path.insert(0, ERA_ROOT)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import train as era_train  # ERA-Flex's train.py (read only); sets its thread and torch.load defaults first
    from hydra import compose, initialize_config_dir
    from data.sod import sequences

    init = first_existing(entry.get("init") or [])
    if init is None:
        raise SystemExit("[!] none of the init candidates exists: {}".format(entry.get("init")))
    data = os.path.realpath(entry["data"])
    n_rec = len(sequences(data, "train"))
    if n_rec == 0:
        raise SystemExit("[!] no PKU-DAVIS-SOD training recordings under {}".format(data))
    runs_root = os.path.join(guard.P11_ROOT, "runs")
    rd = os.path.realpath(run_dir)
    if os.environ.get("P11_LOCAL_TEST") != "1" and not rd.startswith(os.path.realpath(runs_root) + os.sep):
        raise SystemExit("[!] run folder {} is not below {}".format(rd, runs_root))
    guard.makedirs(run_dir)
    guard.makedirs(os.path.join(run_dir, "checkpoints"))
    last = os.path.join(run_dir, "checkpoints", "last.ckpt")
    resume = last if os.path.exists(last) else None
    # the design of the run folder: every override except the hardware ones (card and loader workers) and resume
    ov_design = [o for o in hydra_overrides(entry["recipe"], data, init, entry.get("overrides"), steps, seed, a.gpu,
                                            run_dir, a.workers) if not o.startswith("hardware.")]
    ov = hydra_overrides(entry["recipe"], data, init, entry.get("overrides"), steps, seed, a.gpu, run_dir, a.workers,
                         resume=resume)
    with initialize_config_dir(config_dir=os.path.join(ERA_ROOT, "config"), version_base="1.2",
                               job_name="p11_era_dropout"):
        config = compose(config_name="train", overrides=ov)
    if config.model.era.get("recalibrate", False):
        raise SystemExit("[!] model.era.recalibrate is on: the PKU-calibrated EPE constants would be reset")
    record = dict(entry=a.entry, seed=seed, steps=steps, recipe=str(entry["recipe"]), dataset=str(entry["dataset"]),
                  overrides=ov_design, data=data, init=init, init_bytes=os.path.getsize(init),
                  init_sha256=probecommon.sha256_file(init), p_frame=float(entry["p_frame"]),
                  p_events=float(entry["p_events"]), exclusive=bool(entry.get("exclusive", True)),
                  blank_fill=[float(v) for v in probecommon.ERA_BLANK_BGR],
                  stale_schedule=stale_schedule(config.dataset.get("frame_lag_p0", 1.0),
                                                config.dataset.get("max_frame_lag", 0)),
                  train_recordings=n_rec, code_sha256=code_hashes(), era_root=ERA_ROOT, workers=a.workers,
                  export=dst, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if not record["exclusive"]:
        raise SystemExit("[!] the dropout rule is exclusive (never both inputs at one step)")
    rec_path = os.path.join(run_dir, RECORD)
    if os.path.exists(rec_path):
        with open(rec_path, encoding="utf-8") as f:
            old = json.load(f)
        diff = same_design(old, record)
        if diff:
            raise SystemExit("[!] {} was started with another design ({}): move the folder away or use its "
                             "settings".format(run_dir, ", ".join(diff)))
        print("[era-train] resuming {} from {}".format(run_dir, resume or "the start"), flush=True)
    else:
        guard.atomic_write_text(rec_path, json.dumps(record, indent=1, sort_keys=True))
    print("[era-train] {} seed {}: {} steps from {} ({} training recordings), dropout p_frame {} p_events {}".format(
        a.entry, seed, steps, init, n_rec, record["p_frame"], record["p_events"]), flush=True)

    # the steps of ERA-Flex's train.main, with the dropout module in place of train.Module
    era_train.pl.seed_everything(int(config.seed), workers=True)
    era_train.torch.backends.cuda.matmul.allow_tf32 = True
    era_train.torch.backends.cudnn.allow_tf32 = True
    era_train.torch.backends.cudnn.benchmark = bool(config.get("cudnn_benchmark", True))
    era_train.torch.multiprocessing.set_sharing_strategy("file_system")
    era_train.dynamically_modify_inference_config(config)
    era_train.OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    era_train.Module = make_dropout_module(era_train.Module, seed, record["p_frame"], record["p_events"])
    module, datamod, trainer, best = era_train.build(config)
    trainer.fit(module, datamodule=datamod, ckpt_path=config.resume)
    if int(trainer.global_step) < int(steps):
        raise SystemExit("[!] training stopped at step {} of {}; run again to resume".format(trainer.global_step,
                                                                                            steps))
    done = os.path.join(run_dir, "P11_DONE.json")
    if not os.path.exists(done):
        guard.atomic_write_text(done, json.dumps(dict(step=int(trainer.global_step), last=last,
                                                      finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))


def main(argv=None):
    a = parse(argv)
    if a.entry == "era_dsec_hr_ft":
        raise NotImplementedError(DSEC_NOT_WRITTEN)
    entry = load_entry(a.entry, a.config)
    seeds = [int(s) for s in entry.get("seeds") or []]
    if int(a.seed) not in seeds:
        raise SystemExit("[!] seed {} is not among the registered seeds {} of {}".format(a.seed, seeds, a.entry))
    reg_steps = entry.get("max_steps")
    if not reg_steps and not a.max_steps:
        raise SystemExit("[!] {} has no registered max_steps".format(a.entry))
    steps = int(a.max_steps or reg_steps)
    if reg_steps and steps != int(reg_steps):
        print("[era-train] note: {} steps instead of the registered {} (the sidecar records it)".format(
            steps, reg_steps), flush=True)
    run_dir = resolve(entry["run_dir"], a.seed)
    dst = resolve(entry["export"], a.seed)
    if not a.export_only:
        if not registration_frozen():
            raise SystemExit("[!] registration.frozen is false in config/analysis.yaml: training starts only after "
                             "the OSF registration is frozen")
        train(a, entry, int(a.seed), steps, run_dir, dst)
    export(run_dir, dst, steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
