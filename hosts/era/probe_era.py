"""ERA-Det frame-variant probe (PKU-DAVIS-SOD and DSEC-Det), inference only.

Each test recording is streamed with the detector's own recurrent state. ERA-Det's state depends on the events only
(ERA-Flex maxvit_rnn.py:176-183: the fused maps never enter it), so at a probed decision time all frame variants run as
one batch from the same state and the next state is taken from row 0, the synchronous row (first by
p11.schema.VARIANT_PRIORITY). Steps that are not probed advance the state through the event stages only (the same
state as a full forward, without RGB, FPN or head).

Arms (p11.schema.ARMS): sync, lag k, shift (the synchronous frame translated toward each object's earlier position by
its displacement over k frame intervals), the controls shift_rand, shift_cross, shift_away, paste_disp, paste_app, and
two arms that run only on weights fine-tuned in this study with frame and event dropout (a dropout sidecar
<ckpt>.p11_dropout.json, p11.probecommon.check_arms): withheld feeds the blank frame of that training (ERA-Flex
PIXEL_MEAN in BGR order, zero after the normalization), events_withheld feeds the synchronous frame with an all-zero
event tensor at the decision step from the same pre-step state. Released weights were never trained without a frame
or without events, so they run neither arm.

For every ground-truth object at the decision time the head is read at the prediction-blind candidate: the grid cell
that contains the GT centre, on all three levels (p11.candidates.yolox_cells). Boxes are re-decoded in float32 from the
hooked raw regression outputs, probabilities come from the hooked logits.

Base passes (sync, lag k, withheld, events_withheld) run at every decision time, also when no object is readable, as
soon as --dets or --anchors is set. --dets stores the post-NMS detections of every base pass, made by ERA-Flex's own
post-processing at the thresholds of its configuration (confidence 0.1, class-wise NMS 0.45; checked at start).
--anchors (dropout weights only) dumps at every decision time each anchor that the host rule can turn into a detection
in some pass or in any stitched or logit-mixed output (p11.probecommon.AnchorCollector, contract section 3.4);
scripts/anchor_check.py replays them against the stored detections.

Time convention. PKU: decision at frame i, events (t_i - 50 ms, t_i], the protocol frame is i (paired, k = 0).
DSEC: decision at the later image i1 of a labelled pair, events [t_i0, t_i1), the protocol frame is i0 (k = 1).
The sync arm is frame i (PKU) or i1 (DSEC); lag k is frame i - k. The time fraction fed to CTAA (era_flex only) is
the frame's real age over 50 ms, clamped to [0, 1] (--frac age), or the protocol value from the event window; the
withheld and events_withheld rows take the value of the synchronous frame.

Server usage: through scripts/p11.py (STAGE=try / phase0 / pilot / probe), which takes the arguments of each cell from
config/cells.yaml. A manual run goes to a scratch cell and root, never into dumps/ (a cell holds one design; the probe
refuses a cell whose earlier manifest records other arguments):
  cd /root/ERA-Flex && source scripts/autodl/env.sh
  python /root/autodl-tmp/paper11/code/hosts/era/probe_era.py --cell era_pku_manual --dataset pku --recipe sod_era \\
      --ckpt /root/autodl-tmp/flex_runs/sod_era_s0/checkpoints/step=5000.ckpt --data /root/autodl-tmp/PKU_SOD \\
      --out /root/autodl-tmp/paper11/try --max-recs 1 --stride 10 --dets
"""
import argparse
import hashlib
import json
import os
import sys
import time

ERA_ROOT = os.environ.get("ERA_ROOT", "/root/ERA-Flex")
P11_CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ERA_ROOT)
sys.path.append(P11_CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from p11 import assoc, candidates, frames as P11F, guard, plan, probecommon, schema  # noqa: E402

STRIDES = (8, 16, 32)
SKIP_US = 500_000                          # PKU: labels of the first 0.5 s are not evaluated (test_sod.py SKIP_US)
DSEC_MIN_SIDE, DSEC_MIN_DIAG = 10.0, 30.0  # DSEC-Det evaluator filter, half-resolution pixels
# ERA-Flex's own post-processing (config/model/rnndet.yaml L83-L85, models/detection/yolox/postprocess.py): the
# thresholds are read from the configuration at start and must equal these registered values
HOST_CONF, HOST_NMS = 0.1, 0.45


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cell", required=True)
    ap.add_argument("--dataset", choices=("pku", "dsec"), required=True)
    ap.add_argument("--recipe", required=True, help="ERA-Flex recipe: sod_era, era_flex_hr, era_flex, era_flex_no_ctaa")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="dump root; shards go to <out>/<cell>/<recording>.npz")
    ap.add_argument("--recs", default="all", help="comma-separated recording names, or all")
    ap.add_argument("--max-recs", type=int, default=0)
    ap.add_argument("--part", default="0/1", help="i/N: this process takes recordings i, i+N, i+2N, ...")
    ap.add_argument("--stride", type=int, default=1, help="probe every stride-th eligible decision time")
    ap.add_argument("--ks", default="1,2,3,4")
    ap.add_argument("--arms", default="sync,lag,shift",
                    help="comma-separated arms of p11.schema.ARMS; withheld and events_withheld need a dropout "
                         "sidecar next to the checkpoint")
    ap.add_argument("--control-ks", default="2")
    ap.add_argument("--max-variants", type=int, default=plan.DEFAULT["max_variants"])
    ap.add_argument("--batch", type=int, default=32, help="frame variants per forward pass")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers that prepare events (0: in process)")
    ap.add_argument("--frac", choices=("age", "window"), default="age")
    ap.add_argument("--dets", action="store_true",
                    help="store the post-NMS detections of every base pass (sync, lag k, withheld, events_withheld)")
    ap.add_argument("--anchors", action="store_true",
                    help="dump the anchors of every base pass by the host rule (needs --dets and a dropout sidecar)")
    ap.add_argument("--count-only", action="store_true",
                    help="phase 0: labels, tracks and planned variants only; no detector, no events")
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def _identity(x):
    return x


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, np.float64), -60, 60)))


# ----------------------------------------------------------------------------------------------- model and hooks
class Era:
    def __init__(self, args):
        torch.multiprocessing.set_sharing_strategy("file_system")
        try:  # open-file limit up to the hard limit (DataLoader workers pass tensors through files)
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))
        except (ImportError, ValueError, OSError):
            pass
        if args.dataset == "pku":
            from scripts.test_sod import sod_config
            self.cfg = sod_config(args.data, args.recipe)
        else:
            from scripts.benchmark import base_config
            self.cfg = base_config(args.data, args.recipe)
        from data.dsec_utils.class_config import get_dsec_class_spec
        self.class_names = list(get_dsec_class_spec(str(self.cfg.dataset.class_mode)).model_class_names)
        self.k_img = int(self.cfg.dataset.get("image_scale", 1))
        self.nc = int(self.cfg.model.yolox_head.num_classes)
        pp = self.cfg.model.postprocess
        self.conf, self.nms = float(pp.confidence_threshold), float(pp.nms_threshold)
        if abs(self.conf - HOST_CONF) > 1e-9 or abs(self.nms - HOST_NMS) > 1e-9:
            sys.exit(f"[!] ERA-Flex post-processing at confidence {self.conf}, NMS {self.nms}; the registered host "
                     f"rule is {HOST_CONF}, {HOST_NMS} (config/model/rnndet.yaml)")
        self.det = None
        self.prefix = None
        if args.count_only:
            return
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        from models.detection.yolox_extension.models.detector import YoloXDetector
        from models.detection.yolox.postprocess import postprocess
        from scripts.test_sod import load  # drops rgb_pool keys when the model has no pool (benchmark.load does not)
        from utils.padding import InputPadderFromShape
        self.postprocess = postprocess
        self.det = YoloXDetector(self.cfg.model)
        self.prefix = load(self.det, args.ckpt)
        self.dev = torch.device("cuda", 0)
        self.det = self.det.to(self.dev).eval()
        self.in_hw = tuple(int(v) for v in self.cfg.model.rvt_block.in_res_hw)
        self.pad = InputPadderFromShape(self.in_hw)
        self.era = self.det.era is not None
        self.raw = {}
        h = self.det.yolox_head
        for name, mods in (("cls", h.cls_preds), ("obj", h.obj_preds), ("reg", h.reg_preds)):
            for lv, m in enumerate(mods):
                m.register_forward_hook(lambda mod, i, o, key=(name, lv): self.raw.__setitem__(key, o.detach().float()))

    @staticmethod
    def _rep(prev, K):
        if prev is None:
            return None
        return tuple([(hh.repeat(K, 1, 1, 1), cc.repeat(K, 1, 1, 1)) for hh, cc in s] for s in prev)

    @staticmethod
    def row(states, r=0):
        return tuple([(hh[r:r + 1].clone(), cc[r:r + 1].clone()) for hh, cc in s] for s in states)

    @staticmethod
    def state_diff(a, b):
        return max(float((x.float() - y.float()).abs().max()) for sa, sb in zip(a, b)
                   for (h1, c1), (h2, c2) in zip(sa, sb) for x, y in ((h1, h2), (c1, c2)))

    @torch.inference_mode()
    def warm(self, ea, eb, prev):
        """Advance the event-only recurrent state by one step (the state a full forward would give)."""
        n = len(self.det.rvt_block)
        pa, pb = prev if prev is not None else (None, None)
        pa, pb = pa or [None] * n, pb or [None] * n
        sa, sb, xa, xb = [], [], ea, eb
        with torch.autocast("cuda", dtype=torch.float16):
            for i, stage in enumerate(self.det.rvt_block):
                xa, s1 = stage.forward_events(xa, pa[i], None)
                xb, s2 = stage.forward_events(xb, pb[i], None)
                sa.append(s1)
                sb.append(s2)
        return (sa, sb)

    @torch.inference_mode()
    def run(self, ea, eb, imgs, prev, frac, ev_mask=None):
        """imgs (K, 3, kH, kW) BGR on the GPU, uint8 or float32 (a chunk with the blank frame); frac (K,) or None;
        ev_mask (K,) float32 on the GPU or None: row r receives both event tensors times ev_mask[r] (0 for an
        events_withheld row, which then sees all-zero events from the same pre-step state).

        Returns the decoded output (K, A, 5 + nc) float32, raw head maps and router maps as numpy, grid sizes, and the
        new states of all K rows.
        """
        K = imgs.shape[0]
        self.raw.clear()
        xa, xb = ea.repeat(K, 1, 1, 1), eb.repeat(K, 1, 1, 1)
        if ev_mask is not None:
            m = ev_mask.view(K, 1, 1, 1).to(dtype=xa.dtype)
            xa, xb = xa * m, xb * m
        with torch.autocast("cuda", dtype=torch.float16):
            feats, _, new, aux = self.det.forward_backbone(
                xa, imgs, self._rep(prev, K), x_b=xb,
                frac=frac if self.era else None, return_losses=True, collect_aux=self.era)
            out = self.det.forward_detect(feats)
        out = out.float().clone()
        raw = {k: v.cpu().numpy() for k, v in self.raw.items()}
        gr = None
        if self.era and aux is not None:
            gr = [(0.5 * (aux[0][l + 1]["g"][:, 0].float() + aux[1][l + 1]["g"][:, 0].float())).cpu().numpy()
                  for l in range(3)]
        del aux, feats
        hw = [(int(a), int(b)) for a, b in self.det.yolox_head.hw]
        return out, raw, gr, hw, new


def read_candidate(raw, gr, hw, v, gt_box):
    """Readout at the GT-centre cells for batch row v: boxes (L,4) cx cy w h, obj (L,), cls (L,C), gR (L,)."""
    cells, primary = candidates.yolox_cells(gt_box, hw, STRIDES)
    L = len(cells)
    C = raw[("cls", 0)].shape[1]
    box = np.zeros((L, 4), np.float32)
    obj = np.zeros(L, np.float32)
    cls = np.zeros((L, C), np.float32)
    g = np.full(L, np.nan, np.float32)
    for lv, gy, gx, _ in cells:
        st = STRIDES[lv]
        tx, ty, tw, th = (float(x) for x in raw[("reg", lv)][v, :, gy, gx])
        box[lv] = ((tx + gx) * st, (ty + gy) * st, np.exp(min(tw, 20.0)) * st, np.exp(min(th, 20.0)) * st)
        obj[lv] = _sigmoid(raw[("obj", lv)][v, 0, gy, gx])
        cls[lv] = _sigmoid(raw[("cls", lv)][v, :, gy, gx])
        if gr is not None:
            g[lv] = gr[lv][v, gy, gx]
    return cells, primary, box, obj, cls, g


def decode_anchors(raw, v, hw, strides=STRIDES):
    """Every anchor of batch row v from the hooked raw maps, in the order of YOLOX's flattened output (levels
    concatenated, cells row-major, flat index offset + gy * W + gx): boxes (A, 4) cx cy w h re-decoded from the float32
    raw regression as (t + g) s and exp(min(t, 20)) s (unclipped, evaluation grid; the arithmetic of read_candidate,
    stored as float32), objectness logits (A,) and class logits (A, C), float32."""
    boxes, objs, clss = [], [], []
    for lv, (gh, gw) in enumerate(hw):
        st = float(strides[lv])
        reg = np.asarray(raw[("reg", lv)][v], dtype=np.float64)  # (4, gh, gw)
        gy, gx = np.meshgrid(np.arange(gh, dtype=np.float64), np.arange(gw, dtype=np.float64), indexing="ij")
        b = np.stack([(reg[0] + gx) * st, (reg[1] + gy) * st,
                      np.exp(np.minimum(reg[2], 20.0)) * st, np.exp(np.minimum(reg[3], 20.0)) * st], -1)
        boxes.append(b.reshape(-1, 4))
        objs.append(np.asarray(raw[("obj", lv)][v, 0], dtype=np.float32).reshape(-1))
        c = np.asarray(raw[("cls", lv)][v], dtype=np.float32)
        clss.append(c.reshape(c.shape[0], -1).T)
    return (np.concatenate(boxes).astype(np.float32), np.ascontiguousarray(np.concatenate(clss), dtype=np.float32),
            np.concatenate(objs).astype(np.float32))


def anchor_grid(hw, in_hw, frame_hw, img_hw, strides=STRIDES):
    """meta["anchor_grid"] of a YOLOX head: strides, grid_hw, level_offsets (start of each level plus the total),
    input_hw (the padded event input whose pixel grid the boxes use), frame_hw (frame fed) and img_hw (evaluation
    grid)."""
    n = [int(h) * int(w) for h, w in hw]
    return {"strides": [int(s) for s in strides[:len(hw)]], "grid_hw": [[int(h), int(w)] for h, w in hw],
            "level_offsets": [int(x) for x in np.concatenate([[0], np.cumsum(n)])],
            "input_hw": [int(in_hw[0]), int(in_hw[1])], "frame_hw": [int(frame_hw[0]), int(frame_hw[1])],
            "img_hw": [int(img_hw[0]), int(img_hw[1])]}


# ----------------------------------------------------------------------------------------------- frame variants
def to_np(img_t):
    return img_t.permute(1, 2, 0).numpy()


def to_t(img_np):
    return torch.from_numpy(np.ascontiguousarray(img_np)).permute(2, 0, 1)


def make_frame(v, sync_np, get_frame, k_img, blank=None):
    """HWC frame of variant v (uint8; float32 for the blank frame) and the shift actually applied (evaluation pixels);
    None if a paste fails."""
    arm = v["arm"]
    if arm == "sync":
        return sync_np, (0.0, 0.0)
    if arm == "events_withheld":  # the synchronous frame; Era.run zeroes the events of this row
        return sync_np, (0.0, 0.0)
    if arm == "withheld":  # the blank frame of the dropout fine-tune (p11.probecommon.blank_frame)
        if blank is None:
            raise ValueError("withheld arm without a blank frame (the weights carry no dropout sidecar)")
        return blank, (0.0, 0.0)
    if arm == "lag":
        return get_frame(v["frame_index"]), (0.0, 0.0)
    if arm in ("shift", "shift_rand", "shift_cross", "shift_away"):
        return P11F.translate(sync_np, v["shift"][0], v["shift"][1], scale=(k_img, k_img))
    if arm in ("paste_disp", "paste_app"):
        stale = get_frame(v["stale_index"])
        fn = P11F.paste_displacement if arm == "paste_disp" else P11F.paste_appearance
        return fn(sync_np, stale, v["paste"]["box_now"], v["paste"]["box_old"], scale=(k_img, k_img),
                  disp=v["paste"].get("disp")), (0.0, 0.0)
    raise ValueError(arm)


def stack_frames(frames_np):
    """(K, 3, kH, kW) tensor of HWC frames: float32 when any frame is not uint8 (the blank frame; uint8 values convert
    to float32 exactly, so the other rows are unchanged), else uint8."""
    if any(f.dtype != np.uint8 for f in frames_np):
        return torch.stack([to_t(np.asarray(f, dtype=np.float32)) for f in frames_np])
    return torch.stack([to_t(f) for f in frames_np])


# ----------------------------------------------------------------------------------------------- recordings
class PKURecording:
    """One PKU-DAVIS-SOD test recording through ERA-Flex's SODSequence (paired protocol: frame lag 0, stride 1)."""

    def __init__(self, era, seq_dir, cond, workers):
        from data.sod import SODSequence
        # skip_us = 0 keeps every label (earlier positions inside the first 0.5 s are needed for the shift vectors);
        # the 0.5 s rule of the evaluation is applied to the decision times (eligible)
        self.dp = SODSequence(seq_dir, cond, sequence_length=11, mode="stream", image_scale=era.k_img,
                              window_us=50_000, high_window_ratio=0.5, high_window_seed=42, train=False, skip_us=0)
        self.dir, self.name, self.condition, self.workers = seq_dir, self.dp.name, cond, workers
        self.fh = None
        self.frame_us = self.dp.frame_t.astype(np.int64)
        self.lab_frames = [i for i in range(self.dp.n) if self.dp.labeled[i] and len(self.dp.boxes[i])]
        self.label_us = self.frame_us[self.lab_frames]
        self.boxes = [self.dp.boxes[i][:, 1:5].astype(np.float32) for i in self.lab_frames]
        self.cls = [self.dp.boxes[i][:, 0].astype(np.int64) for i in self.lab_frames]
        self.tracks = None
        self.evalf = [np.ones(len(b), np.int8) for b in self.boxes]  # every PKU label is evaluated
        self.track_source = "assoc"
        self.img_hw = (self.dp.H, self.dp.W)
        self.t_ref = 0 if self.frame_us[0] < 1_000_000 else int(self.frame_us[0])  # as SODSequence's skip_us
        self.step_frames = set(range(self.dp.n))
        self.protocol_k = 0

    def eligible(self, i):
        return int(self.frame_us[i]) - self.t_ref > SKIP_US

    def frame(self, j):
        if j < 0:
            raise IndexError(j)
        if self.fh is None:  # opened lazily, after the DataLoader workers have forked
            import h5py
            self.fh = h5py.File(os.path.join(self.dir, "frames.h5"), "r")
        return to_np(self.dp._image(self.fh, j))

    def steps(self):
        """Yield (frame index i, events A, events B, window A, synchronous frame tensor) in stream order."""
        from torch.utils.data import DataLoader
        from data.utils.types import DataType as DT
        loader = DataLoader(self.dp, batch_size=None, shuffle=False, num_workers=self.workers,
                            collate_fn=_identity, prefetch_factor=2 if self.workers > 0 else None)
        for idx, s in enumerate(loader):
            for t in range(self.dp.L):
                i = self.dp.starts[idx] + t
                if i >= self.dp.n:
                    break
                yield i, s[DT.EV_REPR_A][t], s[DT.EV_REPR_B][t], s[DT.EV_WINDOW_A][t], s[DT.IMAGE][t]

    def close(self):
        if self.fh is not None:
            self.fh.close()


class DSECRecording:
    """One DSEC-Det test sequence through ERA-Flex's DSEC stream: steps are consecutive labelled pairs (i0, i1)."""

    def __init__(self, era, base, seq, workers):
        from data.dsec_utils.dsec_data import DSEC
        d = era.cfg.dataset
        dual = d.flexfuse.dual_frequency
        self.base, self.seq, self.name, self.workers = base, seq, seq, workers
        self.ds = DSEC(base, sequence_name=seq, sequence_length=int(d.sequence_length),
                       min_bbox_diag=float(d.min_bbox_diag), min_bbox_height=float(d.min_bbox_height), num_us=-1,
                       high_window_ratio=float(dual.high_window_ratio), high_window_seed=int(dual.inference_seed),
                       class_mode=str(d.class_mode))
        self.frame_us = np.asarray(self.ds.image_timestamps, dtype=np.int64)
        self.pairs = np.asarray(self.ds.image_index_pairs, dtype=np.int64).reshape(-1, 2)
        self.step_frames = set(int(x) for x in self.pairs[:, 1])
        # labels of every image (not only those of the pairs) with every box of the dataset's own mask: earlier
        # positions are needed for the shift vectors. evalf flags the boxes the DSEC-Det evaluator keeps (side >= 10,
        # diagonal >= 30); only those are probed, the others serve as earlier positions
        self.lab_frames, self.boxes, self.cls, self.tracks, self.evalf = [], [], [], [], []
        for i in range(len(self.frame_us)):
            try:
                tr = base.get_tracks(i, mask=self.ds.gt_mask, directory_name=seq)
            except IndexError:
                continue
            if len(tr) == 0:
                continue
            det = self.ds._preprocess_detections(tr)
            if len(det) == 0:
                continue
            x, y, w, h = (np.asarray(det[f], np.float32) for f in ("x", "y", "w", "h"))
            keep = (w >= DSEC_MIN_SIDE) & (h >= DSEC_MIN_SIDE) & (np.sqrt(w ** 2 + h ** 2) >= DSEC_MIN_DIAG)
            self.lab_frames.append(i)
            self.boxes.append(np.stack([x, y, x + w, y + h], 1))
            self.cls.append(np.asarray(det["class_id"], np.int64))
            self.tracks.append(np.asarray(det["track_id"], np.int64))
            self.evalf.append(keep.astype(np.int8))
        self.label_us = self.frame_us[self.lab_frames]
        self.img_hw = (self.ds.crop_height // self.ds.scale, self.ds.width // self.ds.scale)
        self.track_source = "given"
        self.protocol_k = 1

    def eligible(self, i):
        return True

    def frame(self, j):
        if j < 0:
            raise IndexError("negative frame index on a memory map would wrap around")
        return to_np(self.ds._preprocess_image(self.base.get_image(j, directory_name=self.seq)))

    def steps(self):
        from torch.utils.data import DataLoader
        from data.utils.types import DataType as DT
        loader = DataLoader(self.ds, batch_size=None, shuffle=False, num_workers=self.workers,
                            collate_fn=_identity, prefetch_factor=2 if self.workers > 0 else None)
        for idx, s in enumerate(loader):
            for t in range(self.ds.sequence_length):
                n = self.ds.start_indices[idx] + t
                if n >= self.ds.stop_indices[idx]:
                    break
                i1 = int(self.pairs[n][1])
                assert int(s[DT.TIMESTAMP][t]) == int(self.frame_us[i1]), (self.name, n, i1)
                yield i1, s[DT.EV_REPR_A][t], s[DT.EV_REPR_B][t], s[DT.EV_WINDOW_A][t], None

    def close(self):
        pass


def recordings(era, args):
    """Yield (factory, name) for the test recordings of the dataset, in the evaluation order."""
    if args.dataset == "pku":
        from data.sod import sequences
        for seq_dir, cond in sequences(args.data, "test"):
            yield (lambda sd=seq_dir, c=cond: PKURecording(era, sd, c, args.workers)), os.path.basename(seq_dir)
    else:
        from pathlib import Path
        from data.dsec_utils.dsec_det.dataset import DSECDet
        from data.dsec_utils.dsec_det.io import yaml_file_to_dict
        split_cfg = yaml_file_to_dict(Path(ERA_ROOT) / "data/dsec_utils/dsec_split.yaml")
        base = DSECDet(root=Path(args.data), split="test", sync="back", split_config=split_cfg,
                       image_scale=era.k_img)
        for seq in split_cfg["test"]:
            yield (lambda s=seq: DSECRecording(era, base, s, args.workers)), seq


# ----------------------------------------------------------------------------------------------- one recording
def decisions(rec, kmax, stride):
    """{frame index: label index} of the probed decision times."""
    dec = {}
    for li, f in plan.decision_times(rec.label_us, rec.frame_us, kmax, skip_first_us=0, stride=1, tol_us=2_000):
        if rec.lab_frames[li] == f and f in rec.step_frames and rec.eligible(f) and rec.evalf[li].any():
            dec[f] = li
    keep = sorted(dec)[::max(1, stride)]
    return {f: dec[f] for f in keep}


def probe_recording(era, rec, args, cfg_plan, run):
    """run: settings of the whole run (sidecar, blank values, host_post, base passes, anchor rule, stored arms)."""
    ks = list(cfg_plan["ks"])
    lab = schema.make_labels(rec.label_us, rec.boxes, rec.cls, rec.tracks, frame_us=rec.frame_us)
    lab["frame_idx"] = np.asarray(rec.lab_frames, dtype=np.int32)  # frame index of each label time
    lab["eval"] = np.concatenate(rec.evalf).astype(np.int8) if rec.evalf else np.zeros(0, np.int8)
    tracks = lab["track"]
    if rec.track_source == "assoc":
        # PKU has no track ids: lab_track stays -1 and the analysis associates (p11.analysis.recording_tracks); the
        # shift arms need earlier positions now, from the same function with the same defaults (lab_track_probe)
        tracks = lab["track_probe"] = assoc.associate(lab["us"], lab["t_idx"], lab["box"], lab["cls"])
    tindex = plan.TrackIndex(lab["t_idx"], tracks, lab["box"])
    dec = decisions(rec, max(ks), args.stride)
    # 1 for the label times probed in this run (phase 0 reads it from count-only shards)
    lab["decision"] = np.zeros(len(rec.label_us), np.int8)
    lab["decision"][list(dec.values())] = 1
    meta = dict(img_hw=list(rec.img_hw), plan_hw=list(rec.img_hw),
                frame_interval_us=int(np.median(np.diff(rec.frame_us))),
                class_names=era.class_names, strides=list(STRIDES), num_levels=3, host="era", recipe=args.recipe,
                ckpt=args.ckpt, weights_prefix=era.prefix, dataset=args.dataset, mode="step", fill="edge",
                frac=args.frac, track_source=rec.track_source, image_scale=era.k_img, protocol_k=rec.protocol_k,
                decision_count=len(dec), stride=args.stride, ks=ks, condition=getattr(rec, "condition", None),
                plan=cfg_plan, stored_arms=run["stored_arms"], dropout=run["sidecar"],
                blank_frame=run["blank_values"], host_post=run["host_post"], count_only=bool(args.count_only))
    w = schema.ShardWriter(args.cell, rec.name, num_classes=era.nc, num_levels=3, meta=meta)
    # flat per-arm keys (planned_, dropped_ from p11.plan; run_, paste_none_ here) beside these totals
    logs = dict(variants=0, forwards=0, rows=0, dropped=0, no_track=0, no_now=0, small_disp=0, border=0,
                no_readable=0, paste_none=0)
    # base passes run also without a readable object when their detections or anchors are stored
    run_empty = bool(args.dets or args.anchors)

    def plan_at(i, li):
        rows = np.nonzero((lab["t_idx"] == li) & (lab["eval"] == 1))[0]  # evaluated objects only
        variants, vlog = plan.build_variants(rec.name, li, i, rec.label_us, rec.frame_us, lab["row"][rows],
                                             lab["box"][rows], tracks[rows], tindex, rec.img_hw, cfg_plan)
        for k_, v_ in vlog.items():
            logs[k_] = logs.get(k_, 0) + v_
        return {int(lab["row"][g]): int(g) for g in rows}, variants  # label row at li -> index into lab_*

    if args.count_only:
        for i, li in dec.items():
            plan_at(i, li)
        return w, lab, logs

    prev, checked, collector, blank = None, False, None, None
    for i, ea_c, eb_c, win, sync_t in rec.steps():
        ea = era.pad.pad_tensor_ev_repr(ea_c[None].to(era.dev, non_blocking=True).float())
        eb = era.pad.pad_tensor_ev_repr(eb_c[None].to(era.dev, non_blocking=True).float())
        if i not in dec:
            prev = era.warm(ea, eb, prev)
            continue
        li = dec[i]
        rowpos, variants = plan_at(i, li)
        sync_np = to_np(sync_t) if sync_t is not None else rec.frame(i)
        if blank is None and run["sidecar"] is not None and "withheld" in cfg_plan["arms"]:
            blank = probecommon.blank_frame(run["sidecar"], sync_np.shape[:2])  # float32 BGR fill, frame size
        built = []
        for v in variants:
            if not v["rows"] and not run_empty:
                continue  # nothing to read and nothing to store
            img, applied = make_frame(v, sync_np, rec.frame, era.k_img, blank)
            if img is None:
                logs["paste_none"] += 1
                probecommon.log_add(logs, "paste_none", v["arm"], v["k"])
                continue
            fidx = v["frame_index"] if v["arm"] == "lag" else i
            built.append((v, img, applied, fidx, int(rec.frame_us[i]) - int(rec.frame_us[fidx])))
        if not built:
            prev = era.warm(ea, eb, prev)
            continue
        # every variant has the rows of the synchronous one or a subset, so sync is built whenever anything is
        if built[0][0]["arm"] != "sync":
            raise RuntimeError(f"{rec.name} t_idx {li}: row 0 is {built[0][0]['arm']}, not sync (its state is carried)")
        if collector is not None:
            collector.begin(li)
        new_state = None
        for b0 in range(0, len(built), max(1, args.batch)):
            chunk = built[b0:b0 + args.batch]
            imgs = stack_frames([x[1] for x in chunk]).to(era.dev, non_blocking=True)
            mask_np = probecommon.event_mask([x[0] for x in chunk])
            ev_mask = None if bool(np.all(mask_np == 1.0)) else torch.from_numpy(mask_np).to(era.dev)
            frac = None
            if era.era:
                if args.frac == "age":
                    frac = torch.tensor([min(1.0, max(0.0, x[4] / 50_000.0)) for x in chunk], device=era.dev)
                else:
                    frac = era.det.era.time_fraction(win, era.dev).reshape(-1)[:1].repeat(len(chunk))
            out, raw, gr, hw, new = era.run(ea, eb, imgs, prev, frac, ev_mask)
            logs["forwards"] += 1
            if new_state is None:
                new_state = era.row(new, 0)
                if not checked:
                    # once per recording: rows with the decision window's events share the new state (rows with
                    # zeroed events differ by design), and warm() gives the same state
                    last = int(np.nonzero(mask_np == 1.0)[0][-1])
                    logs["state_rows_maxdiff"] = era.state_diff(era.row(new, last), new_state)
                    logs["state_warm_maxdiff"] = era.state_diff(era.warm(ea, eb, prev), new_state)
                    checked = True
            if args.anchors and collector is None:
                collector = probecommon.AnchorCollector(w, run["passes"], run["rule"],
                                                        anchor_grid(hw, era.in_hw, sync_np.shape[:2], rec.img_hw))
                collector.begin(li)
            for vi, (v, _, applied, fidx, _) in enumerate(chunk):
                logs["variants"] += 1
                k = int(v["k"])
                probecommon.log_add(logs, "run", v["arm"], k)
                frame_us = -1 if v["arm"] == "withheld" else int(rec.frame_us[fidx])
                for r in v["rows"]:
                    lr = rowpos[r]
                    gt = lab["box"][lr]
                    cells, prim, box, obj, cls, g = read_candidate(raw, gr, hw, vi, gt)
                    w.add(cls[prim], box_all=box, obj_all=obj, cls_all=cls,
                          t_idx=li, t_us=int(rec.frame_us[i]), obj=int(lab["row"][lr]), arm=schema.ARMS[v["arm"]],
                          k=k, frame_us=frame_us, ref_us=int(rec.frame_us[i - k]) if k > 0 else -1,
                          shift=applied, cand=int(cells[prim][3]), cand_level=int(prim), box=box[prim],
                          objness=float(obj[prim]), gR=float(g[prim]))
                    logs["rows"] += 1
                if v["arm"] not in schema.BASE_ARMS:
                    continue
                if args.dets:
                    det = era.postprocess(out[vi:vi + 1].clone(), num_classes=era.nc,
                                          confidence_threshold=era.conf, nms_threshold=era.nms)[0]
                    if det is not None and len(det):
                        d = det.float().cpu().numpy()
                        # score: the class confidence, by which ERA-Flex's evaluators rank boxes
                        # (utils/evaluation/dsec.py frame_arrays and to_prophesee)
                        w.add_dets(li, d[:, :4], d[:, 5], d[:, 6].astype(int), arm=v["arm"], k=k)
                    else:
                        w.add_dets(li, np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), arm=v["arm"], k=k)
                if collector is not None:
                    a_box, a_cls, a_obj = decode_anchors(raw, vi, hw)
                    collector.add_pass(v["arm"], k, a_box, a_cls, a_obj)
        if collector is not None:
            collector.end()
        prev = new_state
    return w, lab, logs


# ----------------------------------------------------------------------------------------------- main
def run_settings(args, ks):
    """Dropout sidecar, permitted arms, base passes and the checks of the arguments that need no model."""
    try:
        sidecar = probecommon.read_sidecar(args.ckpt)
    except (ValueError, OSError) as e:
        sys.exit(f"[!] {probecommon.sidecar_path(args.ckpt)} is not a valid dropout sidecar: {e}")
    arms = probecommon.check_arms(args.arms.split(","), "era", sidecar)
    if args.anchors and not args.dets:
        sys.exit("[!] --anchors needs --dets: the anchor replay check compares the anchors with the stored detections")
    if args.anchors and sidecar is None:
        sys.exit("[!] --anchors runs only on weights with a dropout sidecar (cells with a trained withheld path)")
    passes = schema.canonical_passes(arms, ks, "step")
    if args.max_variants < len(passes):
        sys.exit(f"[!] --max-variants {args.max_variants} is below the {len(passes)} base passes of this cell")
    blank_values = None
    if sidecar is not None:
        bf = sidecar["blank_frame"]
        if bf.get("kind") != "fill" or str(bf.get("channel_order", "BGR")) != "BGR":
            sys.exit(f"[!] the sidecar's blank frame is {bf}; ERA-Det feeds a BGR fill (ERA_BLANK_BGR)")
        blank_values = [float(x) for x in bf["values"]]
        if max(abs(a - b) for a, b in zip(blank_values, probecommon.ERA_BLANK_BGR)) > 1e-6:
            print(f"[era] note: the sidecar's blank frame {blank_values} differs from ERA_BLANK_BGR "
                  f"{list(probecommon.ERA_BLANK_BGR)}; the sidecar's values are used (those of the training)",
                  flush=True)
    return sidecar, arms, passes, blank_values


def main():
    args = parse()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    part_i, part_n = (int(x) for x in args.part.split("/"))
    ks = tuple(int(k) for k in args.ks.split(",") if k)
    sidecar, arms, passes, blank_values = run_settings(args, ks)
    era = Era(args)
    cfg_plan = dict(plan.DEFAULT, ks=ks, arms=arms,
                    control_ks=tuple(int(k) for k in args.control_ks.split(",") if k),
                    max_variants=int(args.max_variants),
                    # shift vectors on the frame-pixel grid, so every translation is exact (no resampling)
                    quant_px=1.0 / era.k_img,
                    min_box_px=5.0 if args.dataset == "pku" else DSEC_MIN_SIDE)
    rule = probecommon.anchor_rule("yolox", era.conf, era.nms)
    run = dict(sidecar=sidecar, blank_values=blank_values, passes=passes, rule=rule,
               stored_arms=[[schema.arm_code(a), int(k)] for a, k in passes] if args.dets else [],
               host_post=dict(conf=era.conf, nms=era.nms, cmp=">=", score="obj*cls_max", stored_score="cls_conf"))
    outdir = guard.makedirs(os.path.join(args.out, args.cell))
    with open(__file__, "rb") as f:
        code_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    st = os.stat(args.ckpt)
    ckpt_sha = probecommon.sha256_file(args.ckpt) if sidecar is not None else None  # weights trained in this study
    side_sha = probecommon.sidecar_sha256(args.ckpt)
    # one design per cell: everything that changes rows, detections or anchors (not recs, part, gpu, batch, workers)
    signature = probecommon.json_signature(
        host="era", dataset=args.dataset, recipe=args.recipe, ckpt=os.path.realpath(args.ckpt), ckpt_bytes=st.st_size,
        ckpt_sha256=ckpt_sha, data=os.path.realpath(args.data), frac=args.frac, stride=args.stride, mode="step",
        count_only=bool(args.count_only), dets=bool(args.dets), anchors=bool(args.anchors), plan=cfg_plan,
        stored_arms=run["stored_arms"], anchor_rule=rule if args.anchors else None, host_post=run["host_post"],
        sidecar_sha256=side_sha, blank_frame=blank_values, precision="autocast_fp16")
    probecommon.check_cell(outdir, signature, "era")
    manifest = dict(args=vars(args), torch=torch.__version__, adapter_sha256=code_hash, plan=cfg_plan,
                    ckpt_size=st.st_size, ckpt_mtime=int(st.st_mtime), ckpt_sha256=ckpt_sha, weights_prefix=era.prefix,
                    sidecar=sidecar, sidecar_sha256=side_sha, stored_arms=run["stored_arms"],
                    host_post=run["host_post"], started=time.strftime("%Y-%m-%d %H:%M:%S"), host="era",
                    signature=signature)
    guard.atomic_write_text(
        os.path.join(outdir, f"manifest_{time.strftime('%Y%m%d_%H%M%S')}_p{part_i}_{os.getpid()}.json"),
        json.dumps(manifest, indent=1, default=str))
    want = None if args.recs == "all" else set(args.recs.split(","))
    done = 0
    for n, (make, name) in enumerate(recordings(era, args)):
        if want is not None and name not in want:
            continue
        if n % part_n != part_i:
            continue
        if args.max_recs and done >= args.max_recs:
            break
        path = os.path.join(outdir, f"{name}.npz")
        if os.path.exists(path):
            print(f"[era] {name}: shard exists, skipped", flush=True)
            done += 1
            continue
        t0 = time.time()
        rec = make()
        try:
            w, lab, logs = probe_recording(era, rec, args, cfg_plan, run)
        finally:
            rec.close()
        w.meta["log"] = logs
        w.meta["seconds"] = round(time.time() - t0, 1)
        guard.atomic_save_npz(path, **w.arrays(lab))
        done += 1
        print(f"[era] {name}: {len(w)} rows, {w.meta['decision_count']} decisions, {time.time() - t0:.0f} s, "
              f"log {json.dumps(logs)}", flush=True)
    print(f"[era] finished {args.cell} part {args.part}: {done} recordings", flush=True)


if __name__ == "__main__":
    main()
