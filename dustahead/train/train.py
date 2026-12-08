"""Training loop: AdamW + cosine schedule, mixed precision, early stopping on validation station CSI.

Two optional extras, both read from cfg["train"]:
  init_from   path of a checkpoint whose weights initialise the model (fine-tuning: continue from a trained run at a
              lower learning rate instead of starting from random weights). The optimiser state is NOT restored.
  init_unet_from  path of a train/pretrain.py checkpoint: the U-Net (sky branch) starts from self-supervised
              masked-reconstruction weights; the output head and the gate start fresh.
  ema_decay   > 0 keeps an Exponential Moving Average (EMA) of the weights, theta_ema <- d * theta_ema + (1 - d) * theta
              after every optimiser step. The EMA copy is what is validated and saved: averaging along the trajectory
              lands in a flatter, better-calibrated minimum than the last noisy SGD iterate (Polyak averaging).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..eval.metrics import station_scores
from ..models import build_model
from .dataset import DustDataset
from .losses import DustLoss


def seed_all(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    ps, ys = [], []
    for b in loader:
        x = b["x"].to(device)
        p = model(x)
        B, L, H, W = p.shape
        i, j = b["st_ij"][..., 0].to(device), b["st_ij"][..., 1].to(device)
        bb = torch.arange(B, device=device)[:, None].expand_as(i)
        ps.append(p[bb, :, i, j].cpu().numpy())
        ys.append(b["st_y"].numpy())
    p, y = np.concatenate(ps).reshape(-1, ps[0].shape[-1]), np.concatenate(ys).reshape(-1, ys[0].shape[-1])
    out = {}
    for l in range(p.shape[1]):
        r = station_scores(p[:, l], y[:, l], threshold)
        # model selection uses the best threshold (rare positives sit below 0.5 early on); 05_evaluate reports both
        best = max(((station_scores(p[:, l], y[:, l], t)["csi"], t) for t in np.arange(0.05, 0.96, 0.05)),
                   key=lambda z: (-1 if np.isnan(z[0]) else z[0]))
        r["csi_best"], r["thr_best"] = float(best[0]), float(best[1])
        out[f"lead{l}"] = r
    return out


def freeze_except(model: torch.nn.Module, prefixes) -> list:
    """train.trainable: train ONLY the parameters whose name starts with one of `prefixes` (e.g. "gate." and
    "unet.head."), freeze the rest. This is the small-model counterpart of parameter-efficient fine-tuning such as
    LoRA (Low-Rank Adaptation): the pretrained body keeps its weights and only a few thousand weights adapt, which
    is a strong regulariser when labels are scarce. Returns the batch-normalisation layers that are fully frozen, so
    the training loop can keep them in evaluation mode (otherwise their running statistics would still drift)."""
    prefixes = tuple(prefixes)
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith(prefixes)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError(f"train.trainable {prefixes} matches no parameter")
    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
            and not any(p.requires_grad for p in m.parameters())]


@torch.no_grad()
def load_partial(model: torch.nn.Module, sd: dict) -> int:
    """Load a state dict whose first convolution may have FEWER input channels than the model (new input
    channels appended at the end). The old weights fill the leading input slots and the new slots start at
    zero, so the warm-started model computes exactly what the checkpoint did until the new channels are
    learned. Returns the number of widened tensors. Everything else must match exactly."""
    own = model.state_dict()
    widened = 0
    for k, v in sd.items():
        if k not in own:
            continue
        if k.endswith("idx"):                 # channel-index buffers belong to the model being built, not the checkpoint
            continue
        if own[k].shape == v.shape:
            own[k].copy_(v)
        elif own[k].dim() == 4 and own[k].shape[0] == v.shape[0] and own[k].shape[2:] == v.shape[2:] and own[k].shape[1] > v.shape[1]:
            own[k].zero_()
            own[k][:, :v.shape[1]].copy_(v)
            widened += 1
        else:
            raise ValueError(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(own[k].shape)}")
    model.load_state_dict(own)
    return widened


class EMA:
    """Exponential moving average of a model's parameters and buffers, kept on a deep copy of the model."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):   # BatchNorm running stats: track, do not average
            e.copy_(b)


def train(cfg: dict, model_name: str | None = None, run_dir: str | Path | None = None, max_epochs: int | None = None,
          device: str | None = None) -> Path:
    T = cfg["train"]
    seed_all(T["seed"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    name = model_name or cfg["model"]["name"]
    run_dir = Path(run_dir or Path(cfg["paths"]["runs"]) / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    tr = DustDataset(cfg["paths"]["samples"], "train", tuple(T["crop"]), T["seed"], cfg=cfg)
    va = DustDataset(cfg["paths"]["samples"], "val", limit=T.get("val_max_samples"), cfg=cfg)   # per-epoch subset; 05_evaluate uses all
    sw = tr.sampler_weights(T.get("pos_oversample", 8.0))
    sampler = None if sw is None else WeightedRandomSampler(sw, num_samples=len(tr), replacement=True,
                                                            generator=torch.Generator().manual_seed(T["seed"]))
    print(f"train {len(tr)} samples ({'positive-aware sampling' if sampler is not None else 'uniform'}), val {len(va)} samples", flush=True)
    dl_tr = DataLoader(tr, T["batch_size"], shuffle=sampler is None, sampler=sampler, num_workers=T["num_workers"],
                       drop_last=False, pin_memory=device == "cuda")
    dl_va = DataLoader(va, T["batch_size"], num_workers=T["num_workers"])

    model = build_model(cfg, name).to(device)
    if T.get("init_from"):
        ck0 = torch.load(T["init_from"], map_location=device, weights_only=False)
        n_partial = load_partial(model, ck0["model"])
        print(f"initialised from {T['init_from']} (epoch {ck0.get('epoch')}, {ck0.get('name')}; "
              f"{n_partial} tensor(s) widened for new input channels)", flush=True)
    if T.get("init_unet_from"):            # self-supervised pre-training of the sky branch (train/pretrain.py)
        from .pretrain import load_pretrained_unet
        n_pre = load_pretrained_unet(model, T["init_unet_from"], device)
        print(f"U-Net initialised from {T['init_unet_from']} ({n_pre} tensors; output head new)", flush=True)
    frozen_bn = freeze_except(model, T["trainable"]) if T.get("trainable") else []
    if T.get("trainable"):
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"training only {T['trainable']}: {n_tr:,} of {sum(p.numel() for p in model.parameters()):,} weights; "
              f"{len(frozen_bn)} frozen batch-norm layers keep their statistics", flush=True)
    ema = EMA(model, float(T["ema_decay"])) if T.get("ema_decay") else None
    eval_model = ema.model if ema is not None else model
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=T["lr"], weight_decay=T["weight_decay"])
    epochs = max_epochs or T["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    # train.fixed_epochs: stop after exactly N epochs and keep the LAST weights (no early stopping, no validation
    # needed). The cosine schedule still spans train.epochs, so N epochs here follow the same learning-rate path
    # as the first N epochs of the validated run whose best epoch was N-1.
    fixed = T.get("fixed_epochs")
    if fixed:
        epochs_run = int(fixed)
    else:
        epochs_run = epochs
    # bf16 has fp32's exponent range: no overflow -> no inf/NaN from the fp16 path, and no GradScaler needed
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = T["amp"] and device == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler(enabled=use_scaler)
    crit = DustLoss(cfg)
    n_skipped = 0

    best, bad, log = -1.0, 0, []
    for ep in range(epochs_run):
        t_ep = time.time()
        model.train()
        for m in frozen_bn:                   # a frozen layer must not update its running mean and variance either
            m.eval()
        tot, n = 0.0, 0
        for b in dl_tr:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=amp_dtype, enabled=(T["amp"] and device == "cuda")):
                p = model(b["x"])
            unet = getattr(model, "unet", None)
            loss, parts = crit(p.float(), b, getattr(unet, "last_aux", None), getattr(unet, "last_wind", None), getattr(unet, "last_tier_p", None))
            if not torch.isfinite(loss):
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            tot += loss.item() * b["x"].shape[0]
            n += b["x"].shape[0]
        sched.step()
        if n_skipped:
            print(f"  skipped {n_skipped} non-finite batches so far", flush=True)
        if not all(torch.isfinite(q).all() for q in model.parameters()):
            print("  non-finite weights: restoring best checkpoint and halving the learning rate", flush=True)
            if (run_dir / "best.pt").exists():
                sd = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)["model"]
                model.load_state_dict(sd)
                if ema is not None:
                    ema.model.load_state_dict(sd)
            for g in opt.param_groups:
                g["lr"] *= 0.5
        if len(va) == 0:                     # no validation split (val_fold none): log the loss, keep the last weights
            row = dict(epoch=ep, train_loss=tot / max(n, 1), lr=sched.get_last_lr()[0], ema=ema is not None)
            log.append(row)
            print(f"ep {ep:03d} loss {row['train_loss']:.4f} (no validation split)  ({time.time() - t_ep:.0f}s)", flush=True)
            torch.save(dict(model=eval_model.state_dict(), cfg=cfg, name=name, epoch=ep, val=None,
                            ema=ema is not None, init_from=T.get("init_from")), run_dir / "best.pt")
            (run_dir / "log.json").write_text(json.dumps(log, indent=1, default=float))
            continue
        val = evaluate(eval_model, dl_va, device, cfg["eval"]["threshold"])
        score = float(np.nanmean([v["csi_best"] for v in val.values()]))
        row = dict(epoch=ep, train_loss=tot / max(n, 1), val=val, val_csi=score, lr=sched.get_last_lr()[0], ema=ema is not None)
        log.append(row)
        print(f"ep {ep:03d} loss {row['train_loss']:.4f} val bestCSI {score:.3f} "
              + " ".join(f"{k}:{v['csi_best']:.2f}@{v['thr_best']:.2f}" for k, v in val.items())
              + f" | CSI@0.5 {np.nanmean([v['csi'] for v in val.values()]):.2f} Brier {np.nanmean([v['brier'] for v in val.values()]):.4f}"
              + f"  ({time.time() - t_ep:.0f}s)", flush=True)
        if fixed:                            # fixed-length run with a validation split: keep the last epoch, log val
            torch.save(dict(model=eval_model.state_dict(), cfg=cfg, name=name, epoch=ep, val=val,
                            ema=ema is not None, init_from=T.get("init_from")), run_dir / "best.pt")
            (run_dir / "log.json").write_text(json.dumps(log, indent=1, default=float))
            continue
        if score > best:
            best, bad = score, 0
            torch.save(dict(model=eval_model.state_dict(), cfg=cfg, name=name, epoch=ep, val=val,
                            ema=ema is not None, init_from=T.get("init_from")), run_dir / "best.pt")
        else:
            bad += 1
            if bad >= T["patience"]:
                print("early stop")
                break
        (run_dir / "log.json").write_text(json.dumps(log, indent=1, default=float))
    return run_dir


def load_checkpoint(path: str | Path, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["cfg"], ck["name"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck
