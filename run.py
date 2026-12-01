"""Train, evaluate or predict with EPIC-Inv. See README for the data contract."""

import argparse
import itertools
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from epic_inv import EPICInv, ModelConfig
from epic_inv.data import CaseDataset, numeric_volume
from epic_inv.losses import LossConfig, loss_terms, weighted_loss
from epic_inv.metrics import difference_heatmap, local_metrics


def batch_terms(model, batch, device, cfg):
    data = {k: v.to(device) for k, v in batch.items()}
    pred = model(data["field"])
    return loss_terms(pred, **data, cfg=cfg)


def select_weights(model, validation, device, cfg, grid):
    """Search Eq. (23) weights against validation gradient norms at initialization."""
    if not all(math.isfinite(w) and w > 0 for w in grid):
        raise ValueError("the weight grid must contain positive finite candidates")
    model.eval()
    parameters = tuple(model.parameters())
    norms = []
    for batch in validation:
        sample = []
        terms = batch_terms(model, batch, device, cfg)
        for i, term in enumerate(terms.values()):
            gradients = torch.autograd.grad(term, parameters, retain_graph=i < 2)
            norm = torch.stack([g.detach().norm() for g in gradients]).norm()
            sample.append(norm.item())
        norms.append(sample)
    typical = np.mean(norms, axis=0)
    if not np.isfinite(typical).all() or (typical <= 0).any():
        raise ValueError(f"cannot balance zero/nonfinite validation gradients: {typical}")
    # Fix the numerical weight to 1 as only relative magnitudes affect the spread.
    candidates = ((p, g, 1.0) for p, g in itertools.product(grid, repeat=2))
    weights = min(candidates, key=lambda w: np.ptp(np.log(typical * w)))
    print(json.dumps({"validation_gradient_norms": typical.tolist(), "weights": weights}))
    return replace(cfg, weights=weights)


def train(args):
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(args.seed)
    model = EPICInv(ModelConfig(tuple(args.widths), args.topology)).to(args.device)
    cfg = LossConfig(sigma=args.sigma, tau=args.tau, delta=args.delta, huber_delta=args.huber_delta,
                     outside=args.outside, inside=args.inside, weights=args.weights or (1., 1., 1.))
    training = DataLoader(CaseDataset(args.manifest, "train"), batch_size=1, shuffle=True)
    validation = DataLoader(CaseDataset(args.manifest, "val"), batch_size=1)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("choose an empty run directory to preserve previous results")
    if args.weights is None:
        cfg = select_weights(model, validation, args.device, cfg, args.grid)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        stats = {"epoch": epoch, "lr": opt.param_groups[0]["lr"]}
        for phase, loader in (("train", training), ("val", validation)):
            update = phase == "train"
            model.train(update)
            sums = {}
            for batch in loader:
                with torch.set_grad_enabled(update):
                    terms = batch_terms(model, batch, args.device, cfg)
                    total = weighted_loss(terms, cfg.weights)
                    if not torch.isfinite(total):
                        raise FloatingPointError(f"nonfinite {phase} loss at epoch {epoch}")
                    if update:
                        opt.zero_grad(set_to_none=True)
                        total.backward()
                        opt.step()
                for name, value in dict(total=total, **terms).items():
                    sums[name] = sums.get(name, 0.0) + value.detach().item()
            stats[phase] = {k: v / len(loader) for k, v in sums.items()}
        schedule.step()
        if stats["val"]["total"] < best:
            best = stats["val"]["total"]
            checkpoint = {"model": model.state_dict(), "model_config": asdict(model.config),
                          "loss_config": asdict(cfg), "seed": args.seed, "epoch": epoch,
                          "epochs": args.epochs, "val_total": best}
            torch.save(checkpoint, args.output / "best.pt.tmp")
            os.replace(args.output / "best.pt.tmp", args.output / "best.pt")
        with (args.output / "history.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(stats), file=f)
        print(json.dumps(stats), flush=True)


def load_model(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = EPICInv(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(args.device).eval()


@torch.inference_mode()
def predict(args):
    field = numeric_volume(np.load(args.field, allow_pickle=False), "field")
    x = torch.from_numpy(field[None, None]).to(args.device)
    result = load_model(args)(x)[0, 0].cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite prediction")
    with args.output.open("xb") as f:
        np.save(f, result)


@torch.inference_mode()
def evaluate(args):
    model = load_model(args)
    dataset = CaseDataset(args.manifest, args.split)
    results = []
    if args.heatmaps:
        args.heatmaps.mkdir(parents=True, exist_ok=True)
    for i, sample in enumerate(dataset):
        pred = model(sample["field"][None].to(args.device))[0, 0].cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"nonfinite prediction for {dataset.paths[i]}")
        target, roi = sample["target"][0].numpy(), sample["roi"][0].numpy()
        score = local_metrics(pred, target, roi, args.data_range)
        results.append(dict(case=dataset.paths[i].name, **score))
        if args.heatmaps:
            error, origin = difference_heatmap(pred, target, roi)
            np.savez_compressed(args.heatmaps / f"{i:04d}_{dataset.paths[i].stem}.npz",
                                absolute_error=error, origin_txy=origin)
    report = {"cases": results, "ssim_data_range": args.data_range}
    for name in ("LRMSE", "LSSIM"):
        values = [r[name] for r in results]
        report[name] = {"mean": float(np.mean(values)),
                        "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    report_text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            print(report_text, file=f)
    print(report_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("manifest", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--epochs", type=int, default=200)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--widths", nargs=4, type=int, default=ModelConfig().widths)
    fit.add_argument("--topology", choices=("figure1", "section3.3"), default="figure1")
    weights = fit.add_mutually_exclusive_group()
    weights.add_argument("--weights", nargs=3, type=float, metavar=("PHY", "GEO", "NUM"))
    weights.add_argument("--grid", nargs="+", type=float, default=(0.001, 0.01, 0.1, 1., 10., 100., 1000.))
    defaults = LossConfig()
    for name in ("sigma", "tau", "delta", "huber_delta", "outside", "inside"):
        fit.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    test = sub.add_parser("evaluate")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("manifest", type=Path)
    test.add_argument("--split", choices=("val", "test"), default="test")
    test.add_argument("--data-range", type=float, default=80.0)
    test.add_argument("--output", type=Path)
    test.add_argument("--heatmaps", type=Path)
    infer = sub.add_parser("predict")
    infer.add_argument("checkpoint", type=Path)
    infer.add_argument("field", type=Path)
    infer.add_argument("output", type=Path)
    for p in (fit, test, infer):
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    {"train": train, "evaluate": evaluate, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
