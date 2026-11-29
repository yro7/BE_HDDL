"""Entraîne un I-JEPA (Lightning). Un run = un GPU : réserver avec CUDA_VISIBLE_DEVICES.

Usage : bash scripts/py.sh scripts/train.py --config configs/baseline.yaml --seed 0 [--epochs N] [--force]
"""
import argparse
import json
import shutil
import time

import lightning as L
import torch
import yaml

from ijepa_kit import data as D
from ijepa_kit.callbacks import RunMonitor
from ijepa_kit.module import IJEPAModule
from ijepa_kit.runs import git_state, is_done, results_dir, run_dir, write_json
from ijepa_kit.vendor.multiblock import MaskCollator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--max-steps-per-epoch", type=int, help="test rapide seulement")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["optim"]["epochs"] = args.epochs
    name = args.name or f"{cfg['exp']}_s{cfg['seed']}"
    if is_done(name) and not args.force:
        print(f"{name} déjà terminé, rien à faire (--force pour relancer)")
        return

    L.seed_everything(cfg["seed"], workers=True)
    torch.backends.cudnn.benchmark = True
    rdir, outdir = run_dir(name), results_dir(name)
    if args.force:
        shutil.rmtree(rdir)
        rdir.mkdir()
    last = rdir / "last.ckpt"
    jsonl = rdir / "metrics.jsonl"
    if last.exists() and jsonl.exists():
        done = torch.load(last, map_location="cpu", weights_only=False)["epoch"] + 1
        rows = [r for r in jsonl.read_text().splitlines() if json.loads(r)["epoch"] <= done]
        jsonl.write_text("".join(r + "\n" for r in rows))
    else:
        jsonl.unlink(missing_ok=True)
    shutil.copy(args.config, outdir / "config.yaml")

    d = D.load_cifar10()
    x_train = D.load_cifar10(cfg["data"]["name"])["x_train"] if cfg["data"]["name"] != "cifar10" else d["x_train"]
    bank_idx, query_idx = D.holdout_split()
    m = cfg["mask"]
    collator = MaskCollator(
        input_size=cfg["data"]["crop_size"], patch_size=m["patch_size"], pred_mask_scale=m["pred_mask_scale"],
        enc_mask_scale=m["enc_mask_scale"], aspect_ratio=m["aspect_ratio"], nenc=m["num_enc_masks"],
        npred=m["num_pred_masks"], allow_overlap=m["allow_overlap"], min_keep=m["min_keep"])
    collator._itr_counter.value = cfg["seed"] * 1_000_000 - 1
    loader = D.train_loader(x_train, d["y_train"], cfg["data"], collator)

    module = IJEPAModule(cfg["model"], cfg["mask"], cfg["data"], cfg["optim"])
    mon = cfg["monitor"]
    monitor = RunMonitor(rdir / "metrics.jsonl", d["x_train"], d["y_train"], bank_idx, query_idx,
                         every=mon["every"], k=mon["k"], t=mon["t"])
    trainer = L.Trainer(
        max_epochs=cfg["optim"]["epochs"], accelerator="gpu", devices=1, precision="bf16-mixed", logger=False,
        callbacks=[monitor, L.pytorch.callbacks.ModelCheckpoint(dirpath=rdir, save_last=True, save_top_k=1, every_n_epochs=5),
                   L.pytorch.callbacks.ModelCheckpoint(dirpath=rdir, filename="ep{epoch}", auto_insert_metric_name=False,
                                                     save_top_k=-1, every_n_epochs=100)],
        enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
        limit_train_batches=args.max_steps_per_epoch or 1.0)

    t0 = time.perf_counter()
    trainer.fit(module, loader, ckpt_path=str(last) if last.exists() else None)
    total = time.perf_counter() - t0

    torch.save({"encoder": module.encoder.state_dict(), "target_encoder": module.target_encoder.state_dict(),
                "config": cfg}, rdir / "encoder_final.pt")
    shutil.copy(rdir / "metrics.jsonl", outdir / "metrics.jsonl")
    final = json.loads((rdir / "metrics.jsonl").read_text().splitlines()[-1])
    write_json(outdir / "result.json", {"name": name, "config": cfg, "git": git_state(), "total_train_time_s": total,
                                        "final_epoch": final, "torch": torch.__version__,
                                        "gpu": torch.cuda.get_device_name(0)})


if __name__ == "__main__":
    main()
