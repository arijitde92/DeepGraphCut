"""Train the 3D UNet that provides the probability maps for Deep Graph Cut.

Examples:
    python scripts/train.py                       # 50 epochs from scratch
    python scripts/train.py --resume --epochs 100 # continue from checkpoints/last.pth up to epoch 100
    python scripts/train.py --limit 8 --epochs 1  # quick smoke test
"""
import argparse
import csv
import logging
import os
import shutil
import sys
from time import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import monai
from monai.data import list_data_collate
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dgc import config as C  # noqa: E402
from dgc.data import deterministic_transforms, get_files, train_transforms, val_transforms  # noqa: E402
from dgc.model import build_unet  # noqa: E402

HISTORY_FIELDS = ["epoch", "train_loss", "train_dice", "val_loss", "val_dice", "epoch_time_s"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=C.N_EPOCHS, help="total number of epochs to reach")
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--num-workers", type=int, default=C.NUM_WORKERS)
    ap.add_argument("--resume", action="store_true", help=f"resume from {C.LAST_CHECKPOINT_PATH}")
    ap.add_argument("--amp", action="store_true", help="fp16 mixed precision (faster, but diverged to NaN in our runs)")
    ap.add_argument("--no-cache", action="store_true", help="disable on-disk caching of preprocessed volumes")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N train/test cases (debug)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def make_dataset(files, transform_fn, cache):
    if cache:
        return monai.data.PersistentDataset(
            data=files,
            transform=Compose(deterministic_transforms() + list(transform_fn(cached=True).transforms)),
            cache_dir=C.CACHE_DIR,
        )
    return monai.data.Dataset(data=files, transform=transform_fn(cached=False))


def run_epoch(model, loader, loss_function, dice_metric, post_trans, device, amp, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, steps, skipped = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, desc="train" if training else "val", leave=False):
            inputs, labels = batch["img"].to(device), batch["seg"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                outputs = model(inputs)
                loss = loss_function(outputs.float(), labels)
            if not torch.isfinite(loss):
                skipped += 1  # never let a non-finite batch update the weights
                continue
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item()
            steps += 1
            preds = post_trans(outputs.detach().float())
            dice_metric(y_pred=preds, y=(labels > 0.5).float())
    if skipped:
        print(f"WARNING: skipped {skipped} batches with non-finite loss")
    dice = dice_metric.aggregate().item()
    dice_metric.reset()
    return total_loss / max(steps, 1), dice


def main():
    args = parse_args()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    monai.utils.set_determinism(seed=args.seed)
    os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)

    train_files = get_files(C.TRAIN_IMAGE_DIR, C.TRAIN_MASK_DIR)
    val_files = get_files(C.TEST_IMAGE_DIR, C.TEST_MASK_DIR)
    if args.limit:
        train_files, val_files = train_files[:args.limit], val_files[:max(1, args.limit // 4)]
    print(f"Found {len(train_files)} train and {len(val_files)} test image/label pairs")

    cache = not args.no_cache
    train_ds = make_dataset(train_files, train_transforms, cache)
    val_ds = make_dataset(val_files, val_transforms, cache)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              collate_fn=list_data_collate, pin_memory=pin, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers,
                            collate_fn=list_data_collate, pin_memory=pin, persistent_workers=args.num_workers > 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp and device.type == "cuda"
    model = build_unet().to(device)
    loss_function = monai.losses.DiceLoss(sigmoid=True)
    optimizer = torch.optim.Adam(model.parameters(), args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
    post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    start_epoch, best_metric, best_metric_epoch, history = 0, -1.0, -1, []
    if args.resume:
        ckpt = torch.load(C.LAST_CHECKPOINT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        best_metric, best_metric_epoch = ckpt["best_metric"], ckpt["best_metric_epoch"]
        history = ckpt.get("history", [])
        print(f"Resumed from epoch {start_epoch} (best Dice {best_metric:.4f} @ epoch {best_metric_epoch})")
    elif os.path.isdir(C.TENSORBOARD_LOGDIR):
        shutil.rmtree(C.TENSORBOARD_LOGDIR)
    writer = SummaryWriter(log_dir=C.TENSORBOARD_LOGDIR, purge_step=start_epoch + 1 if args.resume else None)

    start_time = time()
    for epoch in range(start_epoch, args.epochs):
        t0 = time()
        print("-" * 10 + f"\nepoch {epoch + 1}/{args.epochs}")
        train_loss, train_dice = run_epoch(model, train_loader, loss_function, dice_metric, post_trans,
                                           device, amp, optimizer, scaler)
        val_loss, val_dice = run_epoch(model, val_loader, loss_function, dice_metric, post_trans, device, amp)
        epoch_time = time() - t0

        if val_dice > best_metric:
            best_metric, best_metric_epoch = val_dice, epoch + 1
            torch.save(model.state_dict(), C.BEST_MODEL_PATH)
            print("Saved new best metric model")
        print(f"Epoch {epoch + 1}\ttrain loss {train_loss:.4f}\ttrain Dice {train_dice:.4f}\t"
              f"val loss {val_loss:.4f}\tval Dice {val_dice:.4f}\tbest {best_metric:.4f} @ {best_metric_epoch}"
              f"\t({epoch_time / 60:.1f} min)", flush=True)

        writer.add_scalars("Train_metrics", {"Loss": train_loss, "Dice Score": train_dice}, epoch + 1)
        writer.add_scalars("Validation metrics", {"Loss": val_loss, "Dice": val_dice}, epoch + 1)
        history.append(dict(zip(HISTORY_FIELDS, [epoch + 1, train_loss, train_dice, val_loss, val_dice, epoch_time])))

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "best_metric": best_metric, "best_metric_epoch": best_metric_epoch,
                    "history": history, "args": vars(args)}, C.LAST_CHECKPOINT_PATH + ".tmp")
        os.replace(C.LAST_CHECKPOINT_PATH + ".tmp", C.LAST_CHECKPOINT_PATH)
        with open(C.TRAIN_HISTORY_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            w.writeheader()
            w.writerows(history)

    print(f"Training completed in {(time() - start_time) / 60:.1f} minutes, "
          f"best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}")
    writer.close()


if __name__ == "__main__":
    main()
