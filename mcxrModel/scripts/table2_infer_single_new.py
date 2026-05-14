import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from lightning.pytorch import Trainer
from scipy.special import expit
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)

from dataset.datamodule import McxrDataModule
from model.wrapper import Mcxr


def safe_roc_auc(y_true, y_pred, average="macro"):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    valid_aucs = []
    for i in range(y_true.shape[1]):
        if len(np.unique(y_true[:, i])) > 1:
            valid_aucs.append(roc_auc_score(y_true[:, i], y_pred[:, i]))
        else:
            valid_aucs.append(np.nan)

    if average == "macro":
        return np.nanmean(valid_aucs)
    if average == "weighted":
        weights = np.sum(y_true, axis=0)
        return np.nansum(np.asarray(valid_aucs) * weights / weights.sum())
    if average == "micro":
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        if len(np.unique(y_true_flat)) > 1:
            return roc_auc_score(y_true_flat, y_pred_flat)
        return np.nan
    raise ValueError("average must be one of 'macro', 'micro', 'weighted'")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Mcxr on the prediction split.")
    parser.add_argument("--config", default="config.yaml", help="Path to config yaml.")
    parser.add_argument(
        "--ckpt-path",
        default="save/mcxr/last.ckpt",
        help="Checkpoint used for inference.",
    )
    parser.add_argument(
        "--pred-df-path",
        default=None,
        help="Override the prediction csv defined in the config.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override dataloader batch size for inference.",
    )
    parser.add_argument(
        "--output-csv",
        default="outputs/ca_per_label_auc.csv",
        help="Where to save per-label AUC results.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.pred_df_path is not None:
        cfg["data"]["datamodule_cfg"]["pred_df_path"] = args.pred_df_path
    if args.batch_size is not None:
        cfg["data"]["dataloader_init_args"]["batch_size"] = args.batch_size

    datamodule = McxrDataModule(**cfg["data"])
    datamodule.setup("predict")

    model = Mcxr.load_from_checkpoint(args.ckpt_path, **cfg["model"])
    model.eval()

    trainer = Trainer(accelerator="auto", devices=1)
    predictions = trainer.predict(model, datamodule=datamodule, ckpt_path=args.ckpt_path)

    all_preds = []
    for batch_pred in predictions:
        all_preds.extend(batch_pred["pred"])

    label_cols = cfg["model"]["classes"]
    test_data = pd.read_csv(cfg["data"]["datamodule_cfg"]["pred_df_path"])
    test_data = test_data.drop_duplicates(subset="study_id", keep="first")

    logits = np.asarray(all_preds)
    y_pred = expit(logits)
    y_true = test_data[label_cols].values

    macro_auc = safe_roc_auc(y_true, y_pred, average="macro")
    micro_auc = safe_roc_auc(y_true, y_pred, average="micro")
    weighted_auc = safe_roc_auc(y_true, y_pred, average="weighted")

    print(f"Macro AUC   : {macro_auc:.6f}")
    print(f"Micro AUC   : {micro_auc:.6f}")
    print(f"Weighted AUC: {weighted_auc:.6f}")

    per_label_auc = {}
    for i, label in enumerate(label_cols):
        y_t = y_true[:, i]
        y_p = y_pred[:, i]
        per_label_auc[label] = np.nan if len(np.unique(y_t)) < 2 else roc_auc_score(y_t, y_p)

    per_label_auc_df = pd.DataFrame(
        {"label": list(per_label_auc.keys()), "auc": list(per_label_auc.values())}
    ).sort_values("auc", ascending=False)

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    per_label_auc_df.to_csv(output_path, index=False)
    print(per_label_auc_df)
    print(f"Saved per-label AUC to: {output_path}")


if __name__ == "__main__":
    main()
