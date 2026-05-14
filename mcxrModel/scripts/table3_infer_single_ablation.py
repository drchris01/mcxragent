import os
import argparse
from contextlib import nullcontext

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml
from sklearn.metrics import auc, multilabel_confusion_matrix, roc_auc_score, roc_curve

from pathlib import Path

from dataset.datamodule import McxrDataModule
from model.wrapper import Mcxr

matplotlib.use("Agg")


def plot_multiclass_roc(y_true, y_prob, class_names, save_path=None, dpi=600, num_fig=6):
    n_classes = min(num_fig, len(class_names))
    colors = [
        "#4E79A7",
        "#F28E2B",
        "#E15759",
        "#76B7B2",
        "#59A14F",
        "#EDC948",
        "#B07AA1",
        "#FF9DA7",
    ]

    plt.figure(figsize=(2.4, 2.4))
    for i in range(n_classes):
        y_t = y_true[:, i]
        y_p = y_prob[:, i]
        if len(np.unique(y_t)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_t, y_p)
        roc_auc = auc(fpr, tpr)
        plt.plot(
            fpr,
            tpr,
            color=colors[i % len(colors)],
            lw=1,
            label=f"{class_names[i]} ({roc_auc:.3f})",
        )

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
    plt.xlabel("False Positive Rate", fontsize=6)
    plt.ylabel("True Positive Rate", fontsize=6)
    plt.xticks(fontsize=6)
    plt.yticks(fontsize=6)
    plt.title("Multilabel ROC Curve", fontsize=6)
    plt.legend(frameon=False, fontsize=5)
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_multilabel_cm(y_true, y_pred, class_names, save_path=None, dpi=600, num_fig=6):
    cms = multilabel_confusion_matrix(y_true, y_pred)
    n_classes = min(num_fig, len(class_names))
    fig, axes = plt.subplots(1, n_classes, figsize=(1.2 * (n_classes - 1), 1.2))
    if n_classes == 1:
        axes = [axes]

    for i in range(n_classes):
        cm = cms[i]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[i],
            cbar=False,
            annot_kws={"size": 5},
        )
        axes[i].set_title(class_names[i], fontsize=6)
        axes[i].set_xlabel("Predicted", fontsize=6)
        axes[i].set_ylabel("True", fontsize=6)
        axes[i].tick_params(axis="both", labelsize=6)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def move_data_to_device(data, device):
    return tuple(item.to(device) if torch.is_tensor(item) else item for item in data)


def apply_missing_modality(data, missing_modality):
    study_id, img, view_positions, clin_ids, clin_mask, obs_ids, obs_mask = data

    if missing_modality == "img":
        img = torch.zeros_like(img)
        view_positions = torch.zeros_like(view_positions)
    elif missing_modality == "clinical_text":
        clin_ids = torch.zeros_like(clin_ids)
        clin_mask = torch.zeros_like(clin_mask)
    elif missing_modality == "clinical_obs":
        obs_ids = torch.zeros_like(obs_ids)
        obs_mask = torch.zeros_like(obs_mask)
    else:
        raise ValueError(f"Unsupported missing modality: {missing_modality}")

    return (study_id, img, view_positions, clin_ids, clin_mask, obs_ids, obs_mask)


def safe_macro_auc(y_true, y_pred):
    aucs = []
    for i in range(y_true.shape[1]):
        if len(np.unique(y_true[:, i])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[:, i], y_pred[:, i]))
    return float(np.mean(aucs)) if aucs else float("nan")


def get_ablation_settings():
    return [
        ("img", "missing_img"),
        ("clinical_text", "missing_clinical_text"),
        ("clinical_obs", "missing_clinical_obs"),
    ]


def build_prediction_rows(study_ids, y_true, y_pred, label_cols):
    df = pd.DataFrame({"study_id": study_ids})
    for idx, col in enumerate(label_cols):
        df[f"{col}_true"] = y_true[:, idx]
        df[f"{col}_pred"] = y_pred[:, idx]
    return df


def resolve_pred_df_path(config_pred_df_path, cli_pred_df_path):
    if cli_pred_df_path is not None:
        return cli_pred_df_path

    ablation_pred_df_path = "data/test_ablation_1000.csv"
    if os.path.exists(ablation_pred_df_path):
        return ablation_pred_df_path
    return config_pred_df_path


def run_single_ablation(model, dataloader, device, missing_modality):
    all_study_ids = []
    all_preds = []
    all_labels = []
    model.eval()

    with torch.inference_mode():
        for batch in dataloader:
            data, label = batch
            study_ids = data[0]
            data = move_data_to_device(data, device)
            label = label.to(device)
            data = apply_missing_modality(data, missing_modality)

            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            with autocast_context:
                pred = torch.sigmoid(model(data))
                data_flip = list(data)
                data_flip[1] = data_flip[1].flip(-1)
                pred_flip = torch.sigmoid(model(tuple(data_flip)))
                pred = (pred + pred_flip) / 2

            all_study_ids.extend(list(study_ids))
            all_preds.append(pred.float().cpu().numpy())
            all_labels.append(label.float().cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    return all_study_ids, y_true, y_pred


def parse_args():
    parser = argparse.ArgumentParser(description="Run modality ablation inference for Mcxr.")
    parser.add_argument("--config", default="config.yaml", help="Path to config yaml.")
    parser.add_argument(
        "--ckpt-path",
        default="save/mcxr/last.ckpt",
        help="Checkpoint path used for inference.",
    )
    parser.add_argument(
        "--pred-df-path",
        default=None,
        help="Override prediction csv path. If not set, use config value.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/ablation",
        help="Directory for metrics, ROC curves, confusion matrices and csv predictions.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override dataloader batch size for inference.",
    )
    parser.add_argument(
        "--num-fig",
        type=int,
        default=6,
        help="Number of labels to display in ROC and confusion matrix figures.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device. 'auto' prefers CUDA when available, otherwise CPU.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        device = torch.device("cuda:0")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cfg["data"]["dataloader_init_args"]["pin_memory"] = device.type == "cuda"
    if device.type == "cpu":
        cfg["data"]["dataloader_init_args"]["num_workers"] = 0
    if args.batch_size is not None:
        cfg["data"]["dataloader_init_args"]["batch_size"] = args.batch_size
    cfg["data"]["datamodule_cfg"]["pred_df_path"] = resolve_pred_df_path(
        cfg["data"]["datamodule_cfg"]["pred_df_path"],
        args.pred_df_path,
    )

    cfg["data"]["dataloader_init_args"]["persistent_workers"] = (
        cfg["data"]["dataloader_init_args"]["num_workers"] > 0
    )

    label_cols = cfg["model"]["classes"]
    pred_df_path = cfg["data"]["datamodule_cfg"]["pred_df_path"]

    datamodule = McxrDataModule(**cfg["data"])
    datamodule.setup("predict")
    pred_loader = datamodule.predict_dataloader()

    model = Mcxr.load_from_checkpoint(args.ckpt_path, map_location="cpu", **cfg["model"])
    model.to(device)
    model.eval()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Prediction csv: {pred_df_path}")
    print(f"Checkpoint: {args.ckpt_path}")

    metrics_rows = []
    for missing_modality, tag in get_ablation_settings():
        print(f"Running ablation for missing modality: {missing_modality}")
        study_ids, y_true, y_pred = run_single_ablation(
            model=model,
            dataloader=pred_loader,
            device=device,
            missing_modality=missing_modality,
        )
        y_bin = (y_pred >= 0.5).astype(int)
        macro_auc = safe_macro_auc(y_true, y_pred)

        roc_path = os.path.join(output_dir, f"roc_curve_{tag}.pdf")
        cm_path = os.path.join(output_dir, f"confusion_matrix_{tag}.pdf")
        pred_path = os.path.join(output_dir, f"predictions_{tag}.csv")

        plot_multiclass_roc(
            y_true,
            y_pred,
            label_cols,
            save_path=roc_path,
            dpi=600,
            num_fig=args.num_fig,
        )
        plot_multilabel_cm(
            y_true,
            y_bin,
            label_cols,
            save_path=cm_path,
            dpi=600,
            num_fig=args.num_fig,
        )
        build_prediction_rows(study_ids, y_true, y_pred, label_cols).to_csv(pred_path, index=False)

        metrics_rows.append(
            {
                "missing_modality": missing_modality,
                "tag": tag,
                "device": str(device),
                "pred_df_path": pred_df_path,
                "macro_auc": macro_auc,
                "roc_path": roc_path,
                "confusion_matrix_path": cm_path,
                "prediction_path": pred_path,
            }
        )
        print(f"[{tag}] macro_auc={macro_auc:.6f}")

    metrics_path = os.path.join(output_dir, "ablation_metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)
    print(f"Saved ablation summary to: {metrics_path}")


if __name__ == "__main__":
    main()
