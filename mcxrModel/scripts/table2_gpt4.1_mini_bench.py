import os
import json
import base64
import mimetypes
from pathlib import Path

import pandas as pd
from openai import OpenAI
from tqdm.auto import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score
# =========================
# 1) Base configuration
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent
TEST_CSV = PROJECT_ROOT / "data/test.csv"

# If path in test.csv is relative, set the image root directory
# If path is already absolute, this root directory is not used
IMAGE_ROOT = Path(
    "/media/desk16/zhiwei/paper_code/ahgnn_project/physionetJPG/"
    "physionet.org/files/mimic-cxr-jpg/2.1.0/mimic-cxr-jpg/2.1.0/files"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Do not hard-code the key in the code
# First run in the terminal: export OPENAI_API_KEY="your_new_key"
api_key=""
client = OpenAI(api_key=api_key)

MODEL_NAME = "gpt-4.1-mini"   # The model currently in use
IMAGE_DETAIL = "high"         # gpt-4.1-mini supports low/high/auto; high is used here

label_cols = [
    "Atelectasis", "Calcification of the Aorta", "Cardiomegaly", "Consolidation", "Edema", "Emphysema",
    "Enlarged Cardiomediastinum", "Fibrosis", "Fracture", "Hernia", "Infiltration", "Lung Lesion",
    "Lung Opacity", "Mass", "No Finding", "Nodule", "Pleural Effusion", "Pleural Other",
    "Pleural Thickening", "Pneumomediastinum", "Pneumonia", "Pneumoperitoneum", "Pneumothorax",
    "Subcutaneous Emphysema", "Support Devices", "Tortuous Aorta"
]

# These fields are shared at the study level
shared_meta_cols = [
    "clinical_indication", "temperature", "heartrate", "resprate",
    "o2sat", "sbp", "dbp", "gender"
]

# ViewPosition A safer approach is to keep it per image
per_image_cols = ["path", "ViewPosition"]


# =========================
# 2) Utility functions
# =========================
def safe_value(x):
    """Convert numpy/pandas scalars to standard Python types and handle NaN."""
    if pd.isna(x):
        return None
    try:
        return x.item()
    except Exception:
        return x


def resolve_image_path(p):
    """Support both absolute and relative paths."""
    p = str(p)
    path_obj = Path(p)

    if path_obj.is_absolute() and path_obj.exists():
        return path_obj

    if path_obj.exists():
        return path_obj

    candidate = IMAGE_ROOT / p
    if candidate.exists():
        return candidate

    raise FileNotFoundError(f"Image not found: {p}")


def to_data_url(path):
    """Convert a local image to a data URL."""
    path = Path(path)
    mime_type, _ = mimetypes.guess_type(str(path))
    if mime_type is None:
        mime_type = "image/jpeg"

    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def build_probability_schema(labels):
    """
    Build a strict JSON schema for the Responses API.
    Do not enforce sum=1 because this is a multilabel task.
    """
    return {
        "type": "object",
        "properties": {
            label: {
                "type": "number",
                "description": f"Predicted probability for {label}, between 0 and 1."
            }
            for label in labels
        },
        "required": labels,
        "additionalProperties": False
    }


def build_shared_metadata_text(study_id, group_df):
    """
    Format shared clinical information as text.
    Use the first row by default because these fields are identical within one study.
    """
    first_row = group_df.iloc[0]
    meta = {"study_id": str(study_id)}
    for col in shared_meta_cols:
        meta[col] = safe_value(first_row[col]) if col in group_df.columns else None

    return json.dumps(meta, ensure_ascii=False, indent=2)


def build_multimodal_input_for_study(study_id, group_df):
    """
    Build Responses API input content for one study:
    - Add shared clinical information first
    - Then add view position and image for each image
    """
    content = []

    # Study-level metadata
    meta_text = build_shared_metadata_text(study_id, group_df)
    content.append({
        "type": "input_text",
        "text": (
            "Study-level clinical metadata:\n"
            f"{meta_text}\n\n"
            "Task:\n"
            "Estimate an independent probability between 0 and 1 for each chest X-ray label.\n"
            "This is a multi-label problem, not a mutually exclusive multi-class problem.\n"
            "Use ALL provided images from the same study jointly.\n"
            "Do NOT force probabilities to sum to 1."
        )
    })

    # Keep ViewPosition separately for each image
    used_paths = []
    used_views = []

    group_df = group_df.drop_duplicates(subset=["path"]).reset_index(drop=True)

    for idx, row in group_df.iterrows():
        raw_path = row["path"]
        img_path = resolve_image_path(raw_path)
        view_pos = safe_value(row["ViewPosition"]) if "ViewPosition" in row else None

        used_paths.append(str(img_path))
        used_views.append(view_pos)

        content.append({
            "type": "input_text",
            "text": f"Image {idx + 1}: ViewPosition = {view_pos}"
        })
        content.append({
            "type": "input_image",
            "image_url": to_data_url(img_path),
            "detail": IMAGE_DETAIL
        })

    return content, used_paths, used_views


def predict_one_study(study_id, group_df, label_cols):
    """
    Run one multi-image, multilabel prediction for a single study.
    Return a dict containing study_id, paths, view positions, and disease probabilities.
    """
    content, used_paths, used_views = build_multimodal_input_for_study(study_id, group_df)

    schema = build_probability_schema(label_cols)

    response = client.responses.create(
        model=MODEL_NAME,
        temperature=0,
        input=[
            {
                "role": "developer",
                "content": (
                    "You are a chest X-ray multi-label prediction assistant. "
                    "Return only structured numeric probabilities for the requested labels. "
                    "Each label probability must be an independent value in [0, 1]."
                )
            },
            {
                "role": "user",
                "content": content
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "cxr_multilabel_probabilities",
                "strict": True,
                "schema": schema
            }
        }
    )

    preds = json.loads(response.output_text)

    # Validate once more on the Python side
    checked = {}
    for label in label_cols:
        value = float(preds[label])
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{study_id} -> {label} out of range: {value}")
        checked[label] = value

    first_row = group_df.iloc[0]
    record = {
        "study_id": study_id,
        "n_images": len(used_paths),
        "image_paths": json.dumps(used_paths, ensure_ascii=False),
        "view_positions": json.dumps(used_views, ensure_ascii=False),
    }

    for col in shared_meta_cols:
        record[col] = safe_value(first_row[col]) if col in group_df.columns else None

    record.update(checked)
    return record


# =========================
# 3) Main flow: aggregate inference by study_id
# =========================
def main():
    test_data = pd.read_csv(TEST_CSV)

    # Keep only required fields to avoid unrelated-column interference
    needed_cols = ["study_id", "path", "ViewPosition"] + shared_meta_cols + label_cols
    existing_cols = [c for c in needed_cols if c in test_data.columns]
    test_data = test_data[existing_cols].copy()

    # Optional: debug with a small sample first
    # unique_ids = test_data["study_id"].drop_duplicates().tolist()[:5]
    # test_data = test_data[test_data["study_id"].isin(unique_ids)].copy()

    results = []
    errors = []

    grouped = test_data.groupby("study_id", sort=False)
    total = test_data["study_id"].nunique()
    i =0 
    for study_id, group_df in tqdm(grouped, total=total, desc="Predicting by study_id"):
        i=i+1
        if i>300:
            break

        try:
            pred_record = predict_one_study(study_id, group_df, label_cols)
            results.append(pred_record)
        except Exception as e:
            errors.append({
                "study_id": study_id,
                "error": str(e)
            })

    pred_df = pd.DataFrame(results)
    err_df = pd.DataFrame(errors)

    pred_path = OUTPUT_DIR / "study_level_predictions.csv"
    err_path = OUTPUT_DIR / "study_level_errors.csv"

    pred_df.to_csv(pred_path, index=False)
    err_df.to_csv(err_path, index=False)

    print(f"Predictions saved to: {pred_path}")
    print(f"Errors saved to:      {err_path}")
    print(f"Success: {len(pred_df)} studies")
    print(f"Failed:  {len(err_df)} studies")

    # Optionally export study-level ground truth for later AUC/PR-AUC calculation:
    truth_df = (
        test_data.groupby("study_id", sort=False)
        .first()
        .reset_index()[["study_id"] + label_cols]
    )
    truth_path = OUTPUT_DIR / "study_level_truth.csv"
    truth_df.to_csv(truth_path, index=False)
    print(f"Truth saved to:       {truth_path}")


if __name__ == "__main__":
    main()
    # Load data
    pred_df = pd.read_csv(OUTPUT_DIR / "study_level_predictions.csv")
    truth_df = pd.read_csv(OUTPUT_DIR / "study_level_truth.csv")

    # Merge
    df = truth_df.merge(pred_df[["study_id"] + label_cols], on="study_id", suffixes=("_true", "_pred"))

    y_true = df[[c + "_true" for c in label_cols]].values
    y_pred = df[[c + "_pred" for c in label_cols]].values

    # Robust AUC calculation function
    def safe_roc_auc(y_true, y_pred, average="macro"):
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # For multilabel data, check each label individually
        valid_aucs = []
        for i in range(y_true.shape[1]):
            if len(np.unique(y_true[:, i])) > 1:  # At least two classes are required to compute the metric
                auc = roc_auc_score(y_true[:, i], y_pred[:, i])
                valid_aucs.append(auc)
            else:
                valid_aucs.append(np.nan)  # The current label cannot be computed
        
        if average == "macro":
            return np.nanmean(valid_aucs)  # Skip NaN values
        elif average == "weighted":
            # Weight by the number of positive examples for each label
            weights = np.sum(y_true, axis=0)
            return np.nansum(np.array(valid_aucs) * weights / weights.sum())
        elif average == "micro":
            # flatten all labels and samples
            y_true_flat = y_true.flatten()
            y_pred_flat = y_pred.flatten()
            if len(np.unique(y_true_flat)) > 1:
                return roc_auc_score(y_true_flat, y_pred_flat)
            else:
                return np.nan
        else:
            raise ValueError("average must be one of 'macro', 'micro', 'weighted'")

    # Compute AUC
    macro_auc = safe_roc_auc(y_true, y_pred, average="macro")
    micro_auc = safe_roc_auc(y_true, y_pred, average="micro")
    weighted_auc = safe_roc_auc(y_true, y_pred, average="weighted")

    print(f"Macro AUC   : {macro_auc:.6f}")
    print(f"Micro AUC   : {micro_auc:.6f}")
    print(f"Weighted AUC: {weighted_auc:.6f}")


    # Per-label AUC
    per_label_auc = {}
    for i, label in enumerate(label_cols):
        y_t = y_true[:, i]
        y_p = y_pred[:, i]

        # AUC is undefined if a label is all 0 or all 1
        if len(np.unique(y_t)) < 2:
            per_label_auc[label] = np.nan
        else:
            per_label_auc[label] = roc_auc_score(y_t, y_p)

    per_label_auc_df = pd.DataFrame({
        "label": list(per_label_auc.keys()),
        "auc": list(per_label_auc.values())
    }).sort_values("auc", ascending=False)

    print(per_label_auc_df)
    per_label_auc_df.to_csv("outputs/per_label_auc.csv", index=False)