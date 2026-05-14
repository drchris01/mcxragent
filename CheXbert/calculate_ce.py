import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

# =========================================================
# 1. 读取两个 CheXbert 输出文件
# =========================================================


root_dir = "/media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result/"

# # ground truth 文件
# gt_path = root_dir + "idu_true/labeled_reports.csv"
# # generated report 文件
# pred_path =  root_dir + "idu_predict/labeled_reports.csv"

data_type = "mimic"
data_type = "idu"

# ground truth 文件
gt_path = root_dir + f"{data_type}_true/labeled_reports.csv"
# generated report 文件
pred_path =  root_dir + f"{data_type}_predict/labeled_reports.csv"

gt_df = pd.read_csv(gt_path).iloc[:70,:]
pred_df = pd.read_csv(pred_path).iloc[:70,:]
print("the result is",pred_df.shape)

# =========================================================
# 2. CheXbert 的14个标签
# =========================================================

labels = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding"
]

# =========================================================
# 3. 处理缺失值
# =========================================================
# CheXbert:
#   1  -> positive
#   0  -> negative
#  -1  -> uncertain
# NaN  -> blank
#
# 常见 CE evaluation:
#   blank -> 0
#   uncertain(-1) -> 1
#
# 你也可以改成:
#   uncertain(-1) -> 0

def process_labels(df):

    df = df.copy()

    # blank -> 0
    df[labels] = df[labels].fillna(0)

    # uncertain(-1) -> 1
    df[labels] = df[labels].replace(-1, 1)

    return df

gt_df = process_labels(gt_df)
pred_df = process_labels(pred_df)

# =========================================================
# 4. 转成 numpy
# =========================================================

y_true = gt_df[labels].values.astype(int)
y_pred = pred_df[labels].values.astype(int)

# =========================================================
# 5. 计算 CE metrics
# =========================================================

# micro
ce_precision_micro = precision_score(
    y_true.flatten(),
    y_pred.flatten(),
    zero_division=0
)

ce_recall_micro = recall_score(
    y_true.flatten(),
    y_pred.flatten(),
    zero_division=0
)

ce_f1_micro = f1_score(
    y_true.flatten(),
    y_pred.flatten(),
    zero_division=0
)

# macro
ce_precision_macro = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

ce_recall_macro = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

ce_f1_macro = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

# =========================================================
# 6. 输出结果
# =========================================================

print("=" * 50)
print("Clinical Efficacy (CE) Metrics")
print("=" * 50)

print("\n[Micro]")
print(f"Precision : {ce_precision_micro:.4f}")
print(f"Recall    : {ce_recall_micro:.4f}")
print(f"F1        : {ce_f1_micro:.4f}")

print("\n[Macro]")
print(f"Precision : {ce_precision_macro:.4f}")
print(f"Recall    : {ce_recall_macro:.4f}")
print(f"F1        : {ce_f1_macro:.4f}")

# =========================================================
# 7. 每个疾病的 F1（可选）
# =========================================================

print("\nPer-label F1:")
print("-" * 50)

for i, label in enumerate(labels):

    f1 = f1_score(
        y_true[:, i],
        y_pred[:, i],
        zero_division=0
    )

    print(f"{label:<35} {f1:.4f}")