# import os
# os.chdir(Path(__file__).resolve().parent)

# from model.wrapper import Mcxr
# from dataset.datamodule import McxrDataModule
# import yaml
# with open("config.yaml") as f:
#     cfg = yaml.safe_load(f)

# datamodule  = McxrDataModule(**cfg["data"])
from pathlib import Path
import pandas as pd
import os
import torch
import yaml
from lightning.pytorch import Trainer
import numpy as np
from scipy.special import softmax
logits =np.array(all_preds)
from sklearn.metrics import roc_auc_score
from scipy.special import softmax
os.chdir(Path(__file__).resolve().parent)

test_data = pd.read_csv("data/test.csv")
test_data.iloc[:1000,:].to_csv("data/test2.csv",index=False)
test_data=pd.read_csv("data/test2.csv")
from model.wrapper import Mcxr
from dataset.datamodule import McxrDataModule


def plot_multilabel_cm(y_true, y_pred, class_names,dpi=600,save_path=None,):
    cms = multilabel_confusion_matrix(y_true, y_pred)
    n_classes = min(6,len(class_names))

    fig, axes = plt.subplots(1, n_classes, figsize=(1.2*(n_classes-1),1.2))

    # for i in range(n_classes):

    #     cm = cms[i]

    for i in range(n_classes):

        cm = cms[i]

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[i],
            cbar=False,
            annot_kws={"size": 5}   # Number font size
        )

        axes[i].set_title(class_names[i], fontsize=6)
        axes[i].set_xlabel("Predicted", fontsize=6)
        axes[i].set_ylabel("True", fontsize=6)

        axes[i].tick_params(axis="both", labelsize=6) 

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi)
    plt.show()

from plots import *

def plot_multiclass_roc(
        y_true,
        y_prob,
        class_names,
        save_path=None,
        dpi=600
):
    """
    Plot a multiclass ROC curve (One-vs-Rest)

    Parameters
    ----------
    y_true : array-like (N,)
        Ground-truth labels
    y_prob : array-like (N, K)
        Predicted probabilities
    class_names : list
        Class names
    save_path : str
        Image save path
    """

    n_classes = len(class_names)

    # one-hot
    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))

    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    # Nature-style colors
    colors = [
        "#4E79A7",
        "#F28E2B",
        "#E15759",
        "#76B7B2",
        "#59A14F",
        "#EDC948",
        "#B07AA1",
        "#FF9DA7"
    ]

    plt.figure(figsize=(2.4,2.4))

    for i in range(n_classes):

        fpr[i], tpr[i], _ = roc_curve(
            y_true_bin[:, i],
            y_prob[:, i]
        )

        roc_auc[i] = auc(fpr[i], tpr[i])

        plt.plot(
            fpr[i],
            tpr[i],
            color=colors[i % len(colors)],
            lw=1,
            # label=f"{class_names[i]} (AUC = {roc_auc[i]:.3f})"
            label=f"{class_names[i]} ({roc_auc[i]:.3f})"

        )


    # Random-classifier line
    plt.plot([0,1], [0,1], linestyle="--", color="gray", lw=1)

    plt.xlabel("False Positive Rate", fontsize=6)
    plt.ylabel("True Positive Rate", fontsize=6)
    plt.xticks(fontsize=6)
    plt.yticks(fontsize=6)
    plt.title("Multiclass ROC Curve", fontsize=6)

    plt.legend(frameon=False,fontsize=5)
    # plt.grid(alpha=0.3)

    sns.despine()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi)

    plt.show()



# ==============================
# 1️⃣ Load the configuration file
# ==============================
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# ==============================
# 2️⃣ Build the DataModule
# ==============================
datamodule = McxrDataModule(**cfg["data"])
datamodule.setup("predict")   # Important！

# ==============================
# 3️⃣ Load model weights
# ==============================
ckpt_path = "save/mcxr/last.ckpt"
ckpt_path = "save/mcxr/epoch=18-val_loss=0.0632-val_ap=0.33119.ckpt"
model = Mcxr.load_from_checkpoint(
    ckpt_path,
    **cfg["model"]   # Pass the model parameters as well
)

model.eval()

# Use GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# ==============================
# 4️⃣ Use Lightning predict
# ==============================
trainer = Trainer(
    accelerator="auto",
    devices=1
)

predictions = trainer.predict(
    model,
    datamodule=datamodule,
    ckpt_path=ckpt_path
)

print("Prediction finished.")
# The ROC curve can be plotted from these outputs
all_preds = []
for el in predictions:
    pred_tensor = el["pred"]
    all_preds.extend(pred_tensor)

label_cols = [
     "Atelectasis", "Calcification of the Aorta", "Cardiomegaly", "Consolidation", "Edema", "Emphysema",
    "Enlarged Cardiomediastinum", "Fibrosis", "Fracture", "Hernia", "Infiltration", "Lung Lesion", "Lung Opacity",
    "Mass", "No Finding", "Nodule", "Pleural Effusion", "Pleural Other", "Pleural Thickening", "Pneumomediastinum",
    "Pneumonia", "Pneumoperitoneum", "Pneumothorax", "Subcutaneous Emphysema", "Support Devices", "Tortuous Aorta"
]

test_data = test_data.drop_duplicates(subset='study_id', keep='first')
test_data[label_cols]

y_pred = softmax(logits, axis=1)
y_true = test_data[label_cols].values


auc = roc_auc_score(
    y_true,
    y_pred,
    multi_class='ovr',
    average='macro'
)


num_fig = 6
plot_multiclass_roc(
    y_true[:,:num_fig],
    y_pred[:,:num_fig],
    label_cols[:num_fig],
    save_path="roc_curve.pdf"
)
y_prob = (logits > 0.5).astype(int)

plot_multilabel_cm(
    y_true,
    y_prob,
    label_cols,
    save_path="confusion_matrix.pdf"
)
