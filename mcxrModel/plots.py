import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize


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

    plt.figure(figsize=(6,6))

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
            label=f"{class_names[i]} (AUC = {roc_auc[i]:.3f})"
        )


    # Random-classifier line
    plt.plot([0,1], [0,1], linestyle="--", color="gray", lw=1)

    plt.xlabel("False Positive Rate", fontsize=6)
    plt.ylabel("True Positive Rate", fontsize=6)

    plt.title("Multiclass ROC Curve", fontsize=6)

    plt.legend(frameon=False,fontsize=6)
    plt.grid(alpha=0.3)

    sns.despine()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi)

    plt.show()


def plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        normalize=True,
        save_path=None,
        dpi=600
):
    """
    Plot a publication-quality confusion matrix

    normalize=True -> percentage matrix
    """

    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(6,5))

    cmap = sns.color_palette("Blues", as_cmap=True)

    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
        linewidths=0.5
    )

    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)

    plt.title("Confusion Matrix", fontsize=14)

    plt.xticks(rotation=45)
    plt.yticks(rotation=0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi)

    plt.show()


from sklearn.metrics import multilabel_confusion_matrix
def plot_multilabel_cm(y_true, y_pred, class_names,dpi=600,save_path=None,):
    cms = multilabel_confusion_matrix(y_true, y_pred)
    n_classes = min(5,len(class_names))

    fig, axes = plt.subplots(1, n_classes, figsize=(4*n_classes,4))

    for i in range(n_classes):

        cm = cms[i]

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[i],
            cbar=False
        )

        axes[i].set_title(class_names[i])
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("True")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi)
    plt.show()