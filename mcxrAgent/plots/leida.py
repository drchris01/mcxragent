import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch
import textwrap

# =========================
# 0. 矢量图导出关键设置
# =========================
plt.rcParams["font.family"] = "DejaVu Serif"   
plt.rcParams["font.size"] = 10
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["pdf.fonttype"] = 42             
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"        
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["figure.dpi"] = 300           
plt.rcParams["savefig.dpi"] = 300

# =========================
# 1. 输入数据
# =========================
models = ["gpt-4.1 mini", "MCXRAgent", "CheXagent"]
model_short = ["GPT", "MCXR", "CheX"]
colors = ["#c9b8a5", "#bfc6c0", "#f1c9c4"]

overall_df = pd.DataFrame({
    "Model": ["gpt-4.1 mini", "MCXRAgent", "CheXagent"],
    "Accuracy (%)": [74.29, 77.78, 53.52],
    "Correct": [52, 56, 38],
    "Total": [70, 72, 71]
})

category_df = pd.DataFrame({
    "gpt-4.1 mini": [82.35, 79.07, 79.31, 74.29, 71.88, 66.67, 66.67, 66.67],
    "MCXRAgent":    [82.35, 81.82, 79.31, 77.78, 75.76, 72.73, 76.92, 71.43],
    "CheXagent":    [55.88, 59.09, 58.62, 53.52, 43.75, 63.64, 48.00, 44.44]
}, index=[
    "Diagnosis",
    "Classification",
    "Characterization",
    "Reasoning",
    "Comparison",
    "Detection",
    "Relationship",
    "Localization"
])

question_df = pd.DataFrame({
    "gpt-4.1 mini": [80.19, 77.98, 72.73, 71.43, 68.67],
    "MCXRAgent":    [81.31, 80.18, 78.26, 74.68, 74.71],
    "CheXagent":    [57.94, 53.64, 57.14, 55.13, 45.24]
}, index=[
    "Diagnostic Classification",
    "Clinical Decision Making",
    "Pattern Recognition & Relations",
    "Detailed Finding Analysis",
    "Spatial Understanding"
])

# =========================
# 2. 工具函数
# =========================
def wrap_text(s, width=16):
    return "\n".join(textwrap.wrap(s, width=width, break_long_words=False))

def plot_overall(ax, df):
    bars = ax.bar(
        np.arange(len(df)),
        df["Accuracy (%)"],
        color=colors,
        width=0.62,
        edgecolor="black",
        linewidth=0.6
    )

    best_idx = df["Accuracy (%)"].idxmax()
    bars[best_idx].set_linewidth(1.3)
    bars[best_idx].set_edgecolor("#333333")

    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(np.arange(len(df)))
    ax.set_xticklabels(df["Model"], fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_title("(a)", loc="left", fontweight="bold", pad=10)

    for i, row in df.iterrows():
        ax.text(
            i,
            row["Accuracy (%)"] + 1.5,
            f'{row["Accuracy (%)"]:.2f}%',
            ha="center",
            va="bottom",
            fontsize=9
        )

def plot_small_multiples(fig, subspec, df, big_title, ncols=4, y_label="Accuracy (%)"):
    n = len(df.index)
    nrows = int(np.ceil(n / ncols))

    subgs = GridSpecFromSubplotSpec(
        nrows, ncols,
        subplot_spec=subspec,
        wspace=0.30,
        hspace=0.55
    )

    axes = []

    for i, category in enumerate(df.index):
        ax = fig.add_subplot(subgs[i // ncols, i % ncols])

        vals = df.loc[category, models].values.astype(float)
        bars = ax.bar(
            np.arange(len(models)),
            vals,
            color=colors,
            width=0.65,
            edgecolor="black",
            linewidth=0.4
        )

        ax.set_title(wrap_text(category, 18), fontsize=9, pad=4)
        ax.set_ylim(0, 100)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(model_short, fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

        if i % ncols == 0:
            ax.set_ylabel(y_label, fontsize=8)
        else:
            ax.set_ylabel("")

        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7
            )

        axes.append(ax)

    for j in range(n, nrows * ncols):
        ax = fig.add_subplot(subgs[j // ncols, j % ncols])
        ax.axis("off")

    left = min(ax.get_position().x0 for ax in axes)
    top = max(ax.get_position().y1 for ax in axes)
    fig.text(left, top + 0.02, big_title, fontsize=12, fontweight="bold")

def plot_radar(ax, df, title):
    categories = [wrap_text(x, 16) for x in df.index.tolist()]
    N = len(categories)

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=8)

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7)
    ax.grid(alpha=0.35)

    for i, model in enumerate(df.columns):
        values = df[model].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=1.8, color=colors[i], label=model)
        ax.fill(angles, values, color=colors[i], alpha=0.10)

    ax.set_title(title, y=1.10, fontsize=12, fontweight="bold")

# =========================
# 3. 创建图形
# =========================
# fig = plt.figure(figsize=(18, 15), facecolor="white")
fig = plt.figure(figsize=(12, 10.5), facecolor="white")

gs = GridSpec(
    3, 2, figure=fig,
    width_ratios=[3.8, 1.8],
    height_ratios=[1.2, 3.1, 2.8],
    wspace=0.18,
    hspace=0.35
)

ax0 = fig.add_subplot(gs[0, :])
plot_overall(ax0, overall_df)

plot_small_multiples(
    fig,
    gs[1, 0],
    category_df,
    big_title="(b)",
    ncols=4,
    y_label="Accuracy (%)"
)
ax1 = fig.add_subplot(gs[1, 1], polar=True)
plot_radar(ax1, category_df, "Category radar view")

plot_small_multiples(
    fig,
    gs[2, 0],
    question_df,
    big_title="(c)",
    ncols=3,
    y_label="Accuracy (%)"
)
ax2 = fig.add_subplot(gs[2, 1], polar=True)
plot_radar(ax2, question_df, "Question-type radar view")

legend_handles = [
    Patch(facecolor=colors[i], edgecolor="black", label=models[i])
    for i in range(len(models))
]
# fig.legend(
#     handles=legend_handles,
#     loc="upper center",
#     ncol=3,
#     frameon=False,
#     bbox_to_anchor=(0.52, 0.995),
#     fontsize=11
# )

# =========================
# 4. 导出：论文常用格式
# =========================
out_base = "performance_visualization"

# 矢量图
fig.savefig(f"/media/desk16/zhiwei/paper_code/ahgnn_project/plots/result/{out_base}.pdf", facecolor="white")
fig.savefig(f"/media/desk16/zhiwei/paper_code/ahgnn_project/plots/result/{out_base}.svg", facecolor="white")

# 备用高清位图
fig.savefig(f"/media/desk16/zhiwei/paper_code/ahgnn_project/plots/result/{out_base}.png", dpi=600, facecolor="white")

plt.close(fig)

print("Export finished:")
print(f" - {out_base}.pdf")
print(f" - {out_base}.svg")
print(f" - {out_base}.png")