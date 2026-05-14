import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


k_values = [1, 3, 5, 10]
text_scores = [100.0, 100.0, 100.0, 100.0]
image_scores = [66.0, 79.0, 82.0, 88.0]
multimodal_scores = [100.0, 100.0, 100.0, 100.0]

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.size"] = 8

fig, ax = plt.subplots(figsize=(4, 3))

ax.plot(k_values, text_scores, marker="o", linewidth=2, label="Text")
ax.plot(k_values, image_scores, marker="s", linewidth=2, label="Image")
ax.plot(k_values, multimodal_scores, marker="^", linewidth=2, linestyle="--", label="Multimodal")

ax.set_xlabel("Top-K")
ax.set_ylabel("Recall (%)")
ax.set_xticks(k_values)
ax.set_ylim(60, 102)
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(frameon=False, loc="lower right")


ax.annotate("Text / Multimodal overlap at 100%",
            xy=(5, 100), xytext=(3.8, 95.5),
            arrowprops=dict(arrowstyle="->", lw=0.8),
            fontsize=9)

plt.tight_layout()
plt.savefig("/media/desk16/zhiwei/paper_code/ahgnn_project/plots/resultrag_recall_curve.pdf")
plt.savefig("/media/desk16/zhiwei/paper_code/ahgnn_project/plots/resultrag_recall_curve.svg")
plt.savefig("/media/desk16/zhiwei/paper_code/ahgnn_project/plots/resultrag_recall_curve.png", dpi=600)
plt.close()