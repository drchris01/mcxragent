from pathlib import Path
import os
import torch
import yaml

os.chdir(Path(__file__).resolve().parent)

from model.wrapper import Mcxr
from dataset.datamodule import McxrDataModule

# =============================
# 1️⃣ Load the configuration
# =============================
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# =============================
# 2️⃣ Initialize the datamodule
# =============================
datamodule = McxrDataModule(**cfg["data"])
datamodule.setup("predict")

dataset = datamodule.pred_dataset

# =============================
# 3️⃣ Load the model
# =============================
ckpt_path = "save/mcxr/last.ckpt"

model = Mcxr.load_from_checkpoint(
    ckpt_path,
    **cfg["model"]
)

model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# =============================
# 4️⃣ Fetch one sample



# =============================
(data_tuple, label) = dataset[0]

# data_tuple is a length-7 tuple
# Add a batch dimension to each tensor

batched_data = []

for item in data_tuple:
    if torch.is_tensor(item):
        batched_data.append(item.unsqueeze(0).to(device))
    elif isinstance(item, str):
        # study_id Keep as a list
        batched_data.append([item])
    else:
        batched_data.append(torch.tensor(item).unsqueeze(0).to(device))

# =============================
# 5️⃣ Run inference
# =============================
with torch.no_grad():
    logits = model(batched_data)
    probs = torch.sigmoid(logits)

# =============================
# 6️⃣ Print results
# =============================
classes = cfg["model"]["classes"]

print("Study ID:", data_tuple[0])
print("\nPredictions:")

for i, cls in enumerate(classes):
    print(f"{cls:30s} : {probs[0, i].item():.4f}")