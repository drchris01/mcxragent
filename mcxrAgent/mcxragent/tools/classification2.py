import os
import torch
import yaml
import numpy as np
import pandas as pd
import lightning.pytorch as pl
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, ConcatDataset
import jpeg4py as jpeg

os.chdir("/media/desk16/zhiwei/paper_code/ahgnn_project/CaMCheX/CaMCheX")

from ..dataset.dataset import SingleViewDataset, CaMCheXDataset
from ..dataset.transforms import get_transforms
import pandas as pd

from .model.wrapper import CaMCheX
from ..dataset.datamodule import CaMCheXDataModule


def replicate_dict_values(d, n):
    """
    将字典中的每个值复制n次，返回一个新的字典，
    每个值都变成一个包含n个相同元素的列表。

    :param d: 输入字典
    :param n: 值复制的次数
    :return: 返回新字典，值是原值的列表，长度为n
    """
    return {key: [value] * n for key, value in d.items()}




test_data = pd.read_csv("data/test.csv")
label_cols = [
     "Atelectasis", "Calcification of the Aorta", "Cardiomegaly", "Consolidation", "Edema", "Emphysema",
    "Enlarged Cardiomediastinum", "Fibrosis", "Fracture", "Hernia", "Infiltration", "Lung Lesion", "Lung Opacity",
    "Mass", "No Finding", "Nodule", "Pleural Effusion", "Pleural Other", "Pleural Thickening", "Pneumomediastinum",
    "Pneumonia", "Pneumoperitoneum", "Pneumothorax", "Subcutaneous Emphysema", "Support Devices", "Tortuous Aorta"
]
input_col = ['study_id','path', 'ViewPosition', 'clinical_indication', 'temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp', 'gender']
path_dict = test_data[["ViewPosition","path"]].iloc[:4,:].to_dict(orient='list')
input_data = test_data[input_col].iloc[0,:].to_dict()
text_dict = replicate_dict_values(input_data,len(path_dict["path"]))
text_dict.update(path_dict)
input_df= pd.DataFrame(text_dict)

def obtain_single_sample(df):
    tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")
    _,transform = get_transforms(1024)
    study_id = 1230
    if len(df) > 4:
        df = df.sample(4)
    label=0
    imgs = []
    view_positions = []
    for i in range(len(df)):
        path = df.iloc[i]["path"]
        path_resized = path.replace(".jpg", "_resized_1024.jpg")
        path = path_resized if os.path.exists(path_resized) else path
        if os.path.exists(path):
            # img = jpeg.JPEG(path).decode()
            try:
                img = jpeg.JPEG(path).decode()
            except jpeg.JPEGRuntimeError as e:
                print(f"Warning: Failed to load image {path}, skipping. Error: {e}")
                # 返回一个全零图片或者随机噪声，保证 batch 大小一致
                # import numpy as np
                img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            # raise FileNotFoundError(f"Neither resized nor original image found: {path}")
        if transform:
            transformed = transform(image=img)
            img = transformed['image']
            img = np.moveaxis(img, -1, 0)
        imgs.append(img)
        vp = df.iloc[i].get("ViewPosition", "").upper()
        if vp in ["AP", "PA", "FRONTAL"]:
            view_positions.append(1)
        elif vp in ["LATERAL", "LL"]:
            view_positions.append(2)
        else:
            view_positions.append(0)
    img = np.stack(imgs, axis=0)
    img = np.concatenate([img, np.zeros((4-len(df), 3, 1024, 1024))], axis=0).astype(np.float32)
    view_positions = np.array(view_positions + [0]*(4-len(df)), dtype=np.int64)
    clinical_text = df.iloc[0].get("clinical_indication", "")
    if pd.isna(clinical_text) or clinical_text.strip() == "":
        clinical_text = "No clinical history available."
    clinical_tokens = tokenizer(
        clinical_text,
        padding="max_length",
        truncation=True,
        max_length=384,
        return_tensors="pt")
    clinical_input_ids = clinical_tokens["input_ids"].squeeze(0)
    clinical_attention_mask = clinical_tokens["attention_mask"].squeeze(0)
    obs_fields = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "gender"]
    obs_values = {
        field: str(df.iloc[0].get(field)) if not pd.isna(df.iloc[0].get(field)) else "NA"
        for field in obs_fields
    }
    obs_text = " | ".join([
        f"Temperature: {obs_values['temperature']}",
        f"Heart rate: {obs_values['heartrate']}",
        f"Respiratory rate: {obs_values['resprate']}",
        f"O2 Saturation: {obs_values['o2sat']}",
        f"Systolic BP: {obs_values['sbp']}",
        f"Diastolic BP: {obs_values['dbp']}",
        f"Gender: {obs_values['gender']}"
    ])        
    clinical_obs_tokens = tokenizer(
        obs_text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    clinical_obs_input_ids = clinical_obs_tokens["input_ids"].squeeze(0)
    clinical_obs_attention_mask = clinical_obs_tokens["attention_mask"].squeeze(0)
    return (
        study_id,
        img,  
        view_positions,  
        clinical_input_ids,
        clinical_attention_mask,
        clinical_obs_input_ids,
        clinical_obs_attention_mask
    ),  label

# print(0/0)
# =============================
# 1️⃣ 读取配置
# =============================
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# =============================
# 2️⃣ 初始化 datamodule
# =============================
datamodule = CaMCheXDataModule(**cfg["data"])
datamodule.setup("predict")

dataset = datamodule.pred_dataset



# =============================
# 3️⃣ 加载模型
# =============================
ckpt_path = "save/camchex/last.ckpt"

model = CaMCheX.load_from_checkpoint(
    ckpt_path,
    **cfg["model"]
)

model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# =============================
# 4️⃣ 取一个样本

# =============================

(data_tuple, label) = obtain_single_sample(input_df)

# data_tuple 是长度为 7 的 tuple
# 需要给每个 tensor 加 batch 维度

batched_data = []

for item in data_tuple:
    if torch.is_tensor(item):
        batched_data.append(item.unsqueeze(0).to(device))
    elif isinstance(item, str):
        # study_id 保持 list 形式
        batched_data.append([item])
    else:
        batched_data.append(torch.tensor(item).unsqueeze(0).to(device))

# =============================
# 5️⃣ 推理
# =============================
with torch.no_grad():
    logits = model(batched_data)
    probs = torch.sigmoid(logits)





# =============================
# 6️⃣ 打印结果
# =============================
classes = cfg["model"]["classes"]

print("Study ID:", data_tuple[0])
print("\nPredictions:")

for i, cls in enumerate(classes):
    print(f"{cls:30s} : {probs[0, i].item():.4f}")