import pandas as pd

root_dir = "/media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/data/"
data_path = "rag_style_report_eval_iu_20260510_191506.csv"
cxr_data_type = "iu"
# data_path =  "rag_style_report_eval_mimic_20260510_183336.csv"
# cxr_data_type = "mimic"

# result = pd.read_csv(root_dir+data_path)
result = pd.read_csv(root_dir + data_path)

data_type_li = ["ground_truth_report", "generated_report"]
for data_type in data_type_li:
    # 每次循环使用原始数据的副本，或直接取对应列
    temp_df = result[[data_type]].rename(columns={data_type: "Report Impression"})
    temp_df["Report Impression"].to_csv(f"{root_dir}{cxr_data_type}_{data_type}.csv", index=False)




