# 医学影像标注处理脚本

此项目包含使用XRayPhraseGroundingTool处理医学影像并标注出问题区域的脚本。

## 文件说明

- `demo_grounding.py`: 演示脚本，只处理前5个图像进行测试
- `run_medical_image_grounding.py`: 完整处理脚本，处理所有可用的医学影像
- 结果保存在 `experiments/results/` 目录下

## 功能

- 从 `MIA-Dx.xlsx` 读取医学影像数据
- 将影像描述作为文本提示
- 使用MAIRA-2模型对影像进行处理，识别问题区域
- 在原图上绘制红色框标注问题区域
- 将标注后的图像保存到results目录

## 使用方法

### 运行演示版本（处理前5个图像）
```bash
cd /media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments
python demo_grounding.py
```

### 运行完整版本（处理所有可用图像）
```bash
cd /media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments
python run_medical_image_grounding.py
```

## 输出

- 标注后的图像保存在 `/experiments/results/` 目录中
- 文件名格式为 `grounded_[原始图像编号].png`
- 每个生成的图像都包含检测到的医学发现和相应的边界框

## 技术细节

- 使用MAIRA-2模型进行X光图像短语定位
- 支持中文影像描述
- 自动检测图像格式（JPG/PNG）
- 模型会尝试定位影像描述中提到的异常情况并可视化

## 示例输出

脚本将输出类似以下的信息：
```
Processing record 1/5: DX编号 1
Calling grounding tool for image 1...
Saved grounded image to /path/to/results/grounded_1.png
  Detected findings: 3 findings identified
    - The lungs are hyperinflated.: 1 bounding boxes
    - There is an ill-defined density in the right lower lung.: 1 bounding boxes
    - There is chronic appearing volume loss in the right lower lung.: 1 bounding boxes
```

## 系统要求

- CUDA支持的GPU
- 已安装的MAIRA-2模型在指定路径
- Python环境及所需依赖包