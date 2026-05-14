from typing import Dict, Optional, Tuple, Type
from pydantic import BaseModel, Field
import os
import torch
import yaml
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
import jpeg4py as jpeg
from torch.utils.data import DataLoader, ConcatDataset

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool


class ChestXRayClassificationInput(BaseModel):
    """Input for chest X-ray classification using CaMCheX model."""

    image_paths: list = Field(
        ..., description="List of paths to radiology image files (max 4 images)"
    )
    clinical_indication: str = Field(
        "No clinical history available.", description="Clinical indication or history"
    )
    temperature: Optional[float] = Field(None, description="Patient temperature")
    heartrate: Optional[float] = Field(None, description="Patient heart rate")
    resprate: Optional[float] = Field(None, description="Patient respiratory rate")
    o2sat: Optional[float] = Field(None, description="Patient oxygen saturation")
    sbp: Optional[float] = Field(None, description="Patient systolic blood pressure")
    dbp: Optional[float] = Field(None, description="Patient diastolic blood pressure")
    gender: Optional[str] = Field(None, description="Patient gender")


def replicate_dict_values(d, n):
    """
    将字典中的每个值复制n次，返回一个新的字典，
    每个值都变成一个包含n个相同元素的列表。

    :param d: 输入字典
    :param n: 值复制的次数
    :return: 返回新字典，值是原值的列表，长度为n
    """
    return {key: [value] * n for key, value in d.items()}


def get_transforms(target_size):
    """Import the actual get_transforms function from the local dataset module."""
    from .dataset.transforms import get_transforms as original_get_transforms
    # Call with target_size as argument
    return original_get_transforms(target_size)


class CaMCheXClassifierTool(BaseTool):
    """Tool that classifies chest X-ray images using the CaMCheX model for multiple pathologies.

    This tool uses a pre-trained CaMCheX model to analyze chest X-ray images and
    predict the likelihood of various pathologies. The model can classify the following conditions:

    Atelectasis, Calcification of the Aorta, Cardiomegaly, Consolidation, Edema, Emphysema,
    Enlarged Cardiomediastinum, Fibrosis, Fracture, Hernia, Infiltration, Lung Lesion,
    Lung Opacity, Mass, No Finding, Nodule, Pleural Effusion, Pleural Other,
    Pleural Thickening, Pneumomediastinum, Pneumonia, Pneumoperitoneum, Pneumothorax,
    Subcutaneous Emphysema, Support Devices, Tortuous Aorta

    The output values represent the probability (from 0 to 1) of each condition being present in the image(s).
    A higher value indicates a higher likelihood of the condition being present.
    """

    name: str = "camchex_chest_xray_classifier"
    description: str = (
        "A tool that analyzes chest X-ray images using the CaMCheX model and classifies them for 26 different pathologies. "
        "Input should be a list of image paths (max 4), clinical indication, and optional vital signs. "
        "Output is a dictionary of pathologies and their predicted probabilities (0 to 1). "
        "Pathologies include: Atelectasis, Calcification of the Aorta, Cardiomegaly, Consolidation, Edema, Emphysema, "
        "Enlarged Cardiomediastinum, Fibrosis, Fracture, Hernia, Infiltration, Lung Lesion, Lung Opacity, Mass, "
        "No Finding, Nodule, Pleural Effusion, Pleural Other, Pleural Thickening, Pneumomediastinum, Pneumonia, "
        "Pneumoperitoneum, Pneumothorax, Subcutaneous Emphysema, Support Devices, Tortuous Aorta. "
        "Higher values indicate a higher likelihood of the condition being present."
    )
    args_schema: Type[BaseModel] = ChestXRayClassificationInput

    def __init__(self, model_path: str = "save/camchex/last.ckpt", config_path: str = "config.yaml", device: str = "cuda"):
        # Initialize the parent class
        super().__init__()

        # Use object.__setattr__ to bypass Pydantic's validation for internal attributes
        object.__setattr__(self, '_model_path', model_path)
        object.__setattr__(self, '_config_path', config_path)
        object.__setattr__(self, '_device_str', device)
        object.__setattr__(self, '_initialized', False)

    def _ensure_initialized(self):
        """Initialize the tool on first use to avoid Pydantic validation issues."""
        if not self._initialized:
            # Access the stored parameters
            model_path = self._model_path
            config_path = self._config_path
            device_str = self._device_str

            # Now set the actual instance attributes
            object.__setattr__(self, 'model_path', model_path)
            object.__setattr__(self, 'config_path', config_path)
            object.__setattr__(self, 'device', torch.device(device_str if device_str and torch.cuda.is_available() else "cpu"))
            object.__setattr__(self, '_model_loaded', False)
            object.__setattr__(self, 'model', None)
            object.__setattr__(self, 'classes', [
                "Atelectasis", "Calcification of the Aorta", "Cardiomegaly", "Consolidation", "Edema", "Emphysema",
                "Enlarged Cardiomediastinum", "Fibrosis", "Fracture", "Hernia", "Infiltration", "Lung Lesion", "Lung Opacity",
                "Mass", "No Finding", "Nodule", "Pleural Effusion", "Pleural Other", "Pleural Thickening", "Pneumomediastinum",
                "Pneumonia", "Pneumoperitoneum", "Pneumothorax", "Subcutaneous Emphysema", "Support Devices", "Tortuous Aorta"
            ])
            object.__setattr__(self, '_initialized', True)

    def _load_model(self):
        """Load the CaMCheX model if not already loaded."""
        self._ensure_initialized()

        if self._model_loaded:
            return

        # Import model-specific modules inside the function to avoid unnecessary imports
        import sys

        # Load configuration
        with open(self.config_path) as f:
            cfg = yaml.safe_load(f)

        # Import model wrapper and other required modules
        from .model.wrapper import CaMCheX

        # Load the model
        model = CaMCheX.load_from_checkpoint(
            self.model_path,
            **cfg["model"]
        )

        model.eval()
        model.to(self.device)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "_model_loaded", True)

    def _prepare_input_data(self, image_paths, clinical_indication, **vitals):
        """Prepare input data in the format expected by the CaMCheX model."""
        # Ensure initialization before using any attributes
        self._ensure_initialized()

        # Limit to maximum 4 images
        if len(image_paths) > 4:
            image_paths = image_paths[:4]

        # Pad with repeated images if less than 4
        while len(image_paths) < 4:
            image_paths.append(image_paths[-1])  # Repeat the last image

        tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")
        _, transform = get_transforms(1024)  # Assuming 1024 as the target size based on original code

        study_id = 1230  # Placeholder ID
        label = 0  # Placeholder label for prediction

        imgs = []
        view_positions = []

        for i, path in enumerate(image_paths):
            path_resized = path.replace(".jpg", "_resized_1024.jpg")
            actual_path = path_resized if os.path.exists(path_resized) else path

            if os.path.exists(actual_path):
                try:
                    img = jpeg.JPEG(actual_path).decode()
                except jpeg.JPEGRuntimeError as e:
                    print(f"Warning: Failed to load image {actual_path}, using zeros. Error: {e}")
                    img = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                img = np.zeros((224, 224, 3), dtype=np.uint8)

            if transform:
                transformed = transform(image=img)
                img = transformed['image']
                img = np.moveaxis(img, -1, 0)  # Move channel dimension

            imgs.append(img)

            # Determine view position (assuming frontal view as default for files without explicit view)
            view_positions.append(1)  # Frontal view as default

        # Stack images and pad to exactly 4
        img_stack = np.stack(imgs, axis=0)
        img_stack = np.concatenate([img_stack, np.zeros((4-len(imgs), 3, 1024, 1024))], axis=0).astype(np.float32)
        view_positions_padded = np.array(view_positions + [0]*(4-len(imgs)), dtype=np.int64)

        # Process clinical text
        clinical_text = clinical_indication if clinical_indication.strip() != "" else "No clinical history available."
        clinical_tokens = tokenizer(
            clinical_text,
            padding="max_length",
            truncation=True,
            max_length=384,
            return_tensors="pt")
        clinical_input_ids = clinical_tokens["input_ids"].squeeze(0)
        clinical_attention_mask = clinical_tokens["attention_mask"].squeeze(0)

        # Process vital signs/observational data
        obs_fields = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "gender"]
        obs_values = {
            field: str(vitals.get(field, "NA"))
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
            img_stack,
            view_positions_padded,
            clinical_input_ids,
            clinical_attention_mask,
            clinical_obs_input_ids,
            clinical_obs_attention_mask
        )

    def _run(
        self,
        image_paths: list,
        clinical_indication: str = "No clinical history available.",
        temperature: Optional[float] = None,
        heartrate: Optional[float] = None,
        resprate: Optional[float] = None,
        o2sat: Optional[float] = None,
        sbp: Optional[float] = None,
        dbp: Optional[float] = None,
        gender: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, float], Dict]:
        """Classify the chest X-ray images for multiple pathologies using CaMCheX model.

        Args:
            image_paths (list): List of paths to chest X-ray image files (max 4 images).
            clinical_indication (str): Clinical indication or patient history.
            temperature (float, optional): Patient temperature.
            heartrate (float, optional): Patient heart rate.
            resprate (float, optional): Patient respiratory rate.
            o2sat (float, optional): Patient oxygen saturation.
            sbp (float, optional): Patient systolic blood pressure.
            dbp (float, optional): Patient diastolic blood pressure.
            gender (str, optional): Patient gender.
            run_manager (Optional[CallbackManagerForToolRun]): The callback manager for the tool run.

        Returns:
            Tuple[Dict[str, float], Dict]: A tuple containing the classification results
                                           (pathologies and their probabilities from 0 to 1)
                                           and any additional metadata.

        Raises:
            Exception: If there's an error processing the image or during classification.
        """
        try:
            # Ensure initialization before doing anything else
            self._ensure_initialized()

            # Load the model if not already loaded
            self._load_model()
            print("成功加载模型")
            # Prepare input data
            data_tuple = self._prepare_input_data(
                image_paths=image_paths,
                clinical_indication=clinical_indication,
                temperature=temperature,
                heartrate=heartrate,
                resprate=resprate,
                o2sat=o2sat,
                sbp=sbp,
                dbp=dbp,
                gender=gender
            )
            print("成功准备数据")

            # Create batched data for model
            batched_data = []
            # for item in data_tuple[1:]:  # Skip study_id for batching
            for item in data_tuple:  # Skip study_id for batching

                if torch.is_tensor(item):
                    batched_data.append(item.unsqueeze(0).to(self.device))
                else:
                    batched_data.append(torch.tensor(item).unsqueeze(0).to(self.device))

            # Perform inference
            with torch.no_grad():
                logits = self.model(batched_data)
                probs = torch.sigmoid(logits)

            # Create output dictionary mapping class names to probabilities
            output = {}
            for i, cls in enumerate(self.classes):
                output[cls] = float(probs[0, i].item())

            metadata = {
                "image_paths": image_paths,
                "analysis_status": "completed",
                "note": "Probabilities range from 0 to 1, with higher values indicating higher likelihood of the condition.",
                "model_used": "CaMCheX",
            }
            print("输出是",output,metadata)
            return output, metadata
        except Exception as e:
            return {"error": str(e)}, {
                "image_paths": image_paths,
                "analysis_status": "failed",
                "error": str(e),
            }

    async def _arun(
        self,
        image_paths: list,
        clinical_indication: str = "No clinical history available.",
        temperature: Optional[float] = None,
        heartrate: Optional[float] = None,
        resprate: Optional[float] = None,
        o2sat: Optional[float] = None,
        sbp: Optional[float] = None,
        dbp: Optional[float] = None,
        gender: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, float], Dict]:
        """Asynchronously classify the chest X-ray image for multiple pathologies.

        This method currently calls the synchronous version, as the model inference
        is not inherently asynchronous. For true asynchronous behavior, consider
        using a separate thread or process.
        """
        return self._run(
            image_paths=image_paths,
            clinical_indication=clinical_indication,
            temperature=temperature,
            heartrate=heartrate,
            resprate=resprate,
            o2sat=o2sat,
            sbp=sbp,
            dbp=dbp,
            gender=gender,
            run_manager=run_manager
        )
