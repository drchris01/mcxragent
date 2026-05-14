import operator
import warnings
from typing import *
import traceback
from pathlib import Path
import sys

import os
import torch
from dotenv import load_dotenv
from IPython.display import Image
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from transformers import logging
import matplotlib.pyplot as plt
import numpy as np
import re

import json
import base64
import mimetypes
import openai
import glob
import time
import logging
from datetime import datetime
from tenacity import retry, wait_exponential, stop_after_attempt
import pandas as pd

warnings.filterwarnings("ignore")
_ = load_dotenv()

os.environ["export OPENAI_MODEL"]="gpt-4.1-mini"

# Setup directory paths
ROOT = str((Path.cwd().resolve() / "..").resolve())
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mcxragent.agent import *
from mcxragent.tools import *
from mcxragent.utils import *

PROMPT_FILE = f"{ROOT}/mcxragent/docs/system_prompts.txt"
MODEL_DIR = f"/media/desk16/zhiwei/.cache/huggingface/cxragent"
device = "cuda"

def get_tools():
    # Initialize the grounding tool which is the main focus of this script
    grounding_tool = XRayPhraseGroundingTool(
        cache_dir="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/maira-2",
        temp_dir="temp",
        device=device,
        load_in_8bit=True
    )

    return [grounding_tool]


def _load_local_image_as_data_url(image_path):
    """Load local image as data URL"""
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg"

    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")

    data_url = f"data:{mime_type};base64,{encoded}"
    return data_url


def process_medical_images_with_grounding():
    """
    Process medical images using the grounding tool to highlight problematic areas
    based on the radiological descriptions.
    """
    # Load the Excel data
    excel_path = "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/data/MIA-Dx.xlsx"
    df = pd.read_excel(excel_path)

    # Get the grounding tool
    tools = get_tools()
    grounding_tool = tools[0]

    # Define the output directory for results
    results_dir = "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/results"

    print(f"Processing {len(df)} medical records...")

    # Iterate through the dataset
    for idx, row in df.iterrows():
        dx_number = row['DX编号']  # DX编号 corresponds to image filename
        image_description = row['影像描述']  # 影像描述 is the radiological description

        # Try different file extensions as images might be in different formats
        image_extensions = ['.JPG', '.jpg', '.png', '.PNG', '.jpeg', '.JPEG']
        image_path = None

        for ext in image_extensions:
            potential_path = f"/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/data/MIA/{dx_number}{ext}"
            if os.path.exists(potential_path):
                image_path = potential_path
                break

        # Check if the image exists
        if not image_path or not os.path.exists(image_path):
            print(f"Image not found for DX编号 {dx_number} with any extension: {image_path}")
            continue

        # Check if the image exists
        if not os.path.exists(image_path):
            print(f"Image not found for DX编号 {dx_number}: {image_path}")
            continue

        print(f"Processing record {idx+1}/{len(df)}: DX编号 {dx_number}")

        # Load the image as data URL
        try:
            image_data_url = _load_local_image_as_data_url(image_path)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            continue

        # Create a prompt for the grounding tool
        # The tool will identify problematic areas mentioned in the description
        prompt = f"Based on this chest X-ray image, identify and highlight areas that correspond to abnormalities mentioned in this description: '{image_description}'. Focus on regions that show pathological changes."

        # Call the grounding tool to identify and highlight problem areas
        try:
            result = grounding_tool._run(prompt, image_data_url)

            # Save the result - this would be the image with highlighted areas
            # The exact format of the result depends on the tool implementation
            result_filename = f"grounded_{dx_number}.JPG"
            result_path = os.path.join(results_dir, result_filename)

            # Extract the processed image from the result and save it
            # Note: The exact way to extract and save the image depends on the grounding tool's output
            if hasattr(result, 'get') and 'image_path' in result:
                # If result contains a path to the processed image
                processed_image_path = result['image_path']

                # Copy or move the processed image to the results folder
                import shutil
                if os.path.exists(processed_image_path):
                    shutil.copy2(processed_image_path, result_path)
                    print(f"Saved grounded image to {result_path}")
            elif isinstance(result, dict) and 'image' in result:
                # If result contains image data directly
                with open(result_path, 'wb') as f:
                    f.write(base64.b64decode(result['image']))
                print(f"Saved grounded image to {result_path}")
            else:
                # If the result is the image path itself
                if isinstance(result, str) and os.path.exists(result):
                    import shutil
                    shutil.copy2(result, result_path)
                    print(f"Saved grounded image to {result_path}")

        except Exception as e:
            print(f"Error processing image {dx_number} with grounding tool: {e}")
            traceback.print_exc()

        # Optional: Add delay to prevent overwhelming the system
        time.sleep(0.5)


def main():
    print("Starting medical image processing with grounding...")
    process_medical_images_with_grounding()
    print("Processing completed!")


if __name__ == "__main__":
    main()