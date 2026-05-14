# mcxrModel

## Overview

`mcxrModel` is the training module for a multimodal large model in this project. It is used to train models that learn from chest X-ray images together with additional clinical information.

## Main Purpose

This folder focuses on model development and training. It is mainly used to:

- train a multimodal chest X-ray model;
- combine visual and clinical inputs in a unified framework;
- run validation and inference for research experiments;
- produce checkpoints and evaluation outputs for downstream use.

## Model Scope

The training pipeline is intended for multimodal learning, where the model can use information such as:

- chest X-ray images;
- view information;
- clinical text;
- structured patient or examination features.

## Typical Workflow

1. Prepare the dataset and metadata.
2. Configure training parameters.
3. Train the multimodal model.
4. Evaluate the trained checkpoint on validation or test data.

## Notes

- Primary purpose here: training and evaluating the multimodal foundation model used by the project.
- This folder is model-centric, while `mcxrAgent` is agent-centric.
