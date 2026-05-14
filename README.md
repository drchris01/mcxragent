# mcxragent

## Overview

This repository contains three related projects for chest X-ray research. Together, they support report evaluation, multimodal agent reasoning, and multimodal model training.

The three subprojects are:

- `CheXbert`: used to compute CE between two radiology reports by converting report text into structured clinical labels.
- `mcxrAgent`: a multimodal medical agent for chest X-ray understanding, report generation, and tool-based reasoning.
- `mcxrModel`: a training project for a multimodal large model that learns from chest X-ray images and clinical information.

## Project Structure

### 1. CheXbert

`CheXbert` is mainly used for report-level clinical evaluation. It labels radiology reports with standardized findings so that a generated report can be compared with a reference report in a structured way.

Typical role in this repository:

- extract findings from report text;
- compare two reports at the clinical label level;
- support CE-related evaluation.

### 2. mcxrAgent

`mcxrAgent` is the multimodal agent component. It is designed to analyze chest X-ray images together with language, external tools, and optional retrieval modules.

Typical role in this repository:

- reason over chest X-ray images and text;
- perform multimodal medical question answering;
- support interactive and tool-augmented workflows.

### 3. mcxrModel

`mcxrModel` is the model training component. It focuses on training and evaluating a multimodal large model for chest X-ray tasks.

Typical role in this repository:

- train multimodal models with image and clinical inputs;
- run validation and inference experiments;
- produce checkpoints and evaluation outputs for downstream use.

## How These Projects Work Together

A typical workflow across the repository is:

1. Train or evaluate a multimodal model in `mcxrModel`.
2. Use the trained model or related tools inside `mcxrAgent` for multimodal reasoning and report generation.
3. Use `CheXbert` to compare generated reports with reference reports through CE-oriented clinical evaluation.

## Summary

In short:

- `CheXbert` handles report comparison and CE-style evaluation.
- `mcxrAgent` handles multimodal agent reasoning.
- `mcxrModel` handles multimodal model training.
