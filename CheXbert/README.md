# CheXbert

## Overview

`CheXbert` is used in this project to compute CE between two radiology reports. It converts free-text chest X-ray reports into structured clinical observation labels, which makes it possible to compare a generated report against a reference report at the label level.

In practice, this folder is mainly used for:

- extracting standardized findings from reports;
- comparing two reports through label-based clinical matching;
- supporting report evaluation in chest X-ray experiments.

## What It Does

CheXbert is a BERT-based radiology report labeler for chest imaging text. Given a report, it predicts a fixed set of chest pathology observations. After both reports are labeled, their outputs can be compared to estimate CE in a clinically meaningful way.

This makes the module useful when you want to evaluate whether a generated report preserves the important medical findings of the reference report.

## Typical Use In This Repository

1. Prepare a reference report and a generated report.
2. Run both reports through CheXbert.
3. Compare the predicted labels to compute CE-related evaluation metrics.

## Notes

- Input: radiology report text.
- Output: structured labels for common chest X-ray findings.
- Primary purpose here: report-to-report clinical evaluation rather than model training.
