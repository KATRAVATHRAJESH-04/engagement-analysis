# Phase 9D: Controlled Improvement Experiments

**Date**: 2026-09-08 01:06:52  
**Frozen baseline**: `video_temporal_transformer_daisee_v1.pt` (UNTOUCHED)  
**Test set**: LOCKED (not evaluated)  
**Selection metric**: Internal Dev Holdout Macro F1

---

## Summary Comparison

| Exp | Loss Strategy | Dev Acc | Bal Acc | Macro F1 | W-F1 | VL Recall | L Recall | H Recall | VH Recall | Best Epoch |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | CE + class weights (baseline repro) | 57.91% | 47.86% | **47.51%** | 56.72% | 53.3% | 16.2% | 48.0% | 73.9% | 1 |
| **B** | Focal Loss gamma=2 + class weights | 54.72% | 52.38% | **47.02%** | 54.64% | 60.0% | 37.1% | 39.9% | 72.5% | 2 |
| **C** | Label Smoothing eps=0.1 + class weights | 2.32% | 23.81% | **7.22%** | 1.69% | 66.7% | 28.6% | 0.0% | 0.0% | 5 |
| **D** | Ordinal Aux Loss CE+0.5*MSE + class weights | 59.54% | 50.59% | **50.63%** | 59.33% | 53.3% | 24.8% | 49.8% | 74.5% | 4 |

**Winner: Experiment D** (Ordinal Aux Loss CE+0.5*MSE + class weights) Dev Macro F1 = **50.63%**

---

## Frozen Baseline Reference

| Set | Acc | Macro F1 |
| :--- | :---: | :---: |
| Official Validation | 41.02% | 27.31% |
| Official Test (LOCKED) | 45.91% | 31.64% |
| Internal Dev Holdout (frozen) | 57.28% | ~50% est. |

---

## Experiment A: CE + class weights (baseline repro)

| Class | F1 | Recall | Predicted | True |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 50.00% | 53.33% | 17 | 15 |
| **Low** | 21.66% | 16.19% | 52 | 105 |
| **High** | 53.97% | 48.05% | 640 | 820 |
| **Very High** | 64.41% | 73.89% | 1016 | 785 |

## Experiment B: Focal Loss gamma=2 + class weights

| Class | F1 | Recall | Predicted | True |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 50.00% | 60.00% | 21 | 15 |
| **Low** | 24.38% | 37.14% | 215 | 105 |
| **High** | 48.52% | 39.88% | 528 | 820 |
| **Very High** | 65.18% | 72.48% | 961 | 785 |

## Experiment C: Label Smoothing eps=0.1 + class weights

| Class | F1 | Recall | Predicted | True |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 1.23% | 66.67% | 1613 | 15 |
| **Low** | 27.65% | 28.57% | 112 | 105 |
| **High** | 0.00% | 0.00% | 0 | 820 |
| **Very High** | 0.00% | 0.00% | 0 | 785 |

## Experiment D: Ordinal Aux Loss CE+0.5*MSE + class weights

| Class | F1 | Recall | Predicted | True |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 57.14% | 53.33% | 13 | 15 |
| **Low** | 21.49% | 24.76% | 137 | 105 |
| **High** | 56.24% | 49.76% | 631 | 820 |
| **Very High** | 67.67% | 74.52% | 944 | 785 |
