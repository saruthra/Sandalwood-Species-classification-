
# Santalum Species Classification Using Deep Learning

## Project Overview

This project focuses on the automated classification of five *Santalum* plant species using deep learning and computer vision.

A pretrained **EfficientNetV2-B2** architecture is used as the baseline model to classify plant images into five species. The project also investigates the effects of limited training data, class imbalance, and hyperparameter optimization on classification performance.

The main objective is to study how different training strategies influence the performance and reliability of Santalum species classification.

## Species Classification

The model classifies images into the following five species:

1. *Santalum album*
2. *Santalum ellipticum*
3. *Santalum freycinetianum*
4. *Santalum haleakalae*
5. *Santalum paniculatum*

The dataset contains different plant views and contexts, including leaves, flowers, fruits, and whole plants.

## Dataset

Images were collected from multiple sources, including:

- GBIF
- Wikimedia Commons
- Starr Environmental
- Bugwood
- Mendeley Data

### Dataset Preparation

| Description | Number of Images |
|---|---:|
| Original dataset | 1,306 |
| Final cleaned dataset | 1,217 |

Dataset cleaning involved:

- Removing exact duplicate images.
- Identifying and removing cross-species near-duplicates.
- Organizing images into five species categories.

### Final Class Distribution

| Species | Number of Images |
|---|---:|
| Santalum album | 358 |
| Santalum ellipticum | 357 |
| Santalum freycinetianum | 164 |
| Santalum haleakalae | 187 |
| Santalum paniculatum | 151 |
| **Total** | **1,217** |

### Dataset Split

The cleaned dataset was divided using stratified sampling.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 851 | 70% |
| Validation | 183 | 15% |
| Testing | 183 | 15% |
| **Total** | **1,217** | **100%** |

## Methodology

### 1. Image Preprocessing

- Images are resized to 260 × 260 pixels.
- RGB colour channels are used.
- Training-time data augmentation is applied to introduce image variations.

### 2. Baseline Model – EfficientNetV2-B2

A pretrained EfficientNetV2-B2 model with ImageNet weights is used as the feature extraction backbone.

The baseline architecture consists of:

- Pretrained EfficientNetV2-B2 backbone.
- Frozen backbone weights.
- Global Average Pooling layer.
- Dropout layer with a rate of 0.3.
- Dense Softmax classification layer with five output classes.

**Training configuration:**

| Parameter | Configuration |
|---|---|
| Model | EfficientNetV2-B2 |
| Pretrained weights | ImageNet |
| Input size | 260 × 260 × 3 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Dropout | 0.3 |
| Maximum epochs | 15 |
| Early stopping | Validation-based |

### 3. Experimental Studies

The following experiments are conducted to investigate model performance under different training conditions.

#### A. Data Scarcity Experiment

The amount of training data is varied to understand how dataset size
