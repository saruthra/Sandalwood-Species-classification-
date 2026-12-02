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

The amount of training data is varied to understand how dataset size affects classification performance.

Training subsets:
- 25% of training data
- 50% of training data
- 75% of training data
- 100% of training data

The validation and testing datasets remain unchanged across experiments.

#### B. Class-Weighted Training

The dataset contains unequal numbers of images across the five species.

Class weighting is used during training to give greater importance to samples belonging to underrepresented classes.

This approach modifies the contribution of each training example to the loss function without generating additional images.

#### C. Hyperparameter Optimization Using Optuna

Optuna is used to search for a suitable learning rate for EfficientNetV2-B2.

Configuration:
- Hyperparameter: Learning rate
- Search range: 0.00001 to 0.001
- Number of trials: 5
- Maximum epochs per trial: 6
- Selection criterion: Minimum validation loss

The best learning rate is then used to retrain the model for up to 15 epochs.

## Experimental Results

### Model Performance

The following results are from the recorded experiments.

| Experiment | Test Accuracy |
|---|---:|
| Baseline EfficientNetV2-B2 | 74.86% |
| Data Scarcity – 25% | 66.67% |
| Data Scarcity – 50% | 71.58% |
| Data Scarcity – 75% | 74.32% |
| Data Scarcity – 100% | 74.86% |
| Optuna-Tuned EfficientNetV2-B2 | 72.13% |

### Baseline Performance

| Metric | Score |
|---|---:|
| Test Accuracy | 74.86% |
| Macro Precision | — |
| Macro Recall | — |
| Macro F1-score | 72.22% |
| Weighted F1-score | 74.46% |

### Optuna-Tuned Model Performance

| Metric | Score |
|---|---:|
| Best Learning Rate | 0.0004204 |
| Best Validation Loss | 0.9404 |
| Test Accuracy | 72.13% |
| Macro Precision | 73.47% |
| Macro Recall | 66.12% |
| Macro F1-score | 68.18% |
| Weighted F1-score | 71.23% |

**Observation:** The baseline model achieved higher test accuracy than the Optuna-tuned model in the recorded experiment. This indicates that hyperparameter optimization does not necessarily guarantee improved test performance.

## Evaluation Metrics

The models are evaluated using:

- **Accuracy:** Measures the overall percentage of correctly classified images.
- **Precision:** Measures how many predicted class samples are correct.
- **Recall:** Measures how many actual class samples are correctly identified.
- **F1-score:** Combines precision and recall.
- **Confusion Matrix:** Visualizes correct predictions and misclassifications across species.

Macro F1-score is particularly useful for evaluating performance across classes with unequal sample counts.

## Technologies Used

- Python
- TensorFlow / Keras
- EfficientNetV2-B2
- Optuna
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Google Drive

## Project Structure

```text
Santalum-Species-Classification/
│
├── notebooks/
│   ├── dataset_preparation.ipynb
│   ├── baseline_model.ipynb
│   ├── data_scarcity_experiment.ipynb
│   ├── class_weighted_training.ipynb
│   └── optuna_hyperparameter_tuning.ipynb
│
├── models/
│   ├── baseline_efficientnetv2b2.keras
│   └── final_tuned_efficientnetv2b2.keras
│
├── results/
│   ├── classification_reports/
│   ├── confusion_matrices/
│   └── experiment_results/
│
├── README.md
└── requirements.txt
```

*Note: This is a suggested repository organization. Adjust the filenames and folders to match the files actually uploaded to GitHub.*

## Future Work

Further investigations include:

- Ensemble-based prediction.
- Test-Time Augmentation (TTA).
- Targeted minority-class augmentation.
- Error analysis and inspection of misclassified images.
- Grad-CAM-based model interpretation.
- Local-feature augmentation guided by model errors and visual explanations.

These investigations aim to improve classification performance and better understand the visual features used by the model.

## Conclusion

This project investigates deep-learning-based classification of five Santalum species using EfficientNetV2-B2.

Through dataset preparation, baseline training, data-scarcity experiments, class-weighted training, and Optuna-based learning-rate optimization, the project studies the impact of different training strategies on classification performance.

The recorded baseline achieved **74.86% test accuracy**, providing a reference point for evaluating further experimental approaches.

## Acknowledgements

We acknowledge the data providers and open biodiversity resources that made the collection of Santalum plant images possible.

---

**Project:** Santalum Species Classification Using Deep Learning  
**Primary Architecture:** EfficientNetV2-B2  
**Task:** Five-Class Image Classification
