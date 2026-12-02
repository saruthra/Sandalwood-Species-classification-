# Santalum Species Classification Using Deep Learning

## Project Overview

This project focuses on the automated classification of five *Santalum* plant species using deep learning and computer vision.

An ImageNet-pretrained **EfficientNetV2-B2** architecture is used to classify plant images into five species. The project investigates the effects of data scarcity, class imbalance, fine-tuning, regularization, data augmentation, and hyperparameter optimization on classification performance.

Multiple experimental strategies are evaluated to study their impact on classification accuracy, generalization, and class-wise prediction performance. The final selected model uses **AdamW optimization with dropout regularization**.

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
- Performing image quality checks.

### Final Class Distribution

| Species | Number of Images |
|---|---:|
| *Santalum album* | 358 |
| *Santalum ellipticum* | 357 |
| *Santalum freycinetianum* | 164 |
| *Santalum haleakalae* | 187 |
| *Santalum paniculatum* | 151 |
| **Total** | **1,217** |

### Dataset Split

The cleaned dataset was divided using stratified sampling.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 851 | 70% |
| Validation | 183 | 15% |
| Testing | 183 | 15% |
| **Total** | **1,217** | **100%** |

The validation and test datasets remain unchanged across data-scarcity experiments.

## Methodology

### 1. Image Preprocessing

- Images are resized to 260 × 260 pixels.
- RGB colour channels are used.
- Training-time data augmentation is applied to introduce image variations.
- Validation and test images are evaluated without training augmentation.

Training augmentation includes:

- Random horizontal flipping.
- Random rotation.
- Random zoom.
- Random translation.

### 2. Baseline Model – EfficientNetV2-B2

An ImageNet-pretrained EfficientNetV2-B2 model is used as the baseline feature extraction backbone.

The baseline architecture consists of:

- Pretrained EfficientNetV2-B2 backbone.
- Initially frozen backbone weights.
- Global Average Pooling layer.
- Dropout layer with a rate of **0.2**.
- Dense Softmax classification layer with five output classes.

**Baseline training configuration:**

| Parameter | Configuration |
|---|---|
| Model | EfficientNetV2-B2 |
| Pretrained weights | ImageNet |
| Input size | 260 × 260 × 3 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Dropout | 0.2 |
| Maximum epochs | 15 |
| Early stopping | Validation-based |

### 3. Experimental Studies

The project includes the following completed experiments and analyses.

#### A. Baseline Training

The initial EfficientNetV2-B2 model establishes a reference performance for comparison with subsequent experiments.

#### B. Data Scarcity Experiment

The amount of training data is varied to understand how dataset size affects classification performance.

Training subsets:

- 25% of training data
- 50% of training data
- 75% of training data
- 100% of training data

#### C. Class-Weighted Training

Class weighting is used to address unequal representation among the five species by assigning greater importance to samples from underrepresented classes.

#### D. Hyperparameter Optimization

Optuna is used to search for suitable learning-rate configurations.

The recorded search configuration includes:

- Hyperparameter: Learning rate
- Search range: 0.00001 to 0.001
- Number of trials: 5
- Maximum epochs per trial: 6
- Selection criterion: Minimum validation loss

Additional learning-rate experiments include 2e-5 and 5e-6.

#### E. Fine-Tuning

Selected layers of the pretrained EfficientNetV2-B2 backbone are unfrozen and fine-tuned to adapt the learned representations to the Santalum classification task.

Experiments include Stage 2 fine-tuning and a fine-tuning depth of 60.

#### F. Regularization Using AdamW and Dropout

AdamW optimization and dropout regularization are investigated to improve model generalization.

The dropout rate changes from **0.2 in the initial baseline architecture to 0.3 in the final selected Experiment C model**.

#### G. Targeted Minority-Class Augmentation

Additional augmentation is applied to improve learning for underrepresented species.

#### H. Class-Balanced Targeted Augmentation

A class-balanced targeted augmentation strategy is investigated to address class imbalance and improve minority-class performance.

#### I. Local-Feature Augmentation

Local-feature augmentation is investigated to improve the model's ability to learn relevant visual characteristics from plant images.

#### J. Ensemble-Based Prediction

Ensemble prediction is investigated by combining predictions from multiple trained models.

#### K. Test-Time Augmentation (TTA)

Test-Time Augmentation is investigated by evaluating predictions using transformed versions of input images during inference.

#### L. Grad-CAM Analysis

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualize image regions that contribute to model predictions.

#### M. Misclassification and Error Analysis

Incorrect predictions are examined to identify classification errors, visually similar species, and potential causes of model confusion.

#### N. Visual Inspection of Misclassified Images

Misclassified images are inspected to understand the influence of visual similarities, plant parts, lighting, background, and image quality on model predictions.

## Experimental Results

### 1. Overall Experiment Comparison

The following table presents the recorded ranking of the 14 evaluated experiment configurations based on test accuracy and Macro F1-score.

| Rank | Experiment | Test Accuracy | Macro F1 |
|---:|---|---:|---:|
| 1 | Experiment C – Regularization + AdamW | **84.70%** | **83.40%** |
| 2 | Targeted Minority Augmentation | 82.51% | 81.37% |
| 3 | Local Feature Augmentation | 81.97% | 81.08% |
| 4 | Class-Balanced Targeted Augmentation | 81.42% | 80.60% |
| 5 | Fine-Tuning Depth 60 | 81.42% | 80.54% |
| 6 | Learning Rate 2e-5 | 79.78% | 79.33% |
| 7 | Class Weighted | 77.60% | 77.08% |
| 8 | EfficientNetV2-B2 Stage 2 Retry | 76.50% | 74.87% |
| 9 | Learning Rate 5e-6 | 74.32% | 73.37% |
| 10 | Data Scarcity 100% | 73.77% | 71.29% |
| 11 | Data Scarcity 75% | 72.13% | 69.27% |
| 12 | Data Scarcity 50% | 69.95% | 67.04% |
| 13 | Data Scarcity 25% | 63.93% | 60.44% |
| 14 | EfficientNetV2-B2 Run 02 | 58.47% | 55.06% |

### 2. Final Selected Model – Experiment C

The final selected model is the dropout-regularized EfficientNetV2-B2 architecture trained using AdamW optimization.

**Final model configuration:**

| Parameter | Configuration |
|---|---|
| Architecture | EfficientNetV2-B2 |
| Pretrained weights | ImageNet |
| Optimizer | AdamW |
| Dropout rate | 0.3 |
| Number of classes | 5 |
| Test images | 183 |

**Final test performance:**

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | **84.70%** |
| Macro Precision | **84.40%** |
| Macro Recall | **82.59%** |
| Macro F1-score | **83.40%** |
| Weighted F1-score | **84.70%** |

The final selected model achieved the highest test accuracy and Macro F1-score among the 14 configurations in the experiment comparison.

## Model Interpretation and Visualizations

The project includes:

- Training and validation accuracy curves.
- Confusion matrix for the final selected model.
- Grad-CAM visualizations.
- Misclassification analysis.
- Visual inspection of incorrectly classified images.
- Experimental performance comparisons.

Selected visualizations are available in the `results/` folder.

## Gradio Deployment

A Gradio application was developed as an interactive research prototype for Santalum species classification.

The application supports:

- Uploading plant images for classification.
- Predicting one of the five Santalum species.
- Displaying classification results and confidence scores.
- Rejecting images identified as outside the supported classification scope.
- Visualizing discriminative image regions using Grad-CAM.

The final trained model is maintained separately in Google Drive because of its file size. Its access link is documented in the `models/` folder.

## Technologies Used

- Python
- TensorFlow / Keras
- EfficientNetV2-B2
- Optuna
- AdamW
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Google Drive
- Gradio
- GitHub

## Project Structure

```text
Sandalwood-Species-Classification/
│
├── notebooks/
│   ├── 01_Data_Preprocessing.ipynb
│   ├── 02_Model_Training_and_Evaluation.ipynb
│   └── 03_Gradio_Deployment.ipynb
│
├── data/
│   ├── README.md
│   ├── class_distribution.csv
│   └── dataset_split_summary.csv
│
├── models/
│   └── README.md
│
├── results/
│   ├── README.md
│   ├── training_validation_accuracy.png
│   ├── confusion_matrix.png
│   └── gradcam_visualization.png
│
├── deployment/
├── project-report/
├── research-paper/
├── presentations/
│
├── README.md
└── requirements.txt
```

The complete image dataset and trained model weights are maintained separately in Google Drive. The repository contains project documentation, notebooks, selected evaluation outputs, and access information.

## Conclusion

This project investigates deep-learning-based classification of five Santalum species using EfficientNetV2-B2 transfer learning.

A comprehensive set of experiments evaluates data scarcity, class weighting, fine-tuning depth, learning-rate configurations, AdamW regularization, targeted minority-class augmentation, class-balanced augmentation, local-feature augmentation, ensemble prediction, and Test-Time Augmentation.

Grad-CAM, confusion matrix analysis, and visual inspection of misclassified images provide further insight into model behaviour and prediction errors.

The final selected AdamW-optimized EfficientNetV2-B2 model, using a dropout rate of 0.3, achieved **84.70% test accuracy and 83.40% Macro F1-score** on the 183-image test dataset.

The project also includes a Gradio research prototype for interactive demonstration of the five-class Santalum classification system.

## Acknowledgements

We acknowledge the data providers and open biodiversity resources that made the collection of Santalum plant images possible.

---

**Project:** Santalum Species Classification Using Deep Learning  
**Primary Architecture:** EfficientNetV2-B2  
**Final Optimization:** AdamW with Dropout Regularization  
**Baseline Dropout:** 0.2  
**Final Experiment C Dropout:** 0.3  
**Task:** Five-Class Image Classification
