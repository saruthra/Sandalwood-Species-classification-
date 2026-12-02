# Experimental Results

This folder contains selected evaluation results and visualizations from the Santalum species classification project.

## Final Model Performance

The selected EfficientNetV2-B2 model, optimized using AdamW with dropout regularization, achieved the following results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | 84.70% |
| Macro Precision | 84.40% |
| Macro Recall | 82.59% |
| Macro F1-Score | 83.40% |
| Weighted F1-Score | 84.70% |

## Result Visualizations

### 1. Training and Validation Accuracy
`training_validation_accuracy.png`

Illustrates the changes in training and validation accuracy across epochs.

### 2. Confusion Matrix
`confusion_matrix.png`

Presents the classification performance across the five Santalum species by comparing actual and predicted labels.

### 3. Grad-CAM Visualization
`gradcam_visualization.png`

Highlights image regions that contribute to the model's predictions, providing visual insight into model attention.

## Evaluation Dataset

- Number of test images: 183
- Number of species classes: 5

For the complete experimental methodology and additional evaluation details, refer to the [Model Training and Evaluation Notebook](../notebooks/02_Model_Training_and_Evaluation.ipynb).<img width="790" height="490" alt="training_validation_accuracy" src="https://github.com/user-attachments/assets/90d8b065-0c46-4a11-b7d9-6112ffd7646a" />
