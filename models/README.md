# Trained Models

This folder contains information about the trained deep learning model developed for Santalum species classification.

## Final Selected Model

- **Model File:** `best_regularized_model.keras`
- **Architecture:** EfficientNetV2-B2
- **Pretrained Weights:** ImageNet
- **Optimizer:** AdamW
- **Dropout:** 0.3
- **Number of Classes:** 5

## Model Performance

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | 84.70% |
| Macro Precision | 84.40% |
| Macro Recall | 82.59% |
| Macro F1-Score | 83.40% |
| Weighted F1-Score | 84.70% |

Evaluation was performed on 183 test images.

## Download the Trained Model

The final trained model (60.2 MB) is hosted on Google Drive.

[Download best_regularized_model.keras](https://drive.google.com/file/d/1FRuJwwYUJ80pUX2Qp4wGm_gBGKTS0BQe/view?usp=sharing)

## Model Usage

Download the model file before loading it in the Gradio application.

For details about the training process and evaluation, refer to the Model Training and Evaluation Notebook.

Download the model file before loading it in the Gradio application.

For details about the training process and evaluation, refer to the [Model Training and Evaluation Notebook](../notebooks/02_Model_Training_and_Evaluation.ipynb).
