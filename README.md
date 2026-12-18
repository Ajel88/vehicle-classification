# Multi-Class Vehicle Classification

A ten-class vehicle image classifier built with PyTorch (ResNet50 trained from scratch) and an interactive Streamlit demo for live predictions and diagnostic plots.

Course project for *Computer Vision* (Spring 2026), Yunnan University, School of Software and Artificial Intelligence. Course grade: 87/100.

## Method

- Data: a labelled vehicle image dataset of ten classes (Hatchback, Sedan, SUV and others), split into training and validation sets.
- Model selection: ConvNeXt-Small and ConvNeXt-Base trained from scratch underfit on this dataset, so the pipeline uses a ResNet50 classifier with bottleneck blocks.
- Training: ResNet50 from scratch (no ImageNet weights), AdamW (learning rate 0.0005), StepLR (step 6, gamma 0.1), batch size 32, cross-entropy loss, images normalised with ImageNet statistics.
- Demo: `gui.py` (Streamlit) loads the checkpoint and shows class probabilities, ROC/AUC diagnostics and confusion analysis for an uploaded image.

## Results

- Peak training accuracy 99.29%; validation accuracy 71.99% with validation loss 0.0267 at the end of training.
- The report analyses the epoch-6 overfitting divergence, the recovery after the learning-rate drop, and the Hatchback/Sedan/SUV cluster as the main source of confusion.

## Files

- `train.py` — training loop; saves `best_vehicle_model.pth`.
- `dataset.py` — transforms and DataLoader.
- `predict.py` — single-image inference.
- `gui.py` — Streamlit demo.
- `report/` — final report (PDF and DOCX) and presentation.
- `figures/training_metrics.png`, `sample/test.jpg` — training curves and a sample image for the demo.

## How to run

```
pip install -r requirements.txt
python train.py
streamlit run gui.py
```

The trained checkpoint (94 MB) and the dataset are not committed.

Author: Mugdho Ananda Rabidas