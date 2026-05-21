# Casting Product Defect Inspection Project Plan

## 1. Problem Definition

- Dataset: `ravirajsinh45/real-life-industrial-dataset-of-casting-product`
- Goal: Classify casting product front images into `def_front` and `ok_front`.
- Business meaning: Detect defective casting products automatically during visual inspection.
- Final output: A Streamlit dashboard that shows model performance, confusion matrix, misclassified images, and improvement ideas.

## 2. Data Summary

- Raw data path: `data/raw/casting_product`
- Main training path: `data/raw/casting_product/casting_data/casting_data/train`
- Main test path: `data/raw/casting_product/casting_data/casting_data/test`
- Train images:
  - `def_front`: 3,758
  - `ok_front`: 2,875
- Test images:
  - `def_front`: 453
  - `ok_front`: 262
- Total main dataset images: 7,348
- Additional 512x512 sample path: `data/raw/casting_product/casting_512x512/casting_512x512`

## 3. EDA And Preprocessing

- Check class distribution and confirm train/test split quality.
- Display representative `def_front` and `ok_front` images.
- Inspect image size, color channels, brightness, blur, and possible duplicates.
- Use resize and normalization for CNN input.
- Apply light augmentation only to training data:
  - random horizontal/vertical flip if product orientation allows it
  - small rotation
  - brightness/contrast jitter
  - random crop or affine transform

## 4. Baseline Modeling

- Baseline 1: Simple CNN trained from scratch.
- Baseline 2: Transfer learning with a lightweight model such as ResNet18 or MobileNetV3.
- Metrics:
  - accuracy
  - precision
  - recall
  - F1-score
  - ROC-AUC
  - confusion matrix
- Priority metric: recall for `def_front`, because missing defective products is usually more costly than false alarms.

## 5. Misclassification Analysis

- Save prediction results with image path, true label, predicted label, and confidence score.
- Review false negatives: defective products predicted as normal.
- Review false positives: normal products predicted as defective.
- Analyze whether errors are caused by:
  - low contrast defects
  - small defect regions
  - lighting or shadow
  - product alignment
  - similar texture between normal and defective products
- Use Grad-CAM or saliency maps after the first working CNN to check where the model is looking.

## 6. Model Improvement Direction

- Tune decision threshold to reduce false negatives.
- Add stronger but realistic augmentation for defect variation.
- Try class-weighted loss if class imbalance affects recall.
- Compare scratch CNN and transfer learning.
- Add hard example mining by retraining with high-confidence mistakes.
- If performance is too high with the original split, create a stricter validation split grouped by visual similarity.

## 7. Streamlit Dashboard

- Page 1: Dataset overview
  - image counts by class
  - sample image grid
  - preprocessing summary
- Page 2: Model performance
  - metric cards
  - confusion matrix
  - ROC curve or precision-recall curve
- Page 3: Misclassification analysis
  - false negative gallery
  - false positive gallery
  - confidence distribution
- Page 4: Improvement report
  - threshold recommendation
  - error pattern summary
  - next experiment backlog

## 8. Suggested Project Structure

```text
Casting_Product_Inspection/
  data/
    raw/
    processed/
  notebooks/
    01_eda.ipynb
    02_baseline_cnn.ipynb
    03_error_analysis.ipynb
  src/
    data.py
    model.py
    train.py
    evaluate.py
  app/
    streamlit_app.py
  models/
  reports/
  PROJECT_PLAN.md
```

## 9. Environment Note

The current machine has an NVIDIA GPU, but the detected driver reports CUDA 11.7. With Python 3.12, a matching official CUDA 11.7 PyTorch wheel was not available from the PyTorch index, so CPU PyTorch was installed for immediate experimentation.

For GPU training, use one of these options:

- Update NVIDIA driver, then install a newer CUDA PyTorch wheel compatible with the updated driver.
- Or create a Python 3.10/3.11 environment and install an older CUDA-compatible PyTorch build if available.

