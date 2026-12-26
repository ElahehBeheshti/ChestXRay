# Chest X-Ray Classification with Traditional ML and ResNet50

Academic exploratory project studying binary classification of normal and pneumonia chest X-rays. This is not a clinical diagnostic system.

## Notebook and data

- [DMfinal_ChestXray.ipynb](DMfinal_ChestXray.ipynb) contains the original experiment and saved results.
- The original notebook references Google Drive folders named `Chest-Xray/train`, `val`, and `test`. The dataset is not bundled in this repository; the exact original dataset edition and provenance have not been independently confirmed.
- The notebook documents 5,216 original training images (1,341 normal, 3,875 pneumonia), 16 validation images, and 624 original test images (234 normal, 390 pneumonia). The classical experiment uses a different random 80/20 split of 5,856 images.

## Methods

- Preprocessing: resizing, contrast enhancement (CLAHE), and image augmentation.
- Classical features: first-order statistics (mean and standard deviation) and local binary patterns.
- Classical models: SVM, random forest, XGBoost and weighted soft-voting ensemble; feature-space SMOTE and hyperparameter tuning with RandomizedSearchCV.
- Deep learning: ImageNet-pretrained ResNet50 transfer learning with a binary classification head.

## Saved notebook results

| Model | Rounded accuracy | Evaluation images |
| --- | ---: | ---: |
| Tuned XGBoost | 86% | 1,172 |
| Voting ensemble | 87% | 1,172 |
| ResNet50 | 79% | 624 |

The classical models and ResNet50 use different experimental splits. These numbers are not a controlled head-to-head model comparison. No claim is made that one approach outperforms the other. The notebook's 97% full-dataset evaluation includes training examples and is **not** an independent test result.

## Reproduction and limitations

Clone the [repository](https://github.com/ElahehBeheshti/ChestXRay), open the notebook in Jupyter or Colab, and supply the original dataset in the documented folder structure. Dependencies include NumPy, OpenCV, scikit-image, scikit-learn, imbalanced-learn, XGBoost, TensorFlow, Matplotlib and Seaborn. The dataset is not included; exact reproduction requires the original data and environment.

For a rigorous follow-up, use a shared patient-separated train/validation/test split for every model; perform augmentation and SMOTE only inside the training folds; tune models and thresholds using validation data; evaluate once on an untouched common test set with accuracy, sensitivity, specificity, confidence intervals and confusion matrices. The original notebook is retained as academic work; this follow-up has not been rerun.
