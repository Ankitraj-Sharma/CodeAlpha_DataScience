# Video & Text Explanation — Task 1: Iris Flower Classification

- **Video File:** [`videos/Task1_Iris_Classification.mp4`](../videos/Task1_Iris_Classification.mp4)
- **Source Code:** [`iris_classification.py`](iris_classification.py) | [`iris_classification.ipynb`](iris_classification.ipynb)
- **GitHub Repository:** https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience

---

## Slide-by-Slide Text Explanation & Visual Guide

### Slide 1 — Overview & Objective
Classify three Iris flower species (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`) from four morphological measurements (`SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`) using leak-free Scikit-learn pipelines.

### Slide 2 — Data Audit & Exploratory Distributions (`outputs/01_eda_distributions.png`)
- Loaded `Iris.csv` (150 raw rows, 6 columns, 0 missing values).
- Dropped the non-informative `Id` column and removed **3 exact feature duplicates** (`150 -> 147` unique records: 50 Versicolor, 49 Virginica, 48 Setosa) prior to splitting so identical rows cannot leak across train and test sets.
- Histograms and boxplots show `Iris-setosa` has noticeably shorter and narrower petals than the other two species.

### Slide 3 — Feature Relationships (`outputs/02_correlation_and_petal_separation.png`)
- `PetalLengthCm` and `PetalWidthCm` correlate strongly ($r = 0.96$).
- `Iris-setosa` forms a completely isolated cluster in petal space, while `Iris-versicolor` and `Iris-virginica` sit adjacent around 4.5–5.1 cm petal length.

### Slide 4 — Model Benchmarking (`outputs/03_model_comparison.png`)
- Split strictly `60% Train (87) / 20% Validation (30) / 20% Test (30)` with stratification **before** fitting `StandardScaler` inside `sklearn.pipeline.Pipeline`.
- Compared 6 classifiers against a `DummyClassifier` majority-class baseline (`0.3420` 5-fold CV accuracy):
  - **SVM (RBF):** `0.9659` 5-fold CV accuracy, `1.0000` validation accuracy
  - **Gradient Boosting:** `0.9576` CV accuracy, `0.9333` validation accuracy
  - **Logistic Regression:** `0.9572` CV accuracy, `1.0000` validation accuracy
  - **Random Forest:** `0.9572` CV accuracy, `0.9667` validation accuracy

### Slide 5 — Held-Out Test Diagnostics (`outputs/04_confusion_matrices.png`)
- Selected **SVM (RBF)** achieved **96.67% test accuracy** (29/30 correct; 95% bootstrap CI `[0.9000, 1.0000]`) and **0.9666 Macro F1**.
- Per-class recall: **100%** for `setosa`, **100%** for `virginica`, **90%** for `versicolor` (1 boundary misclassification).

### Slide 6 — Key Takeaways
- Deduplication and pipeline-isolated scaling ensure trustworthy evaluation.
- Petal dimensions carry the primary discriminative signal for botanical species classification.

---

## LinkedIn Post Template
> Excited to share **Task 1 (Iris Flower Classification)** from my **@CodeAlpha** Data Science Internship!
> Built a leak-free Scikit-learn pipeline (`StandardScaler` + stratified 60/20/20 split + 5-fold CV) comparing 6 classifiers against a baseline—achieving **96.67% test accuracy** and **0.9666 Macro F1** with **SVM (RBF)**.
>
> Full code, executed notebook & visualizations: https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience
> #CodeAlpha #DataScience #MachineLearning #Python #ScikitLearn
