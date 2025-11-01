# ML Project: Breast Cancer Classification (Medical Dataset)

**Dataset:** Breast Cancer Wisconsin (from sklearn.datasets).  
**Task:** Binary classification (malignant vs benign).

## Steps performed
1. Loaded the dataset and saved a sample CSV (`breast_cancer_data_sample.csv`).
2. Split data into training and test sets (80/20), stratified by class.
3. Standard scaled features for Logistic Regression.
4. Trained two models: Logistic Regression and Random Forest.
5. Evaluated with accuracy, confusion matrix, classification report, and ROC AUC.
6. Saved plots (confusion matrices and ROC curves).

## Summary of results

### LogisticRegression
- Accuracy: **0.9825**
- ROC AUC: **0.9954**

Confusion matrix (rows = true class, columns = predicted class):
```
[[41  1]
 [ 1 71]]
```
Classification report:
```
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        42
      benign       0.99      0.99      0.99        72

    accuracy                           0.98       114
   macro avg       0.98      0.98      0.98       114
weighted avg       0.98      0.98      0.98       114

```

ROC curve saved as `LogisticRegression_roc_curve.png` and confusion matrix saved as `LogisticRegression_confusion_matrix.png`.

### RandomForest
- Accuracy: **0.9561**
- ROC AUC: **0.9937**

Confusion matrix (rows = true class, columns = predicted class):
```
[[39  3]
 [ 2 70]]
```
Classification report:
```
              precision    recall  f1-score   support

   malignant       0.95      0.93      0.94        42
      benign       0.96      0.97      0.97        72

    accuracy                           0.96       114
   macro avg       0.96      0.95      0.95       114
weighted avg       0.96      0.96      0.96       114

```

ROC curve saved as `RandomForest_roc_curve.png` and confusion matrix saved as `RandomForest_confusion_matrix.png`.


## Explanations (short)
- **Accuracy:** Fraction of correct predictions.
- **Confusion Matrix:** Shows true vs predicted labels; useful to see false positives/negatives.
- **Precision / Recall / F1-score:** Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean of precision and recall.
- **ROC curve & AUC:** Plot of True Positive Rate vs False Positive Rate at various thresholds. AUC measures separability: 1.0 is perfect, 0.5 is random.

## Files included
- `breast_cancer_data_sample.csv` - sample of the dataset
- `ml_medical_project.py` - reproducible script
- `{','.join([p.name for p in out_dir.iterdir() if p.suffix in ['.png']])}` - saved plots
- `report.md` - this report

## How to run locally
1. Install required Python packages (example):
```
pip install scikit-learn pandas matplotlib
```
2. Run the script:
```
python ml_medical_project.py
```
3. Inspect saved images and the CSV file in the `ml_medical_project` folder.

---
*End of report*
