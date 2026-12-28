# Diabetes Prediction

A supervised classification project on patient health data, built during a two-week machine learning internship at WE (Telecom Egypt). Four classifiers are compared on a held-out test set, the best is tuned with a grid search, and the final model is served through a small Flask web app.

## Data

`data/diabetes.csv` is the Pima Indians Diabetes dataset: 768 patient records with eight numeric features (pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, age) and a binary outcome.

Several features use zero as a stand-in for a missing measurement. Those zeros are treated as missing and imputed rather than used as real values.

## Approach

1. Replace the impossible zeros with missing values, then impute them.
2. Scale the features.
3. Split into training and test sets.
4. Train and compare four classifiers on the test set.
5. Tune the strongest one with a grid search over a stratified five-fold split.
6. Save the model and the two preprocessing objects, then serve them from Flask.

## Results

Comparison on the held-out test set, before tuning:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.7651 | 0.7222 | 0.5098 | 0.5977 | 0.8029 |
| Decision tree | 0.7584 | 0.6596 | 0.6078 | 0.6327 | 0.7223 |
| Random forest | 0.7852 | 0.7317 | 0.5882 | 0.6522 | 0.8068 |
| SVM (RBF) | 0.7517 | 0.7333 | 0.4314 | 0.5432 | 0.8159 |

The random forest had the best accuracy and the best F1 of the four, so it was the one carried forward. The SVM scored a slightly higher ROC-AUC but was the weakest model on accuracy and recall.

Tuning used `GridSearchCV` over `n_estimators`, `max_depth`, `min_samples_split` and `min_samples_leaf`, scored on ROC-AUC across a stratified five-fold split. The best combination was 300 trees, `max_depth=5`, `min_samples_split=2`, `min_samples_leaf=2`.

On the test set the tuned model scored 0.77 accuracy, 0.75 precision, 0.47 recall and 0.58 F1. That is not an improvement on the untuned comparison figure, and it should not be presented as one: the grid search selected on cross-validated ROC-AUC, not on test accuracy, and the test set is small (149 records, 51 of them positive), so a difference of this size is within noise. The honest reading is that tuning confirmed the default forest was already close to the best this feature set supports.

The low recall is the number worth attention. The model misses roughly half the positive cases, which matters more than accuracy in a screening context.

Feature importance from the tuned forest puts glucose first by a wide margin (0.30), then BMI (0.19) and age (0.12).

## Running the app

```
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000` and enter the eight measurements. The app loads `model/model.pkl`, `model/scaler.pkl` and `model/imputer.pkl`, applies the same impute-then-scale pipeline used in training, and returns the prediction with its probability.

## Files

- `notebook.ipynb` — the full analysis, from loading the data to saving the artifacts
- `app.py` — the Flask application
- `templates/` — the two pages it renders
- `model/` — the trained random forest, the scaler and the imputer
- `data/diabetes.csv` — the dataset
