# Heart Attack Risk Prediction

A machine learning pipeline built for Google Colab that preprocesses patient health data and compares three classification models to predict **Heart Attack Risk**.

## Overview

This project takes a tabular health dataset (`heart_attack_prediction_dataset.csv`), cleans and encodes clinical and demographic features, and evaluates multiple classifiers using standard performance metrics and visualizations.

### Models Compared
* **Logistic Regression** (`max_iter=1000`)
* **Random Forest Classifier**
* **Gradient Boosting Classifier**

---

## Dataset & Preprocessing

The script expects a CSV file named `heart_attack_prediction_dataset.csv` containing a binary target column: `Heart Attack Risk`.

**Preprocessing steps:**
1. **Blood Pressure Parsing:** Splits the `Blood Pressure` string (`Systolic/Diastolic`) into two numeric columns: `Systolic_BP` and `Diastolic_BP`.
2. **Feature Removal:** Drops non-predictive identifier/location columns (`Patient ID`, `Country`).
3. **Categorical Encoding:** Applies one-hot encoding (`drop_first=True`) to `Sex`, `Diet`, `Continent`, and `Hemisphere`.
4. **Train/Test Split:** Stratified 80/20 split (`random_state=0`) to preserve class distribution.
5. **Feature Scaling:** Standardizes all features using `StandardScaler` (fit on training data only).

---

## Requirements

Designed to run in **Google Colab**. Core dependencies:

* `pandas`
* `numpy`
* `matplotlib`
* `seaborn`
* `scikit-learn`

If running locally outside Colab, install dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
