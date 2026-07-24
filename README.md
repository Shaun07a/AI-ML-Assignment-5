# Employee Attrition Prediction using Decision Tree and Random Forest Classification

## Objective

The objective of this project is to develop Decision Tree and Random Forest classification models to predict employee attrition based on demographic, professional, and work-related attributes. The project also compares the performance of both models using standard classification metrics.

---

## Dataset Link

IBM HR Analytics Employee Attrition & Performance Dataset

https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

---

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## Methodology

1. Load the dataset using Pandas.
2. Display the first five records, dataset information, and summary statistics.
3. Check for missing values.
4. Remove unnecessary columns (`EmployeeCount`, `EmployeeNumber`, and `Over18`).
5. Encode categorical variables using Label Encoding.
6. Split the dataset into 80% training data and 20% testing data.
7. Train a Decision Tree classifier.
8. Train a Random Forest classifier with 100 estimators.
9. Evaluate both models using:
   - Accuracy Score
   - Precision
   - Recall
   - F1-Score
10. Generate confusion matrices for both models.
11. Plot the feature importance for the Random Forest classifier.

---

## Results

Both classifiers successfully predicted employee attrition. The Random Forest classifier generally achieved better performance than the Decision Tree classifier due to its ensemble learning approach. The feature importance plot identified the most influential factors affecting employee attrition.

---

## Model Comparison

The Decision Tree model is simple and interpretable but is more prone to overfitting. The Random Forest model combines multiple decision trees, resulting in improved prediction accuracy, better generalization, and reduced overfitting.

---

## Conclusion

The Random Forest classifier outperformed the Decision Tree classifier in predicting employee attrition. By combining predictions from multiple trees, Random Forest provides more reliable and accurate results. Although it requires more computational resources, it offers better performance for this dataset and is well suited for employee attrition prediction tasks.
