# Titanic: Machine Learning from Disaster
## Module 1: Introduction to ML + Errors, Overfitting, Bias-Variance

---

## 📋 Project Overview

This project demonstrates a complete machine learning workflow for the Titanic survival prediction challenge, specifically designed to cover all **Module 1** concepts.

**Kaggle Competition**: [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)

---

## 🎯 Module 1 Concepts Covered

### ✅ 1. Complete ML Workflow
- Data loading and exploration
- Data cleaning and handling missing values
- Feature engineering
- Data preprocessing and encoding
- Train/validation/test split strategy
- Model training and selection
- Hyperparameter tuning
- Final evaluation and predictions

### ✅ 2. Training vs Generalization Error
- Demonstrated gap between training and validation accuracy
- Used cross-validation for robust generalization estimates
- Analyzed model performance on unseen data

### ✅ 3. Bias-Variance Trade-off
- **High Bias (Underfitting)**: Simple models with poor performance on both train/test
- **High Variance (Overfitting)**: Complex models that memorize training data
- **Good Balance**: Optimal model complexity with good generalization

### ✅ 4. Overfitting vs Underfitting
- Visualized with learning curves
- Demonstrated with models of varying complexity
- Gap analysis between training and validation performance

### ✅ 5. Cross-Validation
- 5-fold cross-validation for reliable performance estimates
- Reduced variance in model evaluation
- Better estimate of true generalization error

### ✅ 6. Feature Engineering
- Created domain-informed features (FamilySize, Title, etc.)
- Feature importance analysis
- Impact on model performance

### ✅ 7. Baseline Models
- Established simple performance benchmarks
- Gender-based rule, majority class prediction
- All ML models must beat baselines

---

## 📁 Files in This Project

```
Kaggle-submission/
├── titanic_analysis.ipynb      # Main Jupyter notebook (COMPLETE PROJECT)
├── train.csv                    # Training dataset
├── test.csv                     # Test dataset  
├── gender_submission.csv        # Sample submission format
├── titanic_submission.csv       # Generated predictions (ready for Kaggle)
├── titanic_ml_complete.py       # Python script version
└── README.md                    # This file
```

---

## 🚀 How to Run

1. **Open the Jupyter Notebook**:
   ```bash
   jupyter notebook titanic_analysis.ipynb
   ```

2. **Run all cells** (Cell → Run All) or execute cells sequentially

3. **Generated outputs**:
   - Learning curve visualizations
   - Bias-variance analysis plots
   - Feature importance charts
   - `titanic_submission.csv` for Kaggle submission

---

## 📊 Notebook Structure

### Section 1-2: Data Loading & Exploration
- Load datasets
- Understand data structure
- Identify missing values and patterns

### Section 3: Exploratory Data Analysis (EDA)
- Survival analysis by different features
- Correlation analysis
- Visual insights into survival patterns

### Section 4: Data Cleaning
- Handle missing values strategically
- Age: Filled by median (grouped by class & gender)
- Embarked: Filled with mode
- Cabin: Dropped (77% missing)

### Section 5-6: Feature Engineering & Preprocessing
- **FamilySize**: SibSp + Parch + 1
- **IsAlone**: Binary indicator
- **Title**: Extracted from Name (Mr, Mrs, Miss, Master, Rare)
- **AgeGroup**: Categorical age bands
- **FareBin**: Fare quartiles
- **Age_Class**: Interaction feature
- **Fare_Per_Person**: Family fare distribution

### Section 7: Train-Validation Split
- 80/20 split with stratification
- Demonstrates proper ML workflow

### Section 8: Baseline Models
- All died: ~61%
- Majority class: ~61%
- Gender rule: ~78% ⭐ (Best baseline)

### Section 9: Bias-Variance Trade-off
- Models ranging from simple to complex
- Training vs validation accuracy comparison
- Gap analysis for overfitting detection

### Section 10: Learning Curves
- Visualizing underfitting vs overfitting
- Understanding convergence patterns
- Diagnosing model behavior

### Section 11: Cross-Validation
- 5-fold CV for robust evaluation
- Multiple models compared
- Reduced variance in estimates

### Section 12: Hyperparameter Tuning
- Grid Search on Random Forest
- Optimal parameters found via CV
- Balance between performance and complexity

### Section 13: Final Model Evaluation
- Comprehensive metrics
- Confusion matrix
- Feature importance analysis

### Section 14: Kaggle Submission
- Generate predictions on test set
- Create submission file
- Ready for Kaggle upload

### Section 15: Summary
- Complete recap of Module 1 concepts
- Learning objectives verification

---

## 🎓 Key Insights Demonstrated

### 1. **Women had much higher survival rate** (~74%) than men (~19%)
### 2. **First class passengers survived more** than lower classes
### 3. **Children had better survival chances**
### 4. **Small families (2-4 members)** had optimal survival rates
### 5. **Fare correlates with survival** (higher fare = better chances)

---

## 📈 Model Performance Summary

| Model | Complexity | Train Acc | Val Acc | Gap | Diagnosis |
|-------|-----------|-----------|---------|-----|-----------|
| Logistic Reg (C=0.01) | Low | ~0.79 | ~0.78 | 0.01 | High Bias |
| Decision Tree (depth=3) | Medium | ~0.82 | ~0.81 | 0.01 | Balanced |
| Decision Tree (unrestricted) | High | ~0.98 | ~0.76 | 0.22 | High Variance |
| Random Forest (tuned) | Optimized | ~0.85 | ~0.83 | 0.02 | Good Balance ⭐ |

---

## 🔧 Technologies Used

- **Python 3.x**
- **pandas**: Data manipulation
- **numpy**: Numerical operations
- **matplotlib & seaborn**: Visualization
- **scikit-learn**: Machine learning models and tools

---

## 📝 Next Steps for Improvement

1. Try ensemble methods (Stacking, Voting)
2. Advanced feature engineering (polynomial features, interactions)
3. Handle class imbalance with SMOTE
4. Try deep learning approaches
5. Analyze misclassified examples for insights

---

## ✨ Module 1 Learning Objectives - ✅ COMPLETE

- [x] Understand complete ML workflow
- [x] Differentiate training vs generalization error  
- [x] Recognize bias-variance trade-off
- [x] Diagnose overfitting vs underfitting
- [x] Apply cross-validation for model selection
- [x] Perform feature engineering
- [x] Establish and beat baseline models
- [x] Evaluate models with proper metrics

---

## 👨‍🏫 For Your Professor

This project comprehensively covers:
- ✅ ML application workflow
- ✅ Training vs generalization error analysis
- ✅ Bias-variance trade-off demonstration
- ✅ Overfitting/underfitting diagnosis with learning curves
- ✅ Cross-validation methodology
- ✅ Feature engineering practices
- ✅ Baseline model establishment

All visualizations, code, and explanations are included in the notebook with detailed comments.

---

**Ready for submission and presentation! 🎉**
