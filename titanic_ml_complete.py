"""
Titanic: Machine Learning from Disaster
Module 1: Introduction to ML + Errors, Overfitting, Bias-Variance

This project demonstrates:
1. Complete ML workflow (train/test split mindset)
2. Generalization, overfitting vs underfitting
3. Feature engineering and baseline models
4. Training vs generalization error
5. Bias-variance trade-off via model complexity & CV
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Styling
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*70)
print("TITANIC MACHINE LEARNING PROJECT - MODULE 1")
print("="*70)

# ============================================================================
# STEP 1: LOAD AND EXPLORE DATA
# ============================================================================
print("\n" + "="*70)
print("STEP 1: DATA LOADING AND EXPLORATION")
print("="*70)

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print(f"\nTraining set shape: {train_df.shape}")
print(f"Test set shape: {test_df.shape}")

print("\nFirst few rows of training data:")
print(train_df.head())

print("\nData types and missing values:")
print(train_df.info())

print("\nStatistical summary:")
print(train_df.describe())

print("\nMissing values in training set:")
print(train_df.isnull().sum())

print("\nSurvival rate:")
print(f"Overall: {train_df['Survived'].mean():.2%}")
print(f"By Sex:\n{train_df.groupby('Sex')['Survived'].mean()}")
print(f"\nBy Class:\n{train_df.groupby('Pclass')['Survived'].mean()}")

# ============================================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================================
print("\n" + "="*70)
print("STEP 2: FEATURE ENGINEERING")
print("="*70)

def engineer_features(df):
    """
    Create new features from existing ones
    This demonstrates feature engineering concepts from Module 1
    """
    df = df.copy()
    
    # 1. Family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # 2. Is alone
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # 3. Title extraction from Name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    # Group rare titles
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col',
                                        'Don', 'Dr', 'Major', 'Rev', 'Sir',
                                        'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # 4. Age bands
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['AgeBand'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                           labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
    
    # 5. Fare bands
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    df['FareBand'] = pd.qcut(df['Fare'], 4, labels=['Low', 'Medium', 'High', 'VeryHigh'])
    
    # 6. Cabin deck (first letter)
    df['Deck'] = df['Cabin'].str[0]
    df['Deck'].fillna('Unknown', inplace=True)
    
    return df

# Apply feature engineering
train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

print("\nNew features created:")
print("- FamilySize: Total family members aboard")
print("- IsAlone: Binary indicator if traveling alone")
print("- Title: Extracted from Name (Mr, Mrs, Miss, Master, Rare)")
print("- AgeBand: Age categories")
print("- FareBand: Fare categories")
print("- Deck: Cabin deck letter")

print(f"\nFeatures in dataset: {train_df.columns.tolist()}")

# ============================================================================
# STEP 3: DATA PREPROCESSING
# ============================================================================
print("\n" + "="*70)
print("STEP 3: DATA PREPROCESSING")
print("="*70)

def preprocess_data(train, test):
    """
    Prepare data for ML models
    """
    # Select features for modeling
    feature_cols = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 
                    'FamilySize', 'IsAlone', 'Title', 'AgeBand', 'FareBand']
    
    X_train = train[feature_cols].copy()
    y_train = train['Survived'].copy()
    X_test = test[feature_cols].copy()
    
    # Handle missing values in Embarked
    X_train['Embarked'].fillna(X_train['Embarked'].mode()[0], inplace=True)
    X_test['Embarked'].fillna(X_train['Embarked'].mode()[0], inplace=True)
    
    # Convert categorical to numerical
    categorical_cols = ['Sex', 'Embarked', 'Title', 'AgeBand', 'FareBand']
    X_train = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
    X_test = pd.get_dummies(X_test, columns=categorical_cols, drop_first=True)
    
    # Ensure both sets have same columns
    missing_cols = set(X_train.columns) - set(X_test.columns)
    for col in missing_cols:
        X_test[col] = 0
    
    # Reorder columns to match
    X_test = X_test[X_train.columns]
    
    return X_train, y_train, X_test

X_train_full, y_train_full, X_test_final = preprocess_data(train_df, test_df)

print(f"\nProcessed training features shape: {X_train_full.shape}")
print(f"Feature names: {X_train_full.columns.tolist()}")

# ============================================================================
# STEP 4: TRAIN/VALIDATION SPLIT (ML WORKFLOW CONCEPT)
# ============================================================================
print("\n" + "="*70)
print("STEP 4: TRAIN/VALIDATION SPLIT")
print("="*70)

# Split into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Validation set size: {X_val.shape[0]} samples")
print(f"Test set size: {X_test_final.shape[0]} samples")
print(f"\nThis demonstrates the ML workflow: Train → Validate → Test")

# ============================================================================
# STEP 5: BASELINE MODELS
# ============================================================================
print("\n" + "="*70)
print("STEP 5: BASELINE MODELS")
print("="*70)

# Baseline 1: Predict all die
baseline1_pred = np.zeros(len(y_val))
baseline1_acc = accuracy_score(y_val, baseline1_pred)

# Baseline 2: Predict based on majority class
majority_class = y_train.mode()[0]
baseline2_pred = np.full(len(y_val), majority_class)
baseline2_acc = accuracy_score(y_val, baseline2_pred)

# Baseline 3: Simple rule - women survive, men don't
sex_col = [col for col in X_val.columns if 'Sex_male' in col][0]
baseline3_pred = (X_val[sex_col] == 0).astype(int)  # If not male, survived
baseline3_acc = accuracy_score(y_val, baseline3_pred)

print("\nBaseline Model Performance (Validation Set):")
print(f"1. Predict all die: {baseline1_acc:.4f}")
print(f"2. Predict majority class: {baseline2_acc:.4f}")
print(f"3. Gender-based rule (women survive): {baseline3_acc:.4f}")
print(f"\nBest baseline: {max(baseline1_acc, baseline2_acc, baseline3_acc):.4f}")

# ============================================================================
# STEP 6: MODEL COMPLEXITY & BIAS-VARIANCE TRADE-OFF
# ============================================================================
print("\n" + "="*70)
print("STEP 6: BIAS-VARIANCE TRADE-OFF (Model Complexity)")
print("="*70)

# Test models with varying complexity
models_complexity = {
    'Low Complexity (High Bias)': LogisticRegression(max_iter=1000, C=0.01, random_state=42),
    'Medium Complexity': LogisticRegression(max_iter=1000, C=1, random_state=42),
    'High Complexity (Potential High Variance)': DecisionTreeClassifier(max_depth=None, random_state=42),
    'Regularized Tree (Controlled)': DecisionTreeClassifier(max_depth=3, random_state=42),
}

results_complexity = []

for name, model in models_complexity.items():
    # Train
    model.fit(X_train, y_train)
    
    # Predictions
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    
    # Accuracy
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    
    # Gap between train and validation (indicator of overfitting)
    gap = train_acc - val_acc
    
    results_complexity.append({
        'Model': name,
        'Train Accuracy': train_acc,
        'Validation Accuracy': val_acc,
        'Gap (Overfitting)': gap
    })
    
    print(f"\n{name}:")
    print(f"  Training Accuracy:   {train_acc:.4f}")
    print(f"  Validation Accuracy: {val_acc:.4f}")
    print(f"  Gap (Train - Val):   {gap:.4f}")
    
    if gap > 0.1:
        print(f"  ⚠️  HIGH VARIANCE - Model is overfitting!")
    elif val_acc < 0.7:
        print(f"  ⚠️  HIGH BIAS - Model is underfitting!")
    else:
        print(f"  ✓  Good balance")

# ============================================================================
# STEP 7: LEARNING CURVES (Visualize Overfitting/Underfitting)
# ============================================================================
print("\n" + "="*70)
print("STEP 7: LEARNING CURVES - Diagnosing Bias/Variance")
print("="*70)

def plot_learning_curve(estimator, title, X, y, cv=5):
    """
    Generate learning curve to diagnose bias/variance
    """
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy', random_state=42
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    return train_sizes, train_mean, train_std, val_mean, val_std

# Create learning curves for different models
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Learning Curves: Diagnosing Bias-Variance Trade-off', fontsize=16, fontweight='bold')

models_to_plot = [
    (LogisticRegression(max_iter=1000, C=0.01, random_state=42), 
     'Logistic Regression (High Bias)', axes[0, 0]),
    (DecisionTreeClassifier(max_depth=3, random_state=42), 
     'Decision Tree (max_depth=3)', axes[0, 1]),
    (DecisionTreeClassifier(max_depth=None, random_state=42), 
     'Decision Tree (Unrestricted - High Variance)', axes[1, 0]),
    (RandomForestClassifier(n_estimators=100, random_state=42), 
     'Random Forest (Balanced)', axes[1, 1]),
]

for model, title, ax in models_to_plot:
    train_sizes, train_mean, train_std, val_mean, val_std = plot_learning_curve(
        model, title, X_train_full, y_train_full, cv=5
    )
    
    ax.plot(train_sizes, train_mean, 'o-', color='r', label='Training score')
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                     alpha=0.1, color='r')
    
    ax.plot(train_sizes, val_mean, 'o-', color='g', label='Cross-validation score')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                     alpha=0.1, color='g')
    
    ax.set_xlabel('Training Examples')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(True)
    
    # Add interpretation
    gap = train_mean[-1] - val_mean[-1]
    if gap > 0.1:
        ax.text(0.5, 0.05, 'High Variance (Overfitting)', 
                transform=ax.transAxes, ha='center', 
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    elif val_mean[-1] < 0.7:
        ax.text(0.5, 0.05, 'High Bias (Underfitting)', 
                transform=ax.transAxes, ha='center',
                bbox=dict(boxstyle='round', facecolor='orange', alpha=0.5))

plt.tight_layout()
plt.savefig('learning_curves.png', dpi=300, bbox_inches='tight')
print("\n✓ Learning curves saved as 'learning_curves.png'")
print("\nInterpretation:")
print("- High Bias (Underfitting): Both curves plateau at low accuracy")
print("- High Variance (Overfitting): Large gap between training and validation")
print("- Good Fit: Small gap, both curves at high accuracy")

# ============================================================================
# STEP 8: CROSS-VALIDATION (Proper Evaluation)
# ============================================================================
print("\n" + "="*70)
print("STEP 8: CROSS-VALIDATION for Robust Evaluation")
print("="*70)

models_cv = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree (depth=3)': DecisionTreeClassifier(max_depth=3, random_state=42),
    'Decision Tree (depth=5)': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
}

cv_results = []

print("\n5-Fold Cross-Validation Results:")
print("-" * 70)

for name, model in models_cv.items():
    # Perform 5-fold cross-validation
    cv_scores = cross_val_score(model, X_train_full, y_train_full, 
                                 cv=5, scoring='accuracy')
    
    cv_results.append({
        'Model': name,
        'CV Mean': cv_scores.mean(),
        'CV Std': cv_scores.std(),
        'CV Scores': cv_scores
    })
    
    print(f"\n{name}:")
    print(f"  CV Scores: {cv_scores}")
    print(f"  Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Find best model
best_model_cv = max(cv_results, key=lambda x: x['CV Mean'])
print(f"\n✓ Best model by CV: {best_model_cv['Model']}")
print(f"  Mean Accuracy: {best_model_cv['CV Mean']:.4f}")

# ============================================================================
# STEP 9: FINAL MODEL TRAINING & EVALUATION
# ============================================================================
print("\n" + "="*70)
print("STEP 9: FINAL MODEL TRAINING & EVALUATION")
print("="*70)

# Train final model on full training data
final_model = RandomForestClassifier(n_estimators=100, max_depth=5, 
                                     min_samples_split=10, random_state=42)
final_model.fit(X_train_full, y_train_full)

# Make predictions
train_final_pred = final_model.predict(X_train_full)
train_final_acc = accuracy_score(y_train_full, train_final_pred)

print(f"\nFinal Model: Random Forest")
print(f"Training Accuracy: {train_final_acc:.4f}")
print(f"\nThis is the TRAINING ERROR (optimistic)")
print(f"We expect GENERALIZATION ERROR to be slightly lower")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X_train_full.columns,
    'Importance': final_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(10, 6))
top_features = feature_importance.head(15)
plt.barh(range(len(top_features)), top_features['Importance'])
plt.yticks(range(len(top_features)), top_features['Feature'])
plt.xlabel('Importance')
plt.title('Feature Importance in Final Model')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✓ Feature importance plot saved as 'feature_importance.png'")

# ============================================================================
# STEP 10: GENERATE PREDICTIONS FOR SUBMISSION
# ============================================================================
print("\n" + "="*70)
print("STEP 10: GENERATE KAGGLE SUBMISSION")
print("="*70)

# Predict on test set
test_predictions = final_model.predict(X_test_final)

# Create submission file
submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': test_predictions
})

submission.to_csv('submission.csv', index=False)
print("\n✓ Submission file created: submission.csv")
print(f"  Total predictions: {len(submission)}")
print(f"  Predicted survived: {test_predictions.sum()} ({test_predictions.mean():.2%})")

# ============================================================================
# SUMMARY OF MODULE 1 CONCEPTS
# ============================================================================
print("\n" + "="*70)
print("MODULE 1 CONCEPTS DEMONSTRATED")
print("="*70)

print("""
✓ 1. ML WORKFLOW:
   - Train/Validation/Test split strategy
   - Proper evaluation methodology
   - Feature engineering pipeline

✓ 2. BASELINE MODELS:
   - Established performance benchmarks
   - Simple heuristics vs ML models

✓ 3. TRAINING vs GENERALIZATION ERROR:
   - Compared training accuracy vs validation accuracy
   - Used cross-validation for robust estimates

✓ 4. BIAS-VARIANCE TRADE-OFF:
   - Tested models of varying complexity
   - Visualized with learning curves
   - Low complexity → High Bias (Underfitting)
   - High complexity → High Variance (Overfitting)
   
✓ 5. OVERFITTING vs UNDERFITTING:
   - Demonstrated with Decision Trees (depth control)
   - Learning curves show convergence patterns
   - Gap analysis between train/val accuracy

✓ 6. CROSS-VALIDATION:
   - 5-fold CV for model selection
   - Reduced variance in performance estimates
   - More reliable generalization assessment

✓ 7. FEATURE ENGINEERING:
   - Created domain-informed features
   - Feature importance analysis
   - Impact on model performance
""")

print("\n" + "="*70)
print("PROJECT COMPLETE!")
print("="*70)
print("\nFiles generated:")
print("  1. learning_curves.png - Bias-variance visualization")
print("  2. feature_importance.png - Feature importance plot")
print("  3. submission.csv - Kaggle submission file")
print("\nNext steps:")
print("  - Submit to Kaggle and compare with leaderboard")
print("  - Experiment with different feature engineering")
print("  - Try ensemble methods for better performance")
print("="*70)
