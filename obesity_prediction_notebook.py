# # Obesity Prediction using Random Forest
#
# Author: [Vejendla.Meenakshi] 
# **Date**: October 2024
#
# ## Project Overview
# This notebook demonstrates obesity level prediction using Random Forest Classifier.
# The model classifies individuals into 7 obesity categories based on lifestyle and health factors.

# ## Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
np.random.seed(42)

# ## 1. Load Data obesity_data.csv
import pandas as pd

# Use raw string for the full file path
df = pd.read_csv('obesity_data.csv')
print("Dataset Shape:", df.shape)
print(df.head())

# ## 2. Exploratory Data Analysis

# ### Dataset Information
df.info()

# ### Statistical Summary
df.describe()

# ### Check Missing Values
df.isnull().sum()

# ### Target Variable Distribution
print("Obesity Level Distribution:")
print(df['Obesity'].value_counts())

print("\nPercentage Distribution:")
print(df['Obesity'].value_counts(normalize=True) * 100)

# ### Visualize Target Distribution
plt.figure(figsize=(12, 6))
df['Obesity'].value_counts().plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Distribution of Obesity Levels', fontsize=16, fontweight='bold')
plt.xlabel('Obesity Category', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ## 3. Data Preprocessing

# ### Separate Features and Target
df['BMI'] = df['Weight'] / (df['Height'] ** 2)


X = df.drop(['Obesity', 'BMI'], axis=1)
y = df['Obesity']

print(f"Features: {X.shape}")
print(f"Target: {y.shape}")

# ### Encode Categorical Variables
label_encoders = {}
categorical_cols = X.select_dtypes(include=['object']).columns

print("\nEncoding categorical columns:")
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    print(f"  - {col}: {len(le.classes_)} categories")

# ### Encode Target Variable
target_encoder = LabelEncoder()
y_encoded = target_encoder.fit_transform(y)
print(f"\nTarget classes: {target_encoder.classes_}")

# ### Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# ## 4. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# ## 5. Model Training: Random Forest

# ### Why Random Forest?
print("""
RANDOM FOREST ADVANTAGES FOR OBESITY PREDICTION:
================================================

1. ENSEMBLE LEARNING: Combines multiple decision trees for better accuracy
2. HANDLES MIXED DATA: Works with both numerical and categorical features
3. FEATURE IMPORTANCE: Identifies key obesity risk factors
4. REDUCES OVERFITTING: Uses bagging to prevent overfitting
5. ROBUST: Less sensitive to outliers in health data
6. NON-LINEAR: Captures complex relationships between lifestyle factors
7. MULTI-CLASS: Efficiently handles 7 obesity categories
8. MINIMAL TUNING: Works well with default parameters
""")

# ### Initialize and Train Model
rf_classifier = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest Classifier...")
rf_classifier.fit(X_train, y_train)
print("Training completed!")

# ## 6. Model Evaluation

# ### Make Predictions
y_pred_train = rf_classifier.predict(X_train)
y_pred_test = rf_classifier.predict(X_test)

# ### Calculate Accuracy
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)

print(f"Training Accuracy: {train_accuracy*100:.2f}%")
print(f"Testing Accuracy: {test_accuracy*100:.2f}%")

# ### Cross-Validation
cv_scores = cross_val_score(rf_classifier, X_scaled, y_encoded, cv=5)
print(f"\nCross-Validation Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*2*100:.2f}%)")

# ### Classification Report
print("\n" + "="*70)
print("CLASSIFICATION REPORT")
print("="*70)
print(classification_report(y_test, y_pred_test,target_names=target_encoder.classes_, digits=3))

# ### Confusion Matrix
cm = confusion_matrix(y_test, y_pred_test)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_encoder.classes_,
            yticklabels=target_encoder.classes_)
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ## 7. Feature Importance Analysis

# ### Get Feature Importances
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_classifier.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# ### Visualize Feature Importance
plt.figure(figsize=(10, 8))
top_15 = feature_importance.head(15)
plt.barh(top_15['Feature'], top_15['Importance'], color='steelblue')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.title('Top 15 Feature Importances', fontsize=16, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ## 8. Model Performance Visualization

metrics = ['Training\nAccuracy', 'Testing\nAccuracy', 'CV Mean\nAccuracy']
scores = [train_accuracy*100, test_accuracy*100, cv_scores.mean()*100]
colors = ['#2ecc71', '#3498db', '#e74c3c']

plt.figure(figsize=(10, 6))
bars = plt.bar(metrics, scores, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Random Forest Model Performance', fontsize=16, fontweight='bold')
plt.ylim(0, 100)

for i, (bar, score) in enumerate(zip(bars, scores)):
    plt.text(bar.get_x() + bar.get_width()/2, score + 1,f'{score:.2f}%', ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.show()

# ## 9. Hyperparameter Tuning (Optional)

print("\n=== Hyperparameter Tuning with GridSearchCV ===")
print("Note: This may take a few minutes...")

# Define parameter grid
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

# Perform grid search
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    cv=3,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_*100:.2f}%")

# Evaluate best model
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
best_accuracy = accuracy_score(y_test, y_pred_best)
print(f"Best Model Test Accuracy: {best_accuracy*100:.2f}%")

# ## 10. Save Results

# Save feature importance
feature_importance.to_csv('feature_importance.csv', index=False)
print("\nFeature importance saved to 'feature_importance.csv'")

# Save predictions
predictions_df = pd.DataFrame({
    'Actual': target_encoder.inverse_transform(y_test),
    'Predicted': target_encoder.inverse_transform(y_pred_test)
})
predictions_df.to_csv('predictions.csv', index=False)
print("Predictions saved to 'predictions.csv'")

print("\n" + "="*70)
print("Analysis Complete!")
print("="*70)
