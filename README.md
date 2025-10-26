# Obesity Prediction using Random Forest

A machine learning project that predicts obesity levels based on lifestyle and health factors using Random Forest Classifier.

## 📋 Project Overview

This project uses machine learning to classify individuals into different obesity categories based on their:
- Demographic information (age, gender, height, weight)
- Eating habits (high-caloric food consumption, vegetable intake, meal frequency)
- Lifestyle factors (physical activity, technology usage, smoking, alcohol)
- Transportation methods

## 🎯 Objective

To build an accurate multi-class classifier that can predict obesity levels and identify the most important factors contributing to obesity, helping healthcare professionals make data-driven decisions.

## 📊 Dataset

The dataset contains 500 samples with 18 features:

### Features:
- **Gender**: Male/Female
- **Age**: Age of the individual
- **Height**: Height in meters
- **Weight**: Weight in kilograms
- **family_history_with_overweight**: Family history (yes/no)
- **FAVC**: Frequent consumption of high caloric food (yes/no)
- **FCVC**: Frequency of consumption of vegetables (1-3)
- **NCP**: Number of main meals (1-4)
- **CAEC**: Consumption of food between meals
- **SMOKE**: Smoking status (yes/no)
- **CH2O**: Daily water consumption (1-3 liters)
- **SCC**: Calories consumption monitoring (yes/no)
- **FAF**: Physical activity frequency (0-3)
- **TUE**: Time using technology devices (0-2 hours)
- **CALC**: Alcohol consumption frequency
- **MTRANS**: Transportation method used

### Target Variable:
**Obesity** - Obesity level with 7 categories:
1. Insufficient_Weight
2. Normal_Weight
3. Overweight_Level_I
4. Overweight_Level_II
5. Obesity_Type_I
6. Obesity_Type_II
7. Obesity_Type_III

## 🤖 Why Random Forest?

Random Forest was chosen for this project due to several key advantages:

### 1. **High Accuracy**
Random Forest combines predictions from multiple decision trees (ensemble learning), resulting in more accurate predictions than single decision trees. Each tree "votes" and the majority vote determines the final prediction.

### 2. **Handles Mixed Data Types**
Our dataset contains both numerical (age, height, weight) and categorical (gender, eating habits) features. Random Forest naturally handles both types without extensive preprocessing.

### 3. **Feature Importance**
Random Forest provides feature importance scores, helping identify which lifestyle factors most influence obesity levels. This is crucial for healthcare interventions.

### 4. **Reduces Overfitting**
Unlike single decision trees, Random Forest reduces overfitting through bagging (Bootstrap Aggregating) - training multiple trees on different subsets of data and averaging their predictions.

### 5. **Robust to Outliers**
The ensemble approach makes Random Forest less sensitive to outliers and noisy data, which is common in health datasets.

### 6. **Captures Non-Linear Relationships**
Obesity results from complex, non-linear interactions between diet, exercise, genetics, and lifestyle. Random Forest captures these patterns without assuming linear relationships.

### 7. **Multi-Class Classification**
Random Forest efficiently handles multi-class problems (our 7 obesity categories) through majority voting across all trees.

### 8. **Minimal Hyperparameter Tuning**
Random Forest works well with default parameters, making it practical for real-world deployment.




### Running the Project

Simply execute the main script:
python obesity_prediction.py


### What the Script Does:

1. **Loads the dataset** (`obesity_data.csv`)
2. **Performs exploratory data analysis** (EDA)
3. **Preprocesses the data** (encoding, scaling)
4. **Splits data** into training and testing sets (80/20)
5. **Trains Random Forest Classifier** with 100 decision trees
6. **Evaluates model performance** using multiple metrics
7. **Generates visualizations** and saves results

### Output Files:

After running the script, the following files will be generated:

- **feature_importance.csv** - Ranked list of feature importance scores
- **predictions.csv** - Model predictions on the test set
- **confusion_matrix.png** - Heatmap showing prediction accuracy per class
- **feature_importance.png** - Bar chart of top 15 important features
- **model_performance.png** - Comparison of training, testing, and CV accuracy

## 📈 Model Performance

The Random Forest model achieves:
Training Accuracy: 99.59%
Testing Accuracy: 94.56%

### Key Metrics:
- Training Accuracy
- Testing Accuracy
- Cross-Validation Accuracy
- Precision, Recall, F1-Score for each class
- Confusion Matrix

## 📊 Key Findings

The model identifies the most important factors contributing to obesity:
1. Weight and Height (physiological factors)
2. Family history with overweight
3. Eating habits (high-caloric food, vegetables)
4. Physical activity frequency
5. Lifestyle factors (technology usage, transportation)

## 📁 Project Structure

```
obesity-prediction/
│
├── obesity_data.csv              # Dataset
├── obesity_prediction.py         # Main script
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
│
├── Output Files (generated after running):
│   ├── feature_importance.csv
│   ├── predictions.csv
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── model_performance.png
```

## 🔬 Technical Details

### Algorithm: Random Forest Classifier
- **Number of trees**: 100
- **Max depth**: 20
- **Min samples split**: 5
- **Min samples leaf**: 2
- **Random state**: 42 (for reproducibility)

### Preprocessing:
- Label Encoding for categorical variables
- Standard Scaling for numerical features
- Stratified train-test split (80/20)

### Evaluation Metrics:
- Accuracy Score
- Confusion Matrix
- Classification Report (Precision, Recall, F1-Score)
- Cross-Validation (5-fold)

