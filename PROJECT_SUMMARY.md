Obesity Prediction Project Summary

## Project Overview
This machine learning project successfully implements an obesity prediction system using Random Forest Classifier to classify individuals into 7 different obesity categories based on their lifestyle and health factors.

Key Results:
Model Performance:
- **Training Accuracy**: 99.56%
- **Testing Accuracy**: 94.56%

### Top 5 Most Important Features
1. **Weight** (36.44%) - Most influential predictor
2. **Height** (15.93%) - Second most important
3. **Time Using Technology** (6.14%)
4. **Number of Main Meals** (6.04%)
5. **Physical Activity Frequency** (5.95%)

## Dataset Characteristics

- **Total Samples**: 500 individuals
- **Features**: 16 input features
- **Target Classes**: 7 obesity levels
- **Data Types**: Mixed (numerical and categorical)
- **Train/Test Split**: 80/20 (400/100 samples)


### Algorithm Configuration

RandomForestClassifier(
    n_estimators=100,      # 100 decision trees
    max_depth=20,          # Maximum tree depth
    min_samples_split=5,   # Minimum samples to split
    min_samples_leaf=2,    # Minimum samples at leaf
    random_state=42        # For reproducibility
)


### Preprocessing Pipeline
1. Label Encoding for categorical variables
2. Standard Scaling for numerical features
3. Stratified train-test split
4. 5-fold cross-validation

### Machine Learning Concepts Demonstrated:
- Supervised Learning (Classification)
- Ensemble Methods (Random Forest)
- Feature Engineering and Selection
- Model Evaluation Metrics
- Cross-Validation
- Overfitting Detection
- Data Preprocessing

### Real World Applications:
- Healthcare risk assessment
- Preventive medicine
- Public health screening programs
- Personalized health recommendations
- Clinical decision support systems

## Conclusion

This project successfully demonstrates the application of Random Forest algorithm for obesity prediction. While the model shows high training accuracy, the lower testing accuracy indicates room for improvement through:
- More diverse and larger datasets
- Better feature engineering
- Hyperparameter optimization
- Addressing class imbalance



