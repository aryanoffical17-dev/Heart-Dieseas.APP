# Heart Disease Prediction

A machine learning web application that predicts the risk of heart disease based on patient health parameters.

The project uses a K-Nearest Neighbors (KNN) classification model and provides an interactive interface using Streamlit.

## Features

- Interactive web interface using Streamlit
- Heart disease risk prediction using KNN
- Data preprocessing and cleaning
- Categorical feature encoding using One-Hot Encoding
- Feature scaling using StandardScaler
- Trained machine learning model saved using Joblib
- Real-time prediction from user-provided health information

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib
- Seaborn

## Machine Learning Workflow

The project follows the following machine learning pipeline:

```text
Dataset
   ↓
Data Cleaning
   ↓
Handling Zero Values
   ↓
One-Hot Encoding
   ↓
Train/Test Split
   ↓
Feature Scaling
   ↓
KNN Model Training
   ↓
Model Evaluation
   ↓
Model Serialization
   ↓
Streamlit Application
   ↓
Prediction