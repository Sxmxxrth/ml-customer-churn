import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

@st.cache_resource
def prepare_model():
    # Simulate an imbalanced churn dataset (90% stay, 10% churn)
    X, y = make_classification(n_samples=5000, n_features=10, n_informative=5, 
                               n_redundant=2, weights=[0.90], random_state=42)
    
    feature_names = [f"Feature_{i}" for i in range(10)]
    df = pd.DataFrame(X, columns=feature_names)
    df['Churn'] = y
    
    # Split before SMOTE to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(df.drop('Churn', axis=1), df['Churn'], test_size=0.2, random_state=42)
    
    # Apply SMOTE to balance the training data
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_smote, y_train_smote)
    
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    return df, model, cm, X_train, y_train, y_train_smote

st.title("📉 Customer Churn Prediction (with SMOTE)")
st.markdown("An advanced pipeline showcasing how to handle **highly imbalanced datasets** in Machine Learning using Synthetic Minority Over-sampling Technique (SMOTE) and a Random Forest Classifier.")

with st.spinner("Simulating data and training model..."):
    df, model, cm, X_train, y_train, y_train_smote = prepare_model()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Why use SMOTE?")
    st.write("In real-world churn datasets, the vast majority of customers do NOT churn. If a model just guesses 'No' every time, it gets 90% accuracy but learns nothing. SMOTE synthesizes new examples of the minority class (Churn=Yes) so the model learns the actual pattern.")
    
    st.info(f"**Original Training Set (Imbalanced):**\\nClass 0 (Stayed): {(y_train == 0).sum()}\\nClass 1 (Churned): {(y_train == 1).sum()}")
    st.success(f"**After SMOTE (Balanced):**\\nClass 0 (Stayed): {(y_train_smote == 0).sum()}\\nClass 1 (Churned): {(y_train_smote == 1).sum()}")

with col2:
    st.subheader("Model Evaluation (Confusion Matrix)")
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticklabels(['Stayed (0)', 'Churned (1)'])
    ax.set_yticklabels(['Stayed (0)', 'Churned (1)'])
    st.pyplot(fig)

st.markdown("---")
st.subheader("Try the Model")
st.write("Adjust the simulated feature sliders below to see how the model categorizes a theoretical customer's risk of churning.")

input_data = {}
cols = st.columns(5)
for i in range(10):
    with cols[i % 5]:
        input_data[f"Feature_{i}"] = st.slider(f"F{i}", float(df[f"Feature_{i}"].min()), float(df[f"Feature_{i}"].max()), float(df[f"Feature_{i}"].mean()), key=f"f{i}")

input_df = pd.DataFrame([input_data])
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

st.markdown("### Prediction Result")
if prediction == 1:
    st.error(f"🚨 **HIGH RISK**: The model predicts this customer will CHURN (Probability: {probability:.2%})")
else:
    st.success(f"✅ **LOW RISK**: The model predicts this customer will STAY (Probability: {1-probability:.2%})")
