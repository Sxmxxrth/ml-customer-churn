# 📉 Customer Churn Prediction with SMOTE

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)
![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE-blueviolet.svg)

An interactive Machine Learning web application demonstrating how to effectively handle **highly imbalanced datasets** using SMOTE (Synthetic Minority Over-sampling Technique).

## 🚀 Features
- **Imbalanced Data Handling**: Automatically balances the training set using SMOTE to prevent the model from overfitting to the majority class.
- **Random Forest Classifier**: Utilizes a robust ensemble method to capture non-linear churn patterns.
- **Interactive UI**: A Streamlit dashboard that visualizes the Confusion Matrix and allows users to test the model's predictions in real-time.

## 🛠️ Installation & Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/Sxmxxrth/ml-customer-churn.git
   cd ml-customer-churn
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## 🧠 Why SMOTE?
In churn prediction, ~90% of customers stay. A naive model can achieve 90% accuracy simply by guessing "stay" every time. SMOTE generates synthetic data points for the minority class (churners) during training, ensuring the model actually learns the characteristics of a churning customer.



## 📁 Production Directory Structure

```text
📁 ml-customer-churn/
├── 📄 README.md
├── 📄 app.py
├── 📁 config/
│   └── 📄 settings.yaml
├── 📄 requirements.txt
├── 📁 src/
│   ├── 📄 __init__.py
│   └── 📄 preprocess.py
├── 📁 tests/
│   ├── 📄 __init__.py
│   └── 📄 test_smoke.py
└── 📄 train.py
```

## 🧪 Running Automated Tests

To run the automated production test suite, execute:

```bash
pytest tests/  # or python -m unittest discover -s tests
```
## 📝 License
MIT License
