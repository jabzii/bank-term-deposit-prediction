# Bank Term Deposit Subscription Prediction Using Random Forest

## Project Overview
This project uses Machine Learning to predict whether a bank customer is likely to subscribe to a term deposit based on customer information and marketing campaign details.

A Random Forest Classifier is used to train the model and make predictions. A Streamlit web application allows users to enter customer details and view the prediction.

## Objectives
- Analyse bank marketing customer data.
- Perform data preprocessing and exploratory data analysis.
- Build a classification model using Random Forest.
- Evaluate model performance using different metrics.
- Create an interactive prediction application using Streamlit.

## Dataset
- Dataset: Bank Marketing Dataset (`bank-full.csv`)
- Total records: 45,211
- Original columns: 17
- Target column: `y` (Yes/No)

The `duration` column is excluded from model inputs to avoid data leakage when predicting before a marketing call.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Joblib
- Jupyter Notebook

## Project Workflow
1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Categorical feature encoding using One-Hot Encoding
5. Training and testing data split
6. Random Forest model training
7. Model evaluation using accuracy, precision, recall, F1-score and ROC-AUC
8. Saving the trained model using Joblib
9. Building a Streamlit application for predictions

## Project Structure

```text
bank-term-deposit-prediction/
│
├── bank-full.csv
├── Bank_Term_Deposit_Prediction.ipynb
├── app.py
├── model.pkl
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/bank-term-deposit-prediction.git
```

**2. Navigate to the project folder**

```bash
cd bank-term-deposit-prediction
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

Make sure `model.pkl` is available in the project folder before running the application. If it is not included, run the Jupyter Notebook to train and save the model first.

## Output
The application predicts whether a customer is likely to subscribe to a bank term deposit:

- Yes – Likely to subscribe
- No – Unlikely to subscribe

## Future Improvements
- Perform hyperparameter tuning.
- Compare different classification algorithms.
- Improve prediction performance.
- Deploy the application online.
