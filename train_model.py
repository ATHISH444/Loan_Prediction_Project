import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("LoanApprovalPrediction.csv")

# Drop Loan_ID
df.drop('Loan_ID', axis=1, inplace=True)

# Replace 3+ with 3
df['Dependents'] = df['Dependents'].replace('3+',3)

# Separate X and y
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

# Categorical columns
cat_cols = ['Gender','Married','Dependents',
             'Education','Self_Employed','Property_Area']

# Numerical columns
num_cols = ['ApplicantIncome','CoapplicantIncome',
            'LoanAmount','Loan_Amount_Term',
            'Credit_History']

# Preprocessing
preprocessor = ColumnTransformer([
    ('cat',
     Pipeline([
         ('imputer',SimpleImputer(strategy='most_frequent')),
         ('encoder',OneHotEncoder(handle_unknown='ignore'))
     ]),cat_cols),

    ('num',
     Pipeline([
         ('imputer',SimpleImputer(strategy='mean'))
     ]),num_cols)
])

# Complete Pipeline
model = Pipeline([
    ('preprocessor',preprocessor),
    ('classifier',RandomForestClassifier())
])

# Train
model.fit(X,y)

# Save model
joblib.dump(model, 'loan_model.pkl')

print("Model Saved")