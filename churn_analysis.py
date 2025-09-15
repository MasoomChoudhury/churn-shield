import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import numpy as np

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

df = df.drop('customerID', axis=1)

df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

X = df.drop('Churn', axis=1)
y = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

categorical_features = X.select_dtypes(include=['object']).columns
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

X['low_engagement'] = ((X['Contract'] == 'Month-to-month') & (X['tenure'] <= 12)).astype(int)

df_analysis = X.copy()
df_analysis['Churn'] = y
low_engagement_churn_rate = df_analysis[df_analysis['low_engagement'] == 1]['Churn'].mean()
other_customers_churn_rate = df_analysis[df_analysis['low_engagement'] == 0]['Churn'].mean()

print(f"Churn rate for low-engagement group: {low_engagement_churn_rate:.2%}")
print(f"Churn rate for other customers: {other_customers_churn_rate:.2%}")
if other_customers_churn_rate > 0:
    print(f"Low-engagement group churns at a rate ~{low_engagement_churn_rate/other_customers_churn_rate:.0f}x higher.")

X = X.drop('low_engagement', axis=1)
categorical_features = X.select_dtypes(include=['object']).columns

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

model = Pipeline(steps=[('preprocessor', preprocessor),
                      ('classifier', LogisticRegression(random_state=42, max_iter=1000))])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy:.2%}")

X_test_with_predictions = X_test.copy()
X_test_with_predictions['Churn_Probability'] = model.predict_proba(X_test)[:, 1]
X_test_with_predictions['Predicted_Churn'] = y_pred
X_test_with_predictions['Actual_Churn'] = y_test

predicted_churners = X_test_with_predictions[X_test_with_predictions['Predicted_Churn'] == 1]

potential_churn_reduction = len(predicted_churners) * 0.10
print(f"\nIdentified {len(predicted_churners)} potential churners in the test set.")
print(f"A targeted retention strategy could save ~{potential_churn_reduction:.0f} of these customers (10% reduction).")

output_df = df.loc[X_test.index].copy()
output_df['Churn_Probability'] = X_test_with_predictions['Churn_Probability']
output_df['Predicted_Churn'] = X_test_with_predictions['Predicted_Churn']
output_df.to_csv('churn_predictions_for_excel.csv', index=False)

print("\nExported predictions to 'churn_predictions_for_excel.csv'.")
print("You can now use this file in Excel to create visualizations for your interview.")
