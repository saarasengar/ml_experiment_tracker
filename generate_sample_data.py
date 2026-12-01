"""
This small script generates a realistic, beginner-friendly sample dataset
(customer churn prediction) so the project can be tested immediately
without needing to find an external CSV file.

It is NOT part of the main application - it's just a one-time data generator.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

n_rows = 400

# Numerical columns
age = np.random.randint(18, 70, size=n_rows)
tenure_months = np.random.randint(0, 72, size=n_rows)
monthly_charges = np.round(np.random.uniform(20, 120, size=n_rows), 2)

# Categorical columns
contract_type = np.random.choice(
    ["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.5, 0.3, 0.2]
)
internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], size=n_rows, p=[0.4, 0.45, 0.15]
)
tech_support = np.random.choice(["Yes", "No"], size=n_rows, p=[0.4, 0.6])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    size=n_rows,
)

# Create a churn probability that logically depends on the other columns.
# This makes the dataset realistic: short tenure + month-to-month contracts
# + no tech support => higher chance of churn.
churn_score = (
    (contract_type == "Month-to-month") * 0.35
    + (tech_support == "No") * 0.25
    + (tenure_months < 12) * 0.25
    + (monthly_charges > 80) * 0.15
    + np.random.normal(0, 0.15, size=n_rows)
)
churn = np.where(churn_score > 0.45, "Yes", "No")

df = pd.DataFrame({
    "Age": age,
    "TenureMonths": tenure_months,
    "MonthlyCharges": monthly_charges,
    "ContractType": contract_type,
    "InternetService": internet_service,
    "TechSupport": tech_support,
    "PaymentMethod": payment_method,
    "Churn": churn,
})

# Intentionally introduce a few missing values so the app's
# "handle missing values" step has something real to do.
missing_idx_age = np.random.choice(df.index, size=10, replace=False)
missing_idx_tech = np.random.choice(df.index, size=8, replace=False)
df.loc[missing_idx_age, "Age"] = np.nan
df.loc[missing_idx_tech, "TechSupport"] = np.nan

df.to_csv("data/sample_dataset.csv", index=False)
print(df.head(10))
print("\nShape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nChurn distribution:\n", df["Churn"].value_counts())
