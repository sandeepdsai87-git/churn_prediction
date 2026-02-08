import pandas as pd

df = pd.read_csv("C:/Users/BlueFalcon/Documents/DS/Deploy/Telco/data/Telco-Customer-Churn.csv")

print(df.head)

print("dataset info:\n")
print(df.info(),"\n")

print("Missing values in each column:")
print(df.isnull().sum(),"\n")

print("Descriptive Statistics")
print(df.describe())

# target variable distribution

if 'Churn' in df.columns:
    print("\n===== Target Variable Distribution (Churn) =====")
    print(df['Churn'].value_counts())
else:
    print("\nChurn column not found!")

cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print("\n Unique values in categorical columns")
for col in cat_cols:
    print(f"{col}:{df[col].unique()}")

#Skewness

num_cols = df.select_dtypes(include=['int64','float64']).columns
print("Skewness:\n")
print(df[num_cols].skew())