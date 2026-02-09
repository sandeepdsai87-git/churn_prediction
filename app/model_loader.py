import pandas as pd
import joblib

model = joblib.load("model/Churn_model.pkl")
features = joblib.load("model/features.pkl")

def predict_churn(data:dict):
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)
    df = df.reindex(columns=features,fill_value=0)

    prediction = model.predict(df)[0]
    #return prediction
    return "yes" if prediction == 1 else "No"

#input = {
#  "tenure": 40,
#  "MonthlyCharges": 104.8,
#  "TotalCharges": 3046.05,
#  "SeniorCitizen": 0}

#print(predict_churn(input))