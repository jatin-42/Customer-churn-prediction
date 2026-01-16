import joblib
import pandas as pd
import json

# Load model
model = joblib.load('model.pkl')

def handler(event, context):
    print("Received event:", json.dumps(event))
    
    # --- THE FIX: Handle JSON String Parsing ---
    raw_body = event.get('body')
    
    if raw_body:
        # If data comes as a string (from website), parse it
        if isinstance(raw_body, str):
            try:
                data = json.loads(raw_body)
            except json.JSONDecodeError:
                # Fallback if parsing fails
                data = {}
        else:
            # If data is already a dict (from Test console)
            data = raw_body
    else:
        data = None

    # Use Defaults if data is missing or empty
    if not data:
        data = {
            'gender': ['Female'], 'SeniorCitizen': [0], 'Partner': ['Yes'], 'Dependents': ['No'],
            'tenure': [1], 'PhoneService': ['No'], 'MultipleLines': ['No phone service'],
            'InternetService': ['DSL'], 'OnlineSecurity': ['No'], 'OnlineBackup': ['Yes'],
            'DeviceProtection': ['No'], 'TechSupport': ['No'], 'StreamingTV': ['No'],
            'StreamingMovies': ['No'], 'Contract': ['Month-to-month'], 'PaperlessBilling': ['Yes'],
            'PaymentMethod': ['Electronic check'], 'MonthlyCharges': [29.85], 'TotalCharges': [29.85]
        }
    
    # Predict
    try:
        df = pd.DataFrame(data)
        prediction = model.predict(df)[0]
        result = "CHURN" if prediction == 1 else "NO CHURN"
    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }
    
    return {
        "statusCode": 200,
        "body": json.dumps({"prediction": result})
    }