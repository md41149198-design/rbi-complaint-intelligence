import pandas as pd
import numpy as np
import sqlite3
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ============================================
# MODULE 3 — ML CLASSIFICATION ENGINE
# ============================================

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH    = os.path.join(BASE_DIR, 'data', 'processed', 'rbi_complaints.db')
MODEL_DIR  = os.path.join(BASE_DIR, 'models')

def load_data():
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql('SELECT * FROM complaints', conn)
    conn.close()
    return df

def prepare_features(df):
    print("\n[1/5] Preparing features...")

    features = df[[
        'Bank_Type', 'Complaint_Category',
        'Region', 'Channel', 'Year',
        'Month', 'Quarter', 'Amount_Involved',
        'Is_Digital', 'Is_Fraud', 'High_Value'
    ]].copy()

    target = df['Resolution_Status'].copy()

    # Encode categorical columns
    encoders = {}
    for col in ['Bank_Type', 'Complaint_Category', 'Region', 'Channel']:
        le = LabelEncoder()
        features[col] = le.fit_transform(features[col])
        encoders[col] = le

    print(f"      Features prepared : {features.shape[1]}")
    print(f"      Total samples     : {len(features):,}")
    print(f"      Target classes    : {target.nunique()}")
    for cls in target.value_counts().index:
        cnt = (target == cls).sum()
        print(f"        {cls:<30} : {cnt:,} ({cnt/len(target)*100:.1f}%)")

    return features, target, encoders

def train_model(features, target):
    print("\n[2/5] Training Random Forest Model...")

    X_train, X_test, y_train, y_test = train_test_split(
        features, target,
        test_size=0.2,
        random_state=42,
        stratify=target
    )

    print(f"      Training samples  : {len(X_train):,}")
    print(f"      Testing samples   : {len(X_test):,}")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print("      Model trained successfully ✓")

    return model, X_train, X_test, y_train, y_test

def evaluate_model(model, X_test, y_test):
    print("\n[3/5] Evaluating Model...")

    y_pred    = model.predict(X_test)
    accuracy  = accuracy_score(y_test, y_pred)

    print(f"      Overall Accuracy  : {accuracy*100:.2f}%")
    print(f"\n      Classification Report:")
    report = classification_report(y_test, y_pred, zero_division=0)
    for line in report.split('\n'):
        if line.strip():
            print(f"        {line}")

    return accuracy, y_pred

def feature_importance(model, feature_names):
    print("\n[4/5] Feature Importance Analysis...")

    importance = pd.DataFrame({
        'Feature':    feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)

    print(f"\n      {'Feature':<25} {'Importance':>12} {'Bar'}")
    print("      " + "-" * 55)
    for _, row in importance.iterrows():
        bar = '█' * int(row['Importance'] * 100)
        print(f"      {row['Feature']:<25} {row['Importance']:>11.4f}  {bar}")

    return importance

def save_model(model, encoders, feature_importance_df):
    print("\n[5/5] Saving Model...")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save model
    model_path = os.path.join(MODEL_DIR, 'complaint_classifier.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    # Save encoders
    encoder_path = os.path.join(MODEL_DIR, 'encoders.pkl')
    with open(encoder_path, 'wb') as f:
        pickle.dump(encoders, f)

    # Save feature importance to database
    conn = sqlite3.connect(DB_PATH)
    feature_importance_df.to_sql(
        'feature_importance',
        conn,
        if_exists='replace',
        index=False
    )
    conn.close()

    print(f"      Model saved       : {model_path}")
    print(f"      Encoders saved    : {encoder_path}")
    print(f"      Feature importance saved to database ✓")

def predict_resolution(bank_type, category, region,
                        channel, year, month,
                        amount, encoders, model):
    """Predict resolution status for a new complaint"""

    input_data = {
        'Bank_Type':          bank_type,
        'Complaint_Category': category,
        'Region':             region,
        'Channel':            channel,
        'Year':               year,
        'Month':              month,
        'Quarter':            (month - 1) // 3 + 1,
        'Amount_Involved':    amount,
        'Is_Digital':         1 if category in [
            'Digital Payment Failure',
            'Mobile Banking Issues',
            'Internet Banking Issues',
            'UPI Transaction Failure'
        ] else 0,
        'Is_Fraud':           1 if category in [
            'Unauthorized Transactions',
            'Fraud & Phishing'
        ] else 0,
        'High_Value':         1 if amount > 100000 else 0
    }

    df_input = pd.DataFrame([input_data])

    for col in ['Bank_Type', 'Complaint_Category', 'Region', 'Channel']:
        df_input[col] = encoders[col].transform(df_input[col])

    prediction    = model.predict(df_input)[0]
    probabilities = model.predict_proba(df_input)[0]
    classes       = model.classes_

    return prediction, dict(zip(classes, probabilities))

def run_ml():
    print("=" * 55)
    print("   RBI ML CLASSIFICATION ENGINE — STARTING")
    print("=" * 55)

    df = load_data()
    print(f"\n   Loaded {len(df):,} records from database")

    features, target, encoders = prepare_features(df)
    model, X_train, X_test, y_train, y_test = train_model(features, target)
    accuracy, y_pred = evaluate_model(model, X_test, y_test)
    importance = feature_importance(model, features.columns.tolist())
    save_model(model, encoders, importance)

    # Demo prediction
    print("\n" + "=" * 55)
    print("   DEMO PREDICTION")
    print("=" * 55)
    prediction, probs = predict_resolution(
        bank_type  = 'Public Sector Banks',
        category   = 'Digital Payment Failure',
        region     = 'North',
        channel    = 'Online Portal',
        year       = 2024,
        month      = 6,
        amount     = 15000,
        encoders   = encoders,
        model      = model
    )

    print(f"\n   Input: Public Bank | Digital Payment | North | Online")
    print(f"   Predicted Resolution : {prediction}")
    print(f"   Probabilities:")
    for status, prob in sorted(probs.items(),
                                key=lambda x: x[1],
                                reverse=True):
        bar = '█' * int(prob * 30)
        print(f"     {status:<30} : {prob*100:5.1f}%  {bar}")

    print("\n" + "=" * 55)
    print("   ML ENGINE COMPLETED SUCCESSFULLY")
    print(f"   Model Accuracy : {accuracy*100:.2f}%")
    print("=" * 55)

    return model, encoders

run_ml()