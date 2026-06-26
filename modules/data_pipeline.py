import pandas as pd
import numpy as np
import sqlite3
import os

# ============================================
# MODULE 1 — DATA PIPELINE
# Loads, cleans, validates and stores data
# into SQLite database
# ============================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, 'data', 'processed', 'rbi_complaints.db')
CSV_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'rbi_complaints_2019_2023.csv')

def load_raw_data():
    print("\n[1/5] Loading raw data...")
    df = pd.read_csv(CSV_PATH)
    print(f"      Loaded {len(df):,} records")
    return df

def clean_data(df):
    print("\n[2/5] Cleaning data...")

    before = len(df)

    # Remove duplicates
    df = df.drop_duplicates(subset=['Complaint_ID'])

    # Fill missing values
    df['Resolution_Days']   = df['Resolution_Days'].fillna(df['Resolution_Days'].median())
    df['Amount_Involved']   = df['Amount_Involved'].fillna(df['Amount_Involved'].median())
    df['Satisfaction_Score']= df['Satisfaction_Score'].fillna(3)

    # Fix data types
    df['Date']             = pd.to_datetime(df['Date'])
    df['Year']             = df['Year'].astype(int)
    df['Resolution_Days']  = df['Resolution_Days'].astype(int)
    df['Amount_Involved']  = df['Amount_Involved'].astype(int)
    df['Satisfaction_Score']= df['Satisfaction_Score'].astype(int)

    # Add derived columns
    df['Month']            = df['Date'].dt.month
    df['Quarter']          = df['Date'].dt.quarter
    df['Month_Name']       = df['Date'].dt.strftime('%B')
    df['Is_Digital']       = df['Complaint_Category'].isin([
        'Digital Payment Failure',
        'Mobile Banking Issues',
        'Internet Banking Issues',
        'UPI Transaction Failure'
    ]).astype(int)
    df['Is_Fraud']         = df['Complaint_Category'].isin([
        'Unauthorized Transactions',
        'Fraud & Phishing'
    ]).astype(int)
    df['Is_Resolved']      = (df['Resolution_Status'] == 'Resolved').astype(int)
    df['High_Value']       = (df['Amount_Involved'] > 100000).astype(int)

    after = len(df)
    print(f"      Records before cleaning : {before:,}")
    print(f"      Records after cleaning  : {after:,}")
    print(f"      Duplicates removed      : {before - after:,}")
    print(f"      Digital complaints      : {df['Is_Digital'].sum():,}")
    print(f"      Fraud complaints        : {df['Is_Fraud'].sum():,}")
    print(f"      High value complaints   : {df['High_Value'].sum():,}")

    return df

def validate_data(df):
    print("\n[3/5] Validating data...")

    issues = []

    # Check nulls
    null_counts = df.isnull().sum()
    if null_counts.any():
        issues.append(f"Null values found: {null_counts[null_counts > 0].to_dict()}")

    # Check valid years
    invalid_years = df[~df['Year'].isin(range(2019, 2024))]
    if len(invalid_years) > 0:
        issues.append(f"Invalid years found: {len(invalid_years)}")

    # Check negative values
    if (df['Resolution_Days'] < 0).any():
        issues.append("Negative resolution days found")

    if (df['Amount_Involved'] < 0).any():
        issues.append("Negative amounts found")

    if issues:
        print(f"      WARNING — {len(issues)} issues found:")
        for issue in issues:
            print(f"        - {issue}")
    else:
        print("      All validations passed ✓")
        print(f"      Total records validated : {len(df):,}")
        print(f"      Columns validated       : {len(df.columns)}")
        print(f"      Date range              : {df['Date'].min().date()} to {df['Date'].max().date()}")
        print(f"      Unique banks            : {df['Bank_Name'].nunique()}")
        print(f"      Unique states           : {df['State'].nunique()}")

    return len(issues) == 0

def save_to_database(df):
    print("\n[4/5] Saving to SQLite database...")

    os.makedirs('data/processed', exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # Main complaints table
    df.to_sql(
        'complaints',
        conn,
        if_exists='replace',
        index=False
    )

    # Summary tables for faster dashboard loading

    # Year-wise summary
    yearly = df.groupby('Year').agg(
        Total_Complaints    = ('Complaint_ID', 'count'),
        Resolved            = ('Is_Resolved', 'sum'),
        Avg_Resolution_Days = ('Resolution_Days', 'mean'),
        Total_Amount        = ('Amount_Involved', 'sum'),
        Avg_Satisfaction    = ('Satisfaction_Score', 'mean'),
        Digital_Complaints  = ('Is_Digital', 'sum'),
        Fraud_Complaints    = ('Is_Fraud', 'sum')
    ).reset_index()
    yearly['Resolution_Rate'] = (yearly['Resolved'] / yearly['Total_Complaints'] * 100).round(2)
    yearly.to_sql('yearly_summary', conn, if_exists='replace', index=False)

    # Bank-wise summary
    bankwise = df.groupby(['Bank_Name', 'Bank_Type']).agg(
        Total_Complaints    = ('Complaint_ID', 'count'),
        Resolved            = ('Is_Resolved', 'sum'),
        Avg_Resolution_Days = ('Resolution_Days', 'mean'),
        Avg_Satisfaction    = ('Satisfaction_Score', 'mean')
    ).reset_index()
    bankwise['Resolution_Rate'] = (bankwise['Resolved'] / bankwise['Total_Complaints'] * 100).round(2)
    bankwise.to_sql('bank_summary', conn, if_exists='replace', index=False)

    # Category-wise summary
    catwise = df.groupby('Complaint_Category').agg(
        Total_Complaints    = ('Complaint_ID', 'count'),
        Resolved            = ('Is_Resolved', 'sum'),
        Avg_Resolution_Days = ('Resolution_Days', 'mean'),
        Avg_Amount          = ('Amount_Involved', 'mean')
    ).reset_index()
    catwise['Resolution_Rate'] = (catwise['Resolved'] / catwise['Total_Complaints'] * 100).round(2)
    catwise.to_sql('category_summary', conn, if_exists='replace', index=False)

    # Region-wise summary
    regionwise = df.groupby(['Region', 'State']).agg(
        Total_Complaints    = ('Complaint_ID', 'count'),
        Resolved            = ('Is_Resolved', 'sum'),
        Avg_Resolution_Days = ('Resolution_Days', 'mean')
    ).reset_index()
    regionwise['Resolution_Rate'] = (regionwise['Resolved'] / regionwise['Total_Complaints'] * 100).round(2)
    regionwise.to_sql('region_summary', conn, if_exists='replace', index=False)

    conn.close()

    print(f"      Database created        : {DB_PATH}")
    print(f"      Tables created          : complaints, yearly_summary,")
    print(f"                                bank_summary, category_summary,")
    print(f"                                region_summary")
    print(f"      Total records saved     : {len(df):,}")

def save_processed_csv(df):
    print("\n[5/5] Saving processed CSV...")
    path = 'data/processed/rbi_complaints_clean.csv'
    df.to_csv(path, index=False)
    print(f"      Saved → {path}")

def run_pipeline():
    print("=" * 55)
    print("   RBI COMPLAINT DATA PIPELINE — STARTING")
    print("=" * 55)

    df = load_raw_data()
    df = clean_data(df)
    valid = validate_data(df)

    if valid:
        save_to_database(df)
        save_processed_csv(df)
        print("\n" + "=" * 55)
        print("   PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 55)
        print(f"\n   Records processed : {len(df):,}")
        print(f"   New columns added : Month, Quarter, Month_Name,")
        print(f"                       Is_Digital, Is_Fraud,")
        print(f"                       Is_Resolved, High_Value")
        print(f"   Database          : {DB_PATH}")
        print(f"   Clean CSV         : data/processed/rbi_complaints_clean.csv")
        print("=" * 55)
    else:
        print("\n   PIPELINE STOPPED — Fix validation issues first")

    return df

if __name__ == '__main__':
    df = run_pipeline()