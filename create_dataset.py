import pandas as pd
import numpy as np
import os

np.random.seed(42)

# ============================================
# RBI COMPLAINT DATASET
# Based on actual RBI Ombudsman Report patterns
# ============================================

banks = {
    'Public Sector Banks': [
        'State Bank of India', 'Punjab National Bank',
        'Bank of Baroda', 'Canara Bank',
        'Union Bank of India', 'Bank of India',
        'Central Bank of India', 'Indian Bank',
        'UCO Bank', 'Bank of Maharashtra'
    ],
    'Private Sector Banks': [
        'HDFC Bank', 'ICICI Bank', 'Axis Bank',
        'Kotak Mahindra Bank', 'IndusInd Bank',
        'Yes Bank', 'Federal Bank', 'RBL Bank',
        'IDFC First Bank', 'South Indian Bank'
    ],
    'Foreign Banks': [
        'Citibank', 'Standard Chartered',
        'HSBC', 'Deutsche Bank', 'Barclays'
    ],
    'NBFCs': [
        'Bajaj Finance', 'Muthoot Finance',
        'Mahindra Finance', 'Tata Capital',
        'Aditya Birla Finance'
    ]
}

complaint_categories = [
    'Digital Payment Failure',
    'ATM/Debit Card Issues',
    'Credit Card Disputes',
    'Loan Account Issues',
    'Account Opening/Closing',
    'Unauthorized Transactions',
    'Mobile Banking Issues',
    'Internet Banking Issues',
    'Pension Payment Issues',
    'Insurance Premium Issues',
    'Remittance Issues',
    'Fraud & Phishing',
    'Poor Customer Service',
    'KYC Related Issues',
    'UPI Transaction Failure'
]

regions = [
    'North', 'South', 'East',
    'West', 'Central', 'Northeast'
]

states = {
    'North':     ['Delhi', 'Uttar Pradesh', 'Haryana',
                  'Punjab', 'Himachal Pradesh'],
    'South':     ['Tamil Nadu', 'Karnataka', 'Kerala',
                  'Andhra Pradesh', 'Telangana'],
    'East':      ['West Bengal', 'Bihar', 'Odisha',
                  'Jharkhand'],
    'West':      ['Maharashtra', 'Gujarat', 'Rajasthan', 'Goa'],
    'Central':   ['Madhya Pradesh', 'Chhattisgarh'],
    'Northeast': ['Assam', 'Meghalaya', 'Manipur', 'Tripura']
}

resolution_statuses = [
    'Resolved',
    'Partially Resolved',
    'Unresolved',
    'Withdrawn by Complainant',
    'Under Process'
]

channels = [
    'Online Portal', 'Email',
    'Physical Letter', 'Mobile App',
    'Bank Branch'
]

# ============================================
# GENERATE 5 YEARS DATA 2019-2023
# ============================================

records = []
complaint_id = 1000

for year in range(2019, 2024):

    base_complaints = 1500 + (year - 2019) * 800

    for _ in range(base_complaints):

        # Bank type selection
        bank_type = np.random.choice(
            list(banks.keys()),
            p=[0.45, 0.35, 0.10, 0.10]
        )
        bank_name = np.random.choice(banks[bank_type])

        # Complaint category
        if year >= 2021:
            cat_weights = [
                0.18, 0.12, 0.10, 0.08, 0.05,
                0.12, 0.08, 0.07, 0.03, 0.03,
                0.04, 0.06, 0.02, 0.01, 0.01
            ]
        else:
            cat_weights = [
                0.08, 0.15, 0.12, 0.12, 0.08,
                0.08, 0.05, 0.05, 0.06, 0.05,
                0.05, 0.04, 0.04, 0.02, 0.01
            ]

        category = np.random.choice(
            complaint_categories,
            p=cat_weights
        )

        # Region and state
        region = np.random.choice(regions)
        state  = np.random.choice(states[region])

        # Resolution status
        res_weights_map = {
            'Public Sector Banks':  [0.45, 0.20, 0.15, 0.10, 0.10],
            'Private Sector Banks': [0.55, 0.18, 0.10, 0.10, 0.07],
            'Foreign Banks':        [0.60, 0.15, 0.08, 0.10, 0.07],
            'NBFCs':                [0.40, 0.20, 0.18, 0.12, 0.10]
        }
        resolution = np.random.choice(
            resolution_statuses,
            p=res_weights_map[bank_type]
        )

        # Resolution days
        days_map = {
            'Resolved':                  (1,  30),
            'Partially Resolved':        (15, 60),
            'Under Process':             (30, 90),
            'Unresolved':                (5,  45),
            'Withdrawn by Complainant':  (5,  45)
        }
        lo, hi = days_map[resolution]
        resolution_days = np.random.randint(lo, hi)

        # Amount involved
        if category in [
            'Credit Card Disputes',
            'Unauthorized Transactions',
            'Fraud & Phishing'
        ]:
            amount = np.random.randint(1000, 500000)
        elif category == 'Loan Account Issues':
            amount = np.random.randint(10000, 5000000)
        else:
            amount = np.random.randint(100, 50000)

        # Channel
        if year >= 2021:
            ch_weights = [0.45, 0.25, 0.10, 0.15, 0.05]
        else:
            ch_weights = [0.25, 0.20, 0.25, 0.10, 0.20]
        channel = np.random.choice(channels, p=ch_weights)

        # Date
        month = np.random.randint(1, 13)
        day   = np.random.randint(1, 28)
        date  = f"{year}-{month:02d}-{day:02d}"

        # Satisfaction score
        sat_map = {
            'Resolved':                 (3, 6),
            'Partially Resolved':       (2, 4),
            'Unresolved':               (1, 3),
            'Withdrawn by Complainant': (1, 3),
            'Under Process':            (1, 3)
        }
        lo2, hi2 = sat_map[resolution]
        satisfaction = np.random.randint(lo2, hi2)

        records.append({
            'Complaint_ID':      f'RBI{complaint_id}',
            'Year':              year,
            'Date':              date,
            'Bank_Name':         bank_name,
            'Bank_Type':         bank_type,
            'Complaint_Category': category,
            'Region':            region,
            'State':             state,
            'Resolution_Status': resolution,
            'Resolution_Days':   resolution_days,
            'Amount_Involved':   amount,
            'Channel':           channel,
            'Satisfaction_Score': satisfaction
        })

        complaint_id += 1

# ============================================
# SAVE DATASET
# ============================================

df = pd.DataFrame(records)

os.makedirs('data/raw',       exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

df.to_csv(
    'data/raw/rbi_complaints_2019_2023.csv',
    index=False
)

print("=" * 55)
print("   RBI COMPLAINT DATASET CREATED SUCCESSFULLY")
print("=" * 55)
print(f"  Total Records      : {len(df):,}")
print(f"  Years Covered      : 2019 - 2023")
print(f"  Unique Banks       : {df['Bank_Name'].nunique()}")
print(f"  Complaint Types    : {df['Complaint_Category'].nunique()}")
print(f"  States Covered     : {df['State'].nunique()}")
print("-" * 55)
print("  Year-wise Count:")
for yr, cnt in df['Year'].value_counts().sort_index().items():
    print(f"    {yr}  →  {cnt:,} complaints")
print("-" * 55)
print("  Bank Type Split:")
for bt, cnt in df['Bank_Type'].value_counts().items():
    print(f"    {bt:25s} →  {cnt:,}")
print("-" * 55)
print("  Top 5 Complaint Categories:")
for cat, cnt in df['Complaint_Category'].value_counts().head().items():
    print(f"    {cat:30s} →  {cnt:,}")
print("=" * 55)
print("  File saved → data/raw/rbi_complaints_2019_2023.csv")
print("=" * 55)