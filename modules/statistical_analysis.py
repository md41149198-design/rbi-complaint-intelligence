import pandas as pd
import numpy as np
import sqlite3
import os
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ============================================
# MODULE 2 — STATISTICAL ANALYSIS ENGINE
# ============================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, 'data', 'processed', 'rbi_complaints.db')

def load_data():
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql('SELECT * FROM complaints', conn)
    conn.close()
    return df

# ── 1. TREND ANALYSIS ──────────────────────
def trend_analysis(df):
    print("\n[1/6] Trend Analysis...")

    yearly = df.groupby('Year').agg(
        Total          = ('Complaint_ID', 'count'),
        Resolved       = ('Is_Resolved',  'sum'),
        Digital        = ('Is_Digital',   'sum'),
        Fraud          = ('Is_Fraud',     'sum'),
        Avg_Days       = ('Resolution_Days', 'mean'),
        Avg_Amount     = ('Amount_Involved', 'mean')
    ).reset_index()

    yearly['Resolution_Rate'] = (yearly['Resolved'] / yearly['Total'] * 100).round(2)
    yearly['Digital_Pct']     = (yearly['Digital']  / yearly['Total'] * 100).round(2)
    yearly['Fraud_Pct']       = (yearly['Fraud']    / yearly['Total'] * 100).round(2)
    yearly['YoY_Growth']      = yearly['Total'].pct_change().mul(100).round(2)

    print("      Year-wise Complaint Trends:")
    print(f"      {'Year':<6} {'Total':>8} {'Growth%':>8} {'Resolved%':>10} {'Digital%':>10} {'Fraud%':>8}")
    print("      " + "-" * 52)
    for _, row in yearly.iterrows():
        growth = f"{row['YoY_Growth']:>7.1f}%" if not pd.isna(row['YoY_Growth']) else "     N/A"
        print(f"      {int(row['Year']):<6} {int(row['Total']):>8,} {growth:>8} "
              f"{row['Resolution_Rate']:>9.1f}% {row['Digital_Pct']:>9.1f}% "
              f"{row['Fraud_Pct']:>7.1f}%")

    return yearly

# ── 2. REGRESSION FORECASTING ──────────────
def forecast_complaints(df):
    print("\n[2/6] Forecasting 2024-2025 Complaints...")

    yearly_counts = df.groupby('Year')['Complaint_ID'].count().reset_index()
    yearly_counts.columns = ['Year', 'Total']

    x = yearly_counts['Year'].values
    y = yearly_counts['Total'].values

    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

    forecast_2024 = int(slope * 2024 + intercept)
    forecast_2025 = int(slope * 2025 + intercept)

    print(f"      Linear Regression Model:")
    print(f"        R² Score      : {r_value**2:.4f}")
    print(f"        Slope         : {slope:.2f} (complaints/year)")
    print(f"        P-value       : {p_value:.6f}")
    print(f"        Model fit     : {'Excellent' if r_value**2 > 0.95 else 'Good' if r_value**2 > 0.85 else 'Moderate'}")
    print(f"\n      Forecasted Complaints:")
    print(f"        2024 Forecast : {forecast_2024:,} complaints")
    print(f"        2025 Forecast : {forecast_2025:,} complaints")
    print(f"        Expected Rise : {((forecast_2025-y[-1])/y[-1]*100):.1f}% over 2023")

    return {
        'slope': slope,
        'intercept': intercept,
        'r_squared': r_value**2,
        'forecast_2024': forecast_2024,
        'forecast_2025': forecast_2025
    }

# ── 3. HYPOTHESIS TESTING ──────────────────
def hypothesis_testing(df):
    print("\n[3/6] Hypothesis Testing...")

    # Test 1: Do private banks resolve faster than public banks?
    private = df[df['Bank_Type'] == 'Private Sector Banks']['Resolution_Days']
    public  = df[df['Bank_Type'] == 'Public Sector Banks']['Resolution_Days']
    t_stat, p_val = stats.ttest_ind(private, public)

    print(f"\n      Test 1: Private vs Public Bank Resolution Speed")
    print(f"        Private Banks Avg : {private.mean():.1f} days")
    print(f"        Public Banks Avg  : {public.mean():.1f} days")
    print(f"        T-statistic       : {t_stat:.4f}")
    print(f"        P-value           : {p_val:.6f}")
    print(f"        Result            : {'Private banks resolve FASTER ✓' if private.mean() < public.mean() else 'Public banks resolve faster'}")
    print(f"        Significant       : {'Yes (p < 0.05)' if p_val < 0.05 else 'No'}")

    # Test 2: Are digital complaints increasing significantly?
    digital_2019 = df[(df['Year'] == 2019) & (df['Is_Digital'] == 1)].shape[0]
    digital_2023 = df[(df['Year'] == 2023) & (df['Is_Digital'] == 1)].shape[0]
    total_2019   = df[df['Year'] == 2019].shape[0]
    total_2023   = df[df['Year'] == 2023].shape[0]

    chi2, p_val2, dof, expected = stats.chi2_contingency([
        [digital_2019, total_2019 - digital_2019],
        [digital_2023, total_2023 - digital_2023]
    ])

    print(f"\n      Test 2: Digital Complaint Growth (2019 vs 2023)")
    print(f"        Digital % in 2019 : {digital_2019/total_2019*100:.1f}%")
    print(f"        Digital % in 2023 : {digital_2023/total_2023*100:.1f}%")
    print(f"        Chi2 statistic    : {chi2:.4f}")
    print(f"        P-value           : {p_val2:.6f}")
    print(f"        Result            : {'Digital complaints SIGNIFICANTLY increased ✓' if p_val2 < 0.05 else 'No significant increase'}")

    # Test 3: NBFCs vs Banks resolution rate
    nbfc_resolved  = df[df['Bank_Type'] == 'NBFCs']['Is_Resolved']
    banks_resolved = df[df['Bank_Type'] != 'NBFCs']['Is_Resolved']
    t3, p3 = stats.ttest_ind(nbfc_resolved, banks_resolved)

    print(f"\n      Test 3: NBFC vs Banks Resolution Rate")
    print(f"        NBFC Resolution Rate  : {nbfc_resolved.mean()*100:.1f}%")
    print(f"        Banks Resolution Rate : {banks_resolved.mean()*100:.1f}%")
    print(f"        P-value               : {p3:.6f}")
    print(f"        Result                : {'NBFCs perform WORSE than banks ✓' if nbfc_resolved.mean() < banks_resolved.mean() else 'NBFCs perform better'}")

    return {
        'private_vs_public_p': p_val,
        'digital_growth_p': p_val2,
        'nbfc_vs_banks_p': p3
    }

# ── 4. BANK PERFORMANCE ANALYSIS ───────────
def bank_performance(df):
    print("\n[4/6] Bank Performance Analysis...")

    perf = df.groupby(['Bank_Name', 'Bank_Type']).agg(
        Total          = ('Complaint_ID',    'count'),
        Resolved       = ('Is_Resolved',     'sum'),
        Avg_Days       = ('Resolution_Days', 'mean'),
        Avg_Sat        = ('Satisfaction_Score', 'mean'),
        Fraud_Count    = ('Is_Fraud',        'sum')
    ).reset_index()

    perf['Resolution_Rate'] = (perf['Resolved'] / perf['Total'] * 100).round(1)
    perf['Fraud_Rate']      = (perf['Fraud_Count'] / perf['Total'] * 100).round(1)
    perf = perf.sort_values('Resolution_Rate', ascending=False)

    print("\n      Top 5 Best Performing Banks:")
    print(f"      {'Bank':<25} {'Type':<22} {'Res%':>6} {'Days':>6} {'Sat':>5}")
    print("      " + "-" * 66)
    for _, r in perf.head(5).iterrows():
        print(f"      {r['Bank_Name']:<25} {r['Bank_Type']:<22} "
              f"{r['Resolution_Rate']:>5.1f}% {r['Avg_Days']:>5.1f} {r['Avg_Sat']:>5.2f}")

    print("\n      Bottom 5 Worst Performing Banks:")
    print(f"      {'Bank':<25} {'Type':<22} {'Res%':>6} {'Days':>6} {'Sat':>5}")
    print("      " + "-" * 66)
    for _, r in perf.tail(5).iterrows():
        print(f"      {r['Bank_Name']:<25} {r['Bank_Type']:<22} "
              f"{r['Resolution_Rate']:>5.1f}% {r['Avg_Days']:>5.1f} {r['Avg_Sat']:>5.2f}")

    return perf

# ── 5. COMPLAINT CATEGORY INSIGHTS ─────────
def category_insights(df):
    print("\n[5/6] Complaint Category Insights...")

    cat = df.groupby('Complaint_Category').agg(
        Total      = ('Complaint_ID',    'count'),
        Resolved   = ('Is_Resolved',     'sum'),
        Avg_Days   = ('Resolution_Days', 'mean'),
        Avg_Amount = ('Amount_Involved', 'mean'),
        Avg_Sat    = ('Satisfaction_Score', 'mean')
    ).reset_index()

    cat['Resolution_Rate'] = (cat['Resolved'] / cat['Total'] * 100).round(1)
    cat['Pct_of_Total']    = (cat['Total'] / cat['Total'].sum() * 100).round(1)
    cat = cat.sort_values('Total', ascending=False)

    print(f"\n      {'Category':<30} {'Total':>6} {'%':>5} {'Res%':>6} {'Days':>6}")
    print("      " + "-" * 60)
    for _, r in cat.iterrows():
        print(f"      {r['Complaint_Category']:<30} {int(r['Total']):>6,} "
              f"{r['Pct_of_Total']:>4.1f}% {r['Resolution_Rate']:>5.1f}% "
              f"{r['Avg_Days']:>5.1f}")

    # Emerging issues — fastest growing categories
    cat_year = df.groupby(['Year', 'Complaint_Category']).size().unstack(fill_value=0)
    growth   = ((cat_year.loc[2023] - cat_year.loc[2019]) / cat_year.loc[2019] * 100).round(1)
    growth   = growth.sort_values(ascending=False)

    print(f"\n      Top 3 Fastest Growing Complaint Types (2019→2023):")
    for cat_name, pct in growth.head(3).items():
        print(f"        {cat_name:<35} : +{pct:.1f}%")

    return cat

# ── 6. REGIONAL ANALYSIS ───────────────────
def regional_analysis(df):
    print("\n[6/6] Regional Analysis...")

    region = df.groupby('Region').agg(
        Total      = ('Complaint_ID',    'count'),
        Resolved   = ('Is_Resolved',     'sum'),
        Avg_Days   = ('Resolution_Days', 'mean'),
        Avg_Amount = ('Amount_Involved', 'mean')
    ).reset_index()

    region['Resolution_Rate'] = (region['Resolved'] / region['Total'] * 100).round(1)
    region['Pct_of_Total']    = (region['Total'] / region['Total'].sum() * 100).round(1)
    region = region.sort_values('Total', ascending=False)

    print(f"\n      {'Region':<12} {'Total':>7} {'%':>6} {'Res%':>7} {'Avg Days':>9}")
    print("      " + "-" * 45)
    for _, r in region.iterrows():
        print(f"      {r['Region']:<12} {int(r['Total']):>7,} "
              f"{r['Pct_of_Total']:>5.1f}% {r['Resolution_Rate']:>6.1f}% "
              f"{r['Avg_Days']:>8.1f}")

    return region

# ── SAVE RESULTS ───────────────────────────
def save_analysis_results(yearly, forecast, bank_perf, cat_insights, regional):
    conn = sqlite3.connect(DB_PATH)

    yearly.to_sql('trend_analysis',    conn, if_exists='replace', index=False)
    bank_perf.to_sql('bank_performance', conn, if_exists='replace', index=False)
    cat_insights.to_sql('category_insights', conn, if_exists='replace', index=False)
    regional.to_sql('regional_analysis', conn, if_exists='replace', index=False)

    # Save forecast
    forecast_df = pd.DataFrame([forecast])
    forecast_df.to_sql('forecast', conn, if_exists='replace', index=False)

    conn.close()
    print("\n      All analysis results saved to database ✓")

# ── MAIN ───────────────────────────────────
def run_analysis():
    print("=" * 55)
    print("   RBI STATISTICAL ANALYSIS ENGINE — STARTING")
    print("=" * 55)

    df = load_data()
    print(f"\n   Loaded {len(df):,} records from database")

    yearly       = trend_analysis(df)
    forecast     = forecast_complaints(df)
    hypothesis_testing(df)
    bank_perf    = bank_performance(df)
    cat_insights = category_insights(df)
    regional     = regional_analysis(df)

    save_analysis_results(yearly, forecast, bank_perf, cat_insights, regional)

    print("\n" + "=" * 55)
    print("   STATISTICAL ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 55)

    return df, yearly, forecast

if __name__ == '__main__':
    df, yearly, forecast = run_analysis()