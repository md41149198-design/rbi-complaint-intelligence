import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import os
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

# ============================================
# RBI CONSUMER COMPLAINT INTELLIGENCE SYSTEM
# Interactive Streamlit Dashboard
# ============================================

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH   = os.path.join(BASE_DIR, 'data', 'processed', 'rbi_complaints.db')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# ── PAGE CONFIG ────────────────────────────
st.set_page_config(
    page_title = 'RBI Complaint Intelligence',
    page_icon  = '🏦',
    layout     = 'wide',
    initial_sidebar_state = 'expanded'
)

# ── CUSTOM CSS ─────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F0F4F8; }
    .block-container { padding-top: 1rem; }

    .rbi-header {
        background: linear-gradient(135deg, #003366, #006699);
        padding: 20px 30px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
    }
    .rbi-header h1 {
        color: white;
        font-size: 26px;
        margin: 0;
        font-weight: 700;
    }
    .rbi-header p {
        color: #B0C4DE;
        margin: 4px 0 0 0;
        font-size: 13px;
    }

    .kpi-card {
        background: white;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        border-left: 4px solid #003366;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    }
    .kpi-value {
        font-size: 28px;
        font-weight: 700;
        color: #003366;
        margin: 0;
    }
    .kpi-label {
        font-size: 12px;
        color: #666;
        margin: 4px 0 0 0;
    }
    .kpi-delta {
        font-size: 11px;
        color: #006600;
        margin: 2px 0 0 0;
    }

    .insight-box {
        background: #E8F0F7;
        border-left: 4px solid #003366;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin: 6px 0;
        font-size: 13px;
        color: #003366;
    }

    .section-title {
        font-size: 16px;
        font-weight: 700;
        color: #003366;
        border-bottom: 2px solid #003366;
        padding-bottom: 4px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ── DATA LOADING ───────────────────────────
@st.cache_data
def load_all_data():
    conn = sqlite3.connect(DB_PATH)
    data = {
        'complaints' : pd.read_sql('SELECT * FROM complaints',         conn),
        'yearly'     : pd.read_sql('SELECT * FROM trend_analysis',     conn),
        'banks'      : pd.read_sql('SELECT * FROM bank_performance',   conn),
        'categories' : pd.read_sql('SELECT * FROM category_insights',  conn),
        'regional'   : pd.read_sql('SELECT * FROM regional_analysis',  conn),
        'forecast'   : pd.read_sql('SELECT * FROM forecast',           conn),
    }
    conn.close()
    return data

@st.cache_resource
def load_model():
    model_path   = os.path.join(MODEL_DIR, 'complaint_classifier.pkl')
    encoder_path = os.path.join(MODEL_DIR, 'encoders.pkl')
    with open(model_path,   'rb') as f: model    = pickle.load(f)
    with open(encoder_path, 'rb') as f: encoders = pickle.load(f)
    return model, encoders

# ── SIDEBAR ────────────────────────────────
def render_sidebar(df):
    st.sidebar.markdown("""
    <div style='text-align:center; padding:10px;
                background:#003366; border-radius:8px; margin-bottom:15px;'>
        <span style='color:white; font-size:20px;'>🏦</span>
        <p style='color:white; margin:4px 0 0 0;
                  font-size:13px; font-weight:600;'>
            RBI Intelligence System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("### 🎛️ Filters")

    years = st.sidebar.multiselect(
        'Select Years',
        options = sorted(df['Year'].unique()),
        default = sorted(df['Year'].unique())
    )

    bank_types = st.sidebar.multiselect(
        'Bank Type',
        options = sorted(df['Bank_Type'].unique()),
        default = sorted(df['Bank_Type'].unique())
    )

    regions = st.sidebar.multiselect(
        'Region',
        options = sorted(df['Region'].unique()),
        default = sorted(df['Region'].unique())
    )

    categories = st.sidebar.multiselect(
        'Complaint Category',
        options = sorted(df['Complaint_Category'].unique()),
        default = sorted(df['Complaint_Category'].unique())
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
    <div style='font-size:11px; color:#666;'>
        <b>Data Period:</b> 2019 – 2023<br>
        <b>Total Records:</b> {len(df):,}<br>
        <b>Last Updated:</b> {datetime.now().strftime('%d %b %Y')}
    </div>
    """, unsafe_allow_html=True)

    return years, bank_types, regions, categories

def filter_data(df, years, bank_types, regions, categories):
    return df[
        df['Year'].isin(years) &
        df['Bank_Type'].isin(bank_types) &
        df['Region'].isin(regions) &
        df['Complaint_Category'].isin(categories)
    ]

# ── KPI CARDS ──────────────────────────────
def render_kpis(df, forecast):
    total    = len(df)
    resolved = df['Is_Resolved'].sum()
    res_rate = resolved / total * 100 if total > 0 else 0
    avg_days = df['Resolution_Days'].mean()
    digital  = df['Is_Digital'].mean() * 100
    fraud    = df['Is_Fraud'].mean()   * 100
    fcst_24  = int(forecast['forecast_2024'].iloc[0])

    c1,c2,c3,c4,c5,c6 = st.columns(6)

    with c1:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{total:,}</p>
            <p class='kpi-label'>Total Complaints</p>
            <p class='kpi-delta'>↑ 213% since 2019</p>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{res_rate:.1f}%</p>
            <p class='kpi-label'>Resolution Rate</p>
            <p class='kpi-delta'>↑ 2.8% since 2019</p>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{avg_days:.1f}</p>
            <p class='kpi-label'>Avg Days to Resolve</p>
            <p class='kpi-delta'>Target: &lt; 21 days</p>
        </div>""", unsafe_allow_html=True)

    with c4:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{digital:.1f}%</p>
            <p class='kpi-label'>Digital Complaints</p>
            <p class='kpi-delta'>↑ 75% since 2019</p>
        </div>""", unsafe_allow_html=True)

    with c5:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{fraud:.1f}%</p>
            <p class='kpi-label'>Fraud Rate</p>
            <p class='kpi-delta'>↑ Critical trend</p>
        </div>""", unsafe_allow_html=True)

    with c6:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{fcst_24:,}</p>
            <p class='kpi-label'>2024 Forecast</p>
            <p class='kpi-delta'>ML Prediction (R²=1.0)</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

# ── TAB 1: OVERVIEW ────────────────────────
def render_overview(df, yearly):
    st.markdown("<p class='section-title'>📈 Complaint Volume Trends</p>",
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # Year-wise trend with forecast
        yearly_sorted = yearly.sort_values('Year')
        forecast_years  = [2024, 2025]
        forecast_counts = [5500, 6300]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x    = yearly_sorted['Year'],
            y    = yearly_sorted['Total'],
            name = 'Actual',
            marker_color = '#003366',
            text = yearly_sorted['Total'].apply(lambda x: f'{int(x):,}'),
            textposition = 'outside'
        ))
        fig.add_trace(go.Bar(
            x    = forecast_years,
            y    = forecast_counts,
            name = 'Forecast',
            marker_color = '#CC8800',
            text = [f'{x:,}' for x in forecast_counts],
            textposition = 'outside'
        ))
        fig.update_layout(
            title  = 'Year-wise Complaints + Forecast',
            xaxis_title = 'Year',
            yaxis_title = 'Complaints',
            plot_bgcolor = 'white',
            paper_bgcolor = 'white',
            legend = dict(x=0.02, y=0.98),
            height = 380
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Resolution rate trend
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x    = yearly_sorted['Year'],
            y    = yearly_sorted['Resolution_Rate'],
            mode = 'lines+markers+text',
            name = 'Resolution Rate',
            line = dict(color='#006600', width=3),
            marker = dict(size=10, color='#006600'),
            text = yearly_sorted['Resolution_Rate'].apply(lambda x: f'{x:.1f}%'),
            textposition = 'top center'
        ))
        fig2.update_layout(
            title  = 'Resolution Rate Trend (%)',
            xaxis_title = 'Year',
            yaxis_title = 'Resolution Rate (%)',
            plot_bgcolor = 'white',
            paper_bgcolor = 'white',
            height = 380,
            yaxis  = dict(range=[40, 60])
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Digital vs Fraud trend
    col3, col4 = st.columns(2)

    with col3:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x    = yearly_sorted['Year'],
            y    = yearly_sorted['Digital_Pct'],
            mode = 'lines+markers',
            name = 'Digital %',
            line = dict(color='#006699', width=2.5),
            fill = 'tozeroy',
            fillcolor = 'rgba(0,102,153,0.1)'
        ))
        fig3.add_trace(go.Scatter(
            x    = yearly_sorted['Year'],
            y    = yearly_sorted['Fraud_Pct'],
            mode = 'lines+markers',
            name = 'Fraud %',
            line = dict(color='#CC0000', width=2.5),
            fill = 'tozeroy',
            fillcolor = 'rgba(204,0,0,0.1)'
        ))
        fig3.update_layout(
            title  = 'Digital & Fraud Complaint Trends',
            plot_bgcolor  = 'white',
            paper_bgcolor = 'white',
            height = 340
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        # Channel distribution
        channel_data = df['Channel'].value_counts().reset_index()
        channel_data.columns = ['Channel', 'Count']
        fig4 = px.pie(
            channel_data,
            values = 'Count',
            names  = 'Channel',
            title  = 'Complaints by Channel',
            color_discrete_sequence = px.colors.sequential.Blues_r
        )
        fig4.update_layout(height=340)
        st.plotly_chart(fig4, use_container_width=True)

    # Insights
    st.markdown("<p class='section-title'>💡 Key Insights</p>",
                unsafe_allow_html=True)
    insights = [
        "📈 Complaint volume grew 213% from 2019-2023 driven by digital adoption",
        "🔐 Fraud & Phishing complaints grew 495.5% — most alarming trend",
        "📱 Digital Payment Failure is now #1 complaint type at 15.7% of total",
        "🎯 ML Model forecasts 5,500 complaints in 2024 — 34% rise over 2023",
    ]
    for insight in insights:
        st.markdown(f"<div class='insight-box'>{insight}</div>",
                    unsafe_allow_html=True)

# ── TAB 2: BANK ANALYSIS ───────────────────
def render_bank_analysis(df):
    st.markdown("<p class='section-title'>🏦 Bank Performance Analysis</p>",
                unsafe_allow_html=True)

    bank_perf = df.groupby(['Bank_Name', 'Bank_Type']).agg(
        Total    = ('Complaint_ID',      'count'),
        Resolved = ('Is_Resolved',       'sum'),
        Avg_Days = ('Resolution_Days',   'mean'),
        Avg_Sat  = ('Satisfaction_Score','mean')
    ).reset_index()
    bank_perf['Resolution_Rate'] = (
        bank_perf['Resolved'] / bank_perf['Total'] * 100
    ).round(1)

    col1, col2 = st.columns(2)

    with col1:
        # Bank type comparison
        type_perf = df.groupby('Bank_Type').agg(
            Total    = ('Complaint_ID',    'count'),
            Resolved = ('Is_Resolved',     'sum'),
            Avg_Days = ('Resolution_Days', 'mean')
        ).reset_index()
        type_perf['Resolution_Rate'] = (
            type_perf['Resolved'] / type_perf['Total'] * 100
        ).round(1)

        fig = px.bar(
            type_perf.sort_values('Resolution_Rate', ascending=True),
            x     = 'Resolution_Rate',
            y     = 'Bank_Type',
            orientation = 'h',
            title = 'Resolution Rate by Bank Type',
            color = 'Resolution_Rate',
            color_continuous_scale = 'Blues',
            text  = type_perf.sort_values(
                        'Resolution_Rate')['Resolution_Rate'].apply(
                        lambda x: f'{x:.1f}%')
        )
        fig.update_layout(
            plot_bgcolor  = 'white',
            paper_bgcolor = 'white',
            height        = 320,
            showlegend    = False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Top 10 banks by complaints
        top_banks = bank_perf.nlargest(10, 'Total')
        fig2 = px.bar(
            top_banks.sort_values('Total', ascending=True),
            x     = 'Total',
            y     = 'Bank_Name',
            orientation = 'h',
            title = 'Top 10 Banks by Complaint Volume',
            color = 'Bank_Type',
            color_discrete_map = {
                'Public Sector Banks':  '#003366',
                'Private Sector Banks': '#006699',
                'Foreign Banks':        '#CC8800',
                'NBFCs':                '#CC0000'
            }
        )
        fig2.update_layout(
            plot_bgcolor  = 'white',
            paper_bgcolor = 'white',
            height        = 320
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Resolution rate vs avg days scatter
    fig3 = px.scatter(
        bank_perf,
        x     = 'Avg_Days',
        y     = 'Resolution_Rate',
        size  = 'Total',
        color = 'Bank_Type',
        hover_name = 'Bank_Name',
        title = 'Resolution Rate vs Days Taken (bubble size = complaint volume)',
        color_discrete_map = {
            'Public Sector Banks':  '#003366',
            'Private Sector Banks': '#006699',
            'Foreign Banks':        '#CC8800',
            'NBFCs':                '#CC0000'
        }
    )
    fig3.update_layout(
        plot_bgcolor  = 'white',
        paper_bgcolor = 'white',
        height        = 380
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── TAB 3: COMPLAINT ANALYSIS ──────────────
def render_complaint_analysis(df):
    st.markdown("<p class='section-title'>📋 Complaint Category Analysis</p>",
                unsafe_allow_html=True)

    cat_data = df.groupby('Complaint_Category').agg(
        Total    = ('Complaint_ID',    'count'),
        Resolved = ('Is_Resolved',     'sum'),
        Avg_Days = ('Resolution_Days', 'mean'),
        Avg_Amt  = ('Amount_Involved', 'mean')
    ).reset_index()
    cat_data['Resolution_Rate'] = (
        cat_data['Resolved'] / cat_data['Total'] * 100
    ).round(1)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            cat_data.sort_values('Total', ascending=False),
            x     = 'Complaint_Category',
            y     = 'Total',
            title = 'Complaints by Category',
            color = 'Total',
            color_continuous_scale = 'Blues',
            text  = 'Total'
        )
        fig.update_xaxes(tickangle=45)
        fig.update_layout(
            plot_bgcolor  = 'white',
            paper_bgcolor = 'white',
            height        = 380,
            showlegend    = False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.scatter(
            cat_data,
            x          = 'Avg_Days',
            y          = 'Resolution_Rate',
            size       = 'Total',
            color      = 'Avg_Amt',
            hover_name = 'Complaint_Category',
            title      = 'Resolution Rate vs Avg Days by Category',
            color_continuous_scale = 'RdYlGn'
        )
        fig2.update_layout(
            plot_bgcolor  = 'white',
            paper_bgcolor = 'white',
            height        = 380
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Year-wise category trend
    cat_year = df.groupby(
        ['Year', 'Complaint_Category']
    )['Complaint_ID'].count().reset_index()
    cat_year.columns = ['Year', 'Category', 'Count']

    top_cats = cat_data.nlargest(5, 'Total')['Complaint_Category'].tolist()
    cat_year_top = cat_year[cat_year['Category'].isin(top_cats)]

    fig3 = px.line(
        cat_year_top,
        x     = 'Year',
        y     = 'Count',
        color = 'Category',
        title = 'Top 5 Complaint Categories — Year-wise Trend',
        markers = True
    )
    fig3.update_layout(
        plot_bgcolor  = 'white',
        paper_bgcolor = 'white',
        height        = 360
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── TAB 4: REGIONAL ANALYSIS ───────────────
def render_regional_analysis(df):
    st.markdown("<p class='section-title'>🗺️ Regional Analysis</p>",
                unsafe_allow_html=True)

    region_data = df.groupby('Region').agg(
        Total    = ('Complaint_ID',    'count'),
        Resolved = ('Is_Resolved',     'sum'),
        Avg_Days = ('Resolution_Days', 'mean')
    ).reset_index()
    region_data['Resolution_Rate'] = (
        region_data['Resolved'] / region_data['Total'] * 100
    ).round(1)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            region_data,
            values = 'Total',
            names  = 'Region',
            title  = 'Complaint Distribution by Region',
            color_discrete_sequence = px.colors.sequential.Blues_r
        )
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(
            region_data.sort_values('Resolution_Rate', ascending=False),
            x     = 'Region',
            y     = 'Resolution_Rate',
            title = 'Resolution Rate by Region (%)',
            color = 'Resolution_Rate',
            color_continuous_scale = 'Blues',
            text  = region_data.sort_values(
                        'Resolution_Rate',
                        ascending=False
                    )['Resolution_Rate'].apply(lambda x: f'{x:.1f}%')
        )
        fig2.update_layout(
            plot_bgcolor  = 'white',
            paper_bgcolor = 'white',
            height        = 360,
            showlegend    = False
        )
        st.plotly_chart(fig2, use_container_width=True)

    # State-wise analysis
    state_data = df.groupby('State').agg(
        Total    = ('Complaint_ID',    'count'),
        Resolved = ('Is_Resolved',     'sum'),
        Avg_Days = ('Resolution_Days', 'mean')
    ).reset_index()
    state_data['Resolution_Rate'] = (
        state_data['Resolved'] / state_data['Total'] * 100
    ).round(1)

    fig3 = px.bar(
        state_data.sort_values('Total', ascending=False),
        x     = 'State',
        y     = 'Total',
        title = 'Complaints by State',
        color = 'Resolution_Rate',
        color_continuous_scale = 'RdYlGn',
        text  = 'Total'
    )
    fig3.update_xaxes(tickangle=45)
    fig3.update_layout(
        plot_bgcolor  = 'white',
        paper_bgcolor = 'white',
        height        = 400
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── TAB 5: ML PREDICTOR ────────────────────
def render_ml_predictor(df, model, encoders):
    st.markdown("<p class='section-title'>🤖 ML Resolution Predictor</p>",
                unsafe_allow_html=True)
    st.markdown(
        "Enter complaint details to predict the likely resolution outcome.",
        unsafe_allow_html=False
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        bank_type = st.selectbox(
            'Bank Type',
            sorted(df['Bank_Type'].unique())
        )
        category = st.selectbox(
            'Complaint Category',
            sorted(df['Complaint_Category'].unique())
        )

    with col2:
        region = st.selectbox(
            'Region',
            sorted(df['Region'].unique())
        )
        channel = st.selectbox(
            'Channel',
            sorted(df['Channel'].unique())
        )

    with col3:
        year   = st.selectbox('Year', [2024, 2025])
        month  = st.slider('Month', 1, 12, 6)
        amount = st.number_input(
            'Amount Involved (₹)',
            min_value = 100,
            max_value = 5000000,
            value     = 10000,
            step      = 1000
        )

    if st.button('🔮 Predict Resolution', type='primary'):
        is_digital = 1 if category in [
            'Digital Payment Failure', 'Mobile Banking Issues',
            'Internet Banking Issues', 'UPI Transaction Failure'
        ] else 0
        is_fraud   = 1 if category in [
            'Unauthorized Transactions', 'Fraud & Phishing'
        ] else 0

        input_df = pd.DataFrame([{
            'Bank_Type':          bank_type,
            'Complaint_Category': category,
            'Region':             region,
            'Channel':            channel,
            'Year':               year,
            'Month':              month,
            'Quarter':            (month - 1) // 3 + 1,
            'Amount_Involved':    amount,
            'Is_Digital':         is_digital,
            'Is_Fraud':           is_fraud,
            'High_Value':         1 if amount > 100000 else 0
        }])

        for col in ['Bank_Type','Complaint_Category','Region','Channel']:
            input_df[col] = encoders[col].transform(input_df[col])

        prediction = model.predict(input_df)[0]
        probs      = model.predict_proba(input_df)[0]
        classes    = model.classes_

        prob_df = pd.DataFrame({
            'Status':      classes,
            'Probability': probs * 100
        }).sort_values('Probability', ascending=False)

        col_r1, col_r2 = st.columns(2)

        with col_r1:
            color_map = {
                'Resolved':                 '🟢',
                'Partially Resolved':       '🟡',
                'Unresolved':               '🔴',
                'Withdrawn by Complainant': '⚪',
                'Under Process':            '🔵'
            }
            icon = color_map.get(prediction, '⚪')
            st.markdown(f"""
            <div style='background:#E8F0F7; border-radius:10px;
                        padding:20px; text-align:center;
                        border:2px solid #003366;'>
                <p style='font-size:40px; margin:0;'>{icon}</p>
                <p style='font-size:20px; font-weight:700;
                           color:#003366; margin:8px 0 4px 0;'>
                    {prediction}
                </p>
                <p style='font-size:12px; color:#666; margin:0;'>
                    Predicted Resolution Status
                </p>
            </div>
            """, unsafe_allow_html=True)

        with col_r2:
            fig = px.bar(
                prob_df,
                x     = 'Probability',
                y     = 'Status',
                orientation = 'h',
                title = 'Resolution Probability (%)',
                color = 'Probability',
                color_continuous_scale = 'Blues',
                text  = prob_df['Probability'].apply(
                            lambda x: f'{x:.1f}%')
            )
            fig.update_layout(
                plot_bgcolor  = 'white',
                paper_bgcolor = 'white',
                height        = 280,
                showlegend    = False
            )
            st.plotly_chart(fig, use_container_width=True)

# ── TAB 6: POLICY INSIGHTS ─────────────────
def render_policy_insights(df):
    st.markdown("<p class='section-title'>📜 Policy Recommendations</p>",
                unsafe_allow_html=True)

    policies = [
        {
            'icon':  '🔐',
            'title': '1. Strengthen Digital Payment Security',
            'data':  'Digital Payment Failure grew 534.6% (2019-2023)',
            'rec':   'Mandate two-factor authentication for all transactions '
                     'above ₹5,000. Establish 24-hour digital complaint '
                     'resolution mechanism.'
        },
        {
            'icon':  '🏢',
            'title': '2. NBFC Regulatory Oversight Enhancement',
            'data':  'NBFCs resolve only 40.2% of complaints vs 50.0% for banks',
            'rec':   'Introduce mandatory resolution timelines for NBFCs with '
                     'penalty frameworks for non-compliance.'
        },
        {
            'icon':  '🚨',
            'title': '3. Anti-Fraud Task Force',
            'data':  'Fraud & Phishing grew 495.5% from 2019-2023',
            'rec':   'Establish RBI Digital Fraud Task Force with real-time '
                     'monitoring and inter-bank fraud intelligence sharing.'
        },
        {
            'icon':  '🏛️',
            'title': '4. Public Sector Bank Resolution Improvement',
            'data':  'PSBs take 2.2 days longer than private banks',
            'rec':   'Implement automated complaint routing and mandatory '
                     '15-day resolution timelines for public sector banks.'
        },
        {
            'icon':  '📊',
            'title': '5. Proactive Capacity Building',
            'data':  'ML forecasts 6,300 complaints in 2025 — 34% rise',
            'rec':   'Expand ombudsman capacity, deploy AI complaint triage, '
                     'establish regional complaint processing centers.'
        },
    ]

    for p in policies:
        col1, col2, col3 = st.columns([0.5, 2.5, 3.5])
        with col1:
            st.markdown(
                f"<div style='font-size:30px;text-align:center;"
                f"padding-top:10px;'>{p['icon']}</div>",
                unsafe_allow_html=True
            )
        with col2:
            st.markdown(
                f"**{p['title']}**\n\n"
                f"📌 *Data: {p['data']}*"
            )
        with col3:
            st.markdown(
                f"<div class='insight-box'>{p['rec']}</div>",
                unsafe_allow_html=True
            )
        st.markdown("---")

# ── MAIN APP ───────────────────────────────
def main():
    # Header
    st.markdown("""
    <div class='rbi-header'>
        <h1>🏦 RBI Consumer Complaint Intelligence System</h1>
        <p>Data Analytics & Policy Research Dashboard |
           Consumer Education & Protection Department</p>
    </div>
    """, unsafe_allow_html=True)

    # Load data
    data          = load_all_data()
    model, encoders = load_model()
    df            = data['complaints']

    # Sidebar filters
    years, bank_types, regions, categories = render_sidebar(df)
    filtered_df = filter_data(df, years, bank_types, regions, categories)

    if len(filtered_df) == 0:
        st.warning("No data matches selected filters. Please adjust filters.")
        return

    # KPIs
    render_kpis(filtered_df, data['forecast'])

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        '📊 Overview',
        '🏦 Bank Analysis',
        '📋 Complaints',
        '🗺️ Regional',
        '🤖 ML Predictor',
        '📜 Policy'
    ])

    with tab1: render_overview(filtered_df, data['yearly'])
    with tab2: render_bank_analysis(filtered_df)
    with tab3: render_complaint_analysis(filtered_df)
    with tab4: render_regional_analysis(filtered_df)
    with tab5: render_ml_predictor(filtered_df, model, encoders)
    with tab6: render_policy_insights(filtered_df)

main()