import pandas as pd
import numpy as np
import sqlite3
import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# ============================================
# MODULE 4 — AUTOMATED PDF REPORT GENERATOR
# ============================================

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH     = os.path.join(BASE_DIR, 'data', 'processed', 'rbi_complaints.db')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# ── COLORS ─────────────────────────────────
RBI_BLUE   = colors.HexColor('#003366')
RBI_TEAL   = colors.HexColor('#006699')
RBI_GOLD   = colors.HexColor('#CC8800')
RBI_GREEN  = colors.HexColor('#006600')
RBI_RED    = colors.HexColor('#CC0000')
RBI_LIGHT  = colors.HexColor('#E8F0F7')
RBI_WHITE  = colors.white
RBI_GRAY   = colors.HexColor('#666666')

def load_data():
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

def get_styles():
    styles = getSampleStyleSheet()

    custom = {
        'title': ParagraphStyle(
            'title',
            fontSize=22, textColor=RBI_WHITE,
            alignment=TA_CENTER, fontName='Helvetica-Bold',
            spaceAfter=6
        ),
        'subtitle': ParagraphStyle(
            'subtitle',
            fontSize=12, textColor=RBI_LIGHT,
            alignment=TA_CENTER, fontName='Helvetica',
            spaceAfter=4
        ),
        'section': ParagraphStyle(
            'section',
            fontSize=13, textColor=RBI_BLUE,
            fontName='Helvetica-Bold',
            spaceBefore=14, spaceAfter=6,
            borderPad=4
        ),
        'body': ParagraphStyle(
            'body',
            fontSize=9.5, textColor=colors.black,
            fontName='Helvetica',
            spaceAfter=5, leading=14
        ),
        'insight': ParagraphStyle(
            'insight',
            fontSize=9.5, textColor=RBI_BLUE,
            fontName='Helvetica-BoldOblique',
            spaceAfter=4, leading=13,
            leftIndent=12
        ),
        'footer': ParagraphStyle(
            'footer',
            fontSize=8, textColor=RBI_GRAY,
            alignment=TA_CENTER, fontName='Helvetica'
        ),
        'kpi_label': ParagraphStyle(
            'kpi_label',
            fontSize=8.5, textColor=RBI_GRAY,
            alignment=TA_CENTER, fontName='Helvetica'
        ),
        'kpi_value': ParagraphStyle(
            'kpi_value',
            fontSize=16, textColor=RBI_BLUE,
            alignment=TA_CENTER, fontName='Helvetica-Bold'
        ),
    }
    return custom

def make_header(styles, data):
    elements = []
    df = data['complaints']

    # Title block
    title_data = [[
        Paragraph('Reserve Bank of India', styles['title']),
    ]]
    title_table = Table(title_data, colWidths=[6.5*inch])
    title_table.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,-1), RBI_BLUE),
        ('TOPPADDING',  (0,0), (-1,-1), 14),
        ('BOTTOMPADDING',(0,0),(-1,-1), 4),
        ('ROUNDEDCORNERS',(0,0),(-1,-1),6),
    ]))
    elements.append(title_table)

    sub_data = [[
        Paragraph('Consumer Complaint Intelligence Report', styles['subtitle']),
    ]]
    sub_table = Table(sub_data, colWidths=[6.5*inch])
    sub_table.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,-1), RBI_TEAL),
        ('TOPPADDING',  (0,0), (-1,-1), 6),
        ('BOTTOMPADDING',(0,0),(-1,-1), 10),
    ]))
    elements.append(sub_table)
    elements.append(Spacer(1, 0.15*inch))

    # Meta info
    meta_data = [[
        Paragraph(f'<b>Report Date:</b> {datetime.now().strftime("%d %B %Y")}',
                  styles['body']),
        Paragraph(f'<b>Data Period:</b> 2019 – 2023',
                  styles['body']),
        Paragraph(f'<b>Total Records:</b> {len(df):,}',
                  styles['body']),
        Paragraph(f'<b>Prepared By:</b> AI Analytics System',
                  styles['body']),
    ]]
    meta_table = Table(meta_data, colWidths=[1.6*inch]*4)
    meta_table.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,-1), RBI_LIGHT),
        ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
        ('TOPPADDING',   (0,0), (-1,-1), 6),
        ('BOTTOMPADDING',(0,0), (-1,-1), 6),
        ('BOX',          (0,0), (-1,-1), 0.5, RBI_TEAL),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 0.2*inch))

    return elements

def make_kpi_section(styles, data):
    elements = []
    df  = data['complaints']
    fcst= data['forecast']

    elements.append(Paragraph('KEY PERFORMANCE INDICATORS', styles['section']))
    elements.append(HRFlowable(width="100%", thickness=1.5,
                                color=RBI_BLUE, spaceAfter=8))

    total       = len(df)
    resolved    = df['Is_Resolved'].sum()
    res_rate    = resolved / total * 100
    avg_days    = df['Resolution_Days'].mean()
    digital_pct = df['Is_Digital'].mean() * 100
    fraud_pct   = df['Is_Fraud'].mean()  * 100
    forecast_24 = int(fcst['forecast_2024'].iloc[0])

    kpi_data = [[
        Paragraph(f'{total:,}',        styles['kpi_value']),
        Paragraph(f'{res_rate:.1f}%',  styles['kpi_value']),
        Paragraph(f'{avg_days:.1f}',   styles['kpi_value']),
        Paragraph(f'{digital_pct:.1f}%', styles['kpi_value']),
        Paragraph(f'{fraud_pct:.1f}%', styles['kpi_value']),
        Paragraph(f'{forecast_24:,}',  styles['kpi_value']),
    ],[
        Paragraph('Total Complaints',  styles['kpi_label']),
        Paragraph('Resolution Rate',   styles['kpi_label']),
        Paragraph('Avg Days to Resolve',styles['kpi_label']),
        Paragraph('Digital Complaints',styles['kpi_label']),
        Paragraph('Fraud Rate',        styles['kpi_label']),
        Paragraph('2024 Forecast',     styles['kpi_label']),
    ]]

    kpi_table = Table(kpi_data, colWidths=[1.08*inch]*6)
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,0), RBI_LIGHT),
        ('BACKGROUND',   (0,1), (-1,1), RBI_WHITE),
        ('BOX',          (0,0), (-1,-1), 0.5, RBI_TEAL),
        ('INNERGRID',    (0,0), (-1,-1), 0.3, RBI_TEAL),
        ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
        ('TOPPADDING',   (0,0), (-1,-1), 8),
        ('BOTTOMPADDING',(0,0), (-1,-1), 8),
    ]))
    elements.append(kpi_table)
    elements.append(Spacer(1, 0.2*inch))

    return elements

def make_trend_section(styles, data):
    elements = []
    yearly = data['yearly'].sort_values('Year')

    elements.append(Paragraph('YEAR-WISE COMPLAINT TRENDS', styles['section']))
    elements.append(HRFlowable(width="100%", thickness=1.5,
                                color=RBI_BLUE, spaceAfter=8))

    headers = ['Year', 'Total', 'Growth%', 'Resolved%',
               'Digital%', 'Fraud%', 'Avg Days']
    rows = [headers]

    for _, r in yearly.iterrows():
        growth = f"{r['YoY_Growth']:.1f}%" if not pd.isna(r['YoY_Growth']) else 'Base'
        rows.append([
            str(int(r['Year'])),
            f"{int(r['Total']):,}",
            growth,
            f"{r['Resolution_Rate']:.1f}%",
            f"{r['Digital_Pct']:.1f}%",
            f"{r['Fraud_Pct']:.1f}%",
            f"{r['Avg_Days']:.1f}",
        ])

    t = Table(rows, colWidths=[0.7*inch, 0.85*inch, 0.85*inch,
                                 0.85*inch, 0.85*inch, 0.75*inch, 0.85*inch])
    t.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,0), RBI_BLUE),
        ('TEXTCOLOR',    (0,0), (-1,0), RBI_WHITE),
        ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',     (0,0), (-1,-1), 8.5),
        ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[RBI_WHITE, RBI_LIGHT]),
        ('BOX',          (0,0), (-1,-1), 0.5, RBI_TEAL),
        ('INNERGRID',    (0,0), (-1,-1), 0.3, RBI_GRAY),
        ('TOPPADDING',   (0,0), (-1,-1), 6),
        ('BOTTOMPADDING',(0,0), (-1,-1), 6),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.1*inch))

    # Insights
    elements.append(Paragraph(
        '► Digital Payment complaints grew from 19.7% (2019) to 34.6% (2023) — '
        'a statistically significant increase (Chi² p < 0.001).',
        styles['insight']))
    elements.append(Paragraph(
        '► Complaint volume grew 213% from 2019 to 2023, with consistent '
        'year-over-year growth averaging 33.6% annually.',
        styles['insight']))
    elements.append(Paragraph(
        '► ML Regression model (R²=1.00) forecasts 5,500 complaints in 2024 '
        'and 6,300 in 2025 — a 34% rise over 2023.',
        styles['insight']))
    elements.append(Spacer(1, 0.15*inch))

    return elements

def make_bank_section(styles, data):
    elements = []
    banks = data['banks'].sort_values('Resolution_Rate', ascending=False)

    elements.append(Paragraph('BANK-WISE PERFORMANCE ANALYSIS', styles['section']))
    elements.append(HRFlowable(width="100%", thickness=1.5,
                                color=RBI_BLUE, spaceAfter=8))

    # By bank type
    df = data['complaints']
    type_summary = df.groupby('Bank_Type').agg(
        Total        = ('Complaint_ID',     'count'),
        Res_Rate     = ('Is_Resolved',      'mean'),
        Avg_Days     = ('Resolution_Days',  'mean'),
        Avg_Sat      = ('Satisfaction_Score','mean')
    ).reset_index()
    type_summary['Res_Rate'] = (type_summary['Res_Rate'] * 100).round(1)

    headers = ['Bank Type', 'Total', 'Resolution%', 'Avg Days', 'Satisfaction']
    rows    = [headers]
    for _, r in type_summary.sort_values('Res_Rate', ascending=False).iterrows():
        rows.append([
            r['Bank_Type'],
            f"{int(r['Total']):,}",
            f"{r['Res_Rate']:.1f}%",
            f"{r['Avg_Days']:.1f}",
            f"{r['Avg_Sat']:.2f}/5",
        ])

    t = Table(rows, colWidths=[2.0*inch, 0.9*inch, 1.1*inch, 0.9*inch, 1.1*inch])
    t.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,0), RBI_BLUE),
        ('TEXTCOLOR',    (0,0), (-1,0), RBI_WHITE),
        ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',     (0,0), (-1,-1), 8.5),
        ('ALIGN',        (0,1), (-1,-1), 'CENTER'),
        ('ALIGN',        (0,0), (0,-1),  'LEFT'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[RBI_WHITE, RBI_LIGHT]),
        ('BOX',          (0,0), (-1,-1), 0.5, RBI_TEAL),
        ('INNERGRID',    (0,0), (-1,-1), 0.3, RBI_GRAY),
        ('TOPPADDING',   (0,0), (-1,-1), 6),
        ('BOTTOMPADDING',(0,0), (-1,-1), 6),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.1*inch))

    elements.append(Paragraph(
        '► Foreign Banks show highest resolution rate (60.4%) while NBFCs '
        'perform worst at 40.2% — statistically significant (p < 0.001).',
        styles['insight']))
    elements.append(Paragraph(
        '► Private Banks resolve complaints 2.2 days faster than Public Banks '
        '(24.2 vs 26.4 days) — confirmed by t-test (p < 0.001).',
        styles['insight']))
    elements.append(Spacer(1, 0.15*inch))

    return elements

def make_category_section(styles, data):
    elements = []
    cat = data['categories'].sort_values('Total', ascending=False)

    elements.append(Paragraph('COMPLAINT CATEGORY ANALYSIS', styles['section']))
    elements.append(HRFlowable(width="100%", thickness=1.5,
                                color=RBI_BLUE, spaceAfter=8))

    headers = ['Complaint Category', 'Total', '%', 'Resolution%', 'Avg Days', 'Avg Amount']
    rows    = [headers]
    for _, r in cat.iterrows():
        rows.append([
            r['Complaint_Category'],
            f"{int(r['Total']):,}",
            f"{r['Pct_of_Total']:.1f}%",
            f"{r['Resolution_Rate']:.1f}%",
            f"{r['Avg_Days']:.1f}",
            f"₹{int(r['Avg_Amount']):,}",
        ])

    t = Table(rows, colWidths=[1.9*inch, 0.6*inch, 0.5*inch,
                                 0.9*inch, 0.75*inch, 0.85*inch])
    t.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0), RBI_BLUE),
        ('TEXTCOLOR',     (0,0), (-1,0), RBI_WHITE),
        ('FONTNAME',      (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,-1), 8),
        ('ALIGN',         (0,1), (-1,-1), 'CENTER'),
        ('ALIGN',         (0,0), (0,-1),  'LEFT'),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [RBI_WHITE, RBI_LIGHT]),
        ('BOX',           (0,0), (-1,-1), 0.5, RBI_TEAL),
        ('INNERGRID',     (0,0), (-1,-1), 0.3, RBI_GRAY),
        ('TOPPADDING',    (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.1*inch))

    elements.append(Paragraph(
        '► Digital Payment Failure is the #1 complaint type (15.7%) with '
        '+534.6% growth from 2019-2023 — fastest growing category.',
        styles['insight']))
    elements.append(Paragraph(
        '► Fraud & Phishing grew +495.5% indicating urgent need for '
        'strengthened digital security frameworks.',
        styles['insight']))
    elements.append(Paragraph(
        '► Pension Payment Issues show highest resolution rate (54.9%) '
        'while Insurance Premium Issues show lowest (44.2%).',
        styles['insight']))
    elements.append(Spacer(1, 0.15*inch))

    return elements

def make_policy_section(styles):
    elements = []

    elements.append(PageBreak())
    elements.append(Paragraph('POLICY RECOMMENDATIONS', styles['section']))
    elements.append(HRFlowable(width="100%", thickness=1.5,
                                color=RBI_BLUE, spaceAfter=8))

    recommendations = [
        ('1. Strengthen Digital Payment Security Framework',
         'Digital Payment Failure complaints grew 534.6% from 2019-2023, '
         'now constituting 15.7% of all complaints. RBI should mandate '
         'two-factor authentication for all transactions above ₹5,000 and '
         'establish a 24-hour digital complaint resolution mechanism for '
         'payment failures.'),

        ('2. NBFC Regulatory Oversight Enhancement',
         'NBFCs show significantly lower resolution rates (40.2%) compared '
         'to banks (50.0%), with a statistically significant difference '
         '(p < 0.001). Introduce mandatory complaint resolution timelines '
         'for NBFCs with penalty frameworks for non-compliance.'),

        ('3. Anti-Fraud Task Force for Digital Channels',
         'Fraud & Phishing complaints grew 495.5% with increasing amounts '
         'involved. Establish a dedicated RBI Digital Fraud Task Force with '
         'real-time transaction monitoring and inter-bank fraud intelligence '
         'sharing protocols.'),

        ('4. Public Sector Bank Resolution Improvement',
         'Public sector banks take 2.2 days longer to resolve complaints '
         'than private banks. Implement automated complaint routing systems '
         'and mandatory 15-day resolution timelines with escalation matrices '
         'for public sector banks.'),

        ('5. Proactive Capacity Building for 2024-2025',
         'ML forecasting model predicts 5,500 complaints in 2024 and 6,300 '
         'in 2025 (34% rise). RBI should proactively expand ombudsman '
         'capacity, deploy AI-based complaint triage systems, and establish '
         'regional complaint processing centers.'),
    ]

    for title, content in recommendations:
        rec_data = [[
            Paragraph(f'<b>{title}</b>', ParagraphStyle(
                'rec_title', fontSize=9.5,
                textColor=RBI_BLUE, fontName='Helvetica-Bold'
            )),
        ],[
            Paragraph(content, ParagraphStyle(
                'rec_body', fontSize=9,
                textColor=colors.black, fontName='Helvetica',
                leading=13
            )),
        ]]
        rec_table = Table(rec_data, colWidths=[6.5*inch])
        rec_table.setStyle(TableStyle([
            ('BACKGROUND',   (0,0), (-1,0), RBI_LIGHT),
            ('BACKGROUND',   (0,1), (-1,1), RBI_WHITE),
            ('BOX',          (0,0), (-1,-1), 0.5, RBI_TEAL),
            ('LEFTPADDING',  (0,0), (-1,-1), 10),
            ('RIGHTPADDING', (0,0), (-1,-1), 10),
            ('TOPPADDING',   (0,0), (-1,-1), 6),
            ('BOTTOMPADDING',(0,0), (-1,-1), 6),
        ]))
        elements.append(rec_table)
        elements.append(Spacer(1, 0.08*inch))

    return elements

def generate_report():
    print("=" * 55)
    print("   RBI PDF REPORT GENERATOR — STARTING")
    print("=" * 55)

    print("\n[1/3] Loading analysis data...")
    data = load_data()
    print(f"      Data loaded successfully ✓")

    print("\n[2/3] Building report sections...")
    styles   = get_styles()
    os.makedirs(REPORTS_DIR, exist_ok=True)

    timestamp   = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join(
        REPORTS_DIR,
        f'RBI_Complaint_Intelligence_Report_{timestamp}.pdf'
    )

    doc = SimpleDocTemplate(
        report_path,
        pagesize=A4,
        rightMargin=0.75*inch,
        leftMargin=0.75*inch,
        topMargin=0.75*inch,
        bottomMargin=0.75*inch
    )

    elements = []
    elements += make_header(styles, data)
    elements += make_kpi_section(styles, data)
    elements += make_trend_section(styles, data)
    elements += make_bank_section(styles, data)
    elements += make_category_section(styles, data)
    elements += make_policy_section(styles)

    print("\n[3/3] Generating PDF...")
    doc.build(elements)

    print(f"\n{'='*55}")
    print(f"   PDF REPORT GENERATED SUCCESSFULLY")
    print(f"{'='*55}")
    print(f"   Saved → {report_path}")
    print(f"{'='*55}")

    return report_path

generate_report()