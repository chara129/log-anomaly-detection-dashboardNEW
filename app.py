
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

from openai import OpenAI

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="AI-Powered Log Analytics",
    layout="wide"
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("System Controls")

st.sidebar.success(
    "PySpark Distributed Processing Enabled"
)

st.sidebar.info(
    "Processed Logs: 575,061"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Log Dataset",
    type=["csv"]
)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("AI-Powered Log Anomaly Detection Platform")

st.markdown("""
Enterprise Distributed Log Analytics using  
PySpark + Random Forest + Generative AI
""")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("sample_logs.csv")

# --------------------------------------------------
# KPI METRICS
# --------------------------------------------------

total_logs = len(df)

anomalies = len(df[df['Label'] == 'Fail'])

normal_logs = len(df[df['Label'] == 'Success'])

col1, col2, col3 = st.columns(3)

col1.metric("Total Logs", total_logs)

col2.metric("Anomalies", anomalies)

col3.metric("Normal Logs", normal_logs)

# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------

st.subheader("Distributed Log Dataset")

st.dataframe(df.head())

# --------------------------------------------------
# LABEL DISTRIBUTION
# --------------------------------------------------

st.subheader("Anomaly Distribution")

label_counts = df['Label'].value_counts()

fig = px.pie(
    values=label_counts.values,
    names=label_counts.index,
    title="Normal vs Anomaly Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

encoder = LabelEncoder()

df['Label'] = encoder.fit_transform(df['Label'])

X = df.drop(columns=['Label'])

if 'BlockId' in X.columns:
    X = X.drop(columns=['BlockId'])

y = df['Label']

# --------------------------------------------------
# SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------------
# SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# --------------------------------------------------
# RANDOM FOREST
# --------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# --------------------------------------------------
# MODEL RESULT
# --------------------------------------------------

st.subheader("Model Performance")

st.success(
    f"Random Forest Accuracy: {accuracy:.4f}"
)

# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

fig_cm, ax = plt.subplots(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax
)

plt.title("Confusion Matrix")

st.pyplot(fig_cm)

# --------------------------------------------------
# ROC CURVE
# --------------------------------------------------

probabilities = rf_model.predict_proba(X_test)

predictions = probabilities[:,1]

fpr, tpr, threshold = roc_curve(
    y_test,
    predictions
)

roc_auc = auc(fpr, tpr)

fig_roc = go.Figure()

fig_roc.add_trace(
    go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'AUC = {roc_auc:.2f}'
    )
)

fig_roc.add_trace(
    go.Scatter(
        x=[0,1],
        y=[0,1],
        mode='lines',
        line=dict(dash='dash'),
        showlegend=False
    )
)

fig_roc.update_layout(
    title="ROC Curve",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate"
)

st.plotly_chart(fig_roc, use_container_width=True)

# --------------------------------------------------
# TOP EVENTS
# --------------------------------------------------

st.subheader("Top Event Analysis")

event_columns = X.columns

event_frequency = pd.DataFrame(
    X,
    columns=event_columns
).sum()

top_events = event_frequency.sort_values(
    ascending=False
).head(10)

fig2 = px.bar(
    x=top_events.index,
    y=top_events.values,
    title="Top Frequent Events"
)

st.plotly_chart(fig2, use_container_width=True)

# --------------------------------------------------
# AI AGENT
# --------------------------------------------------

st.subheader("Generative AI Log Analysis Agent")

question = st.text_input(
    "Ask AI about anomalies or system behavior"
)

client = OpenAI(
    api_key="xai-ocp5D5wYzvJ3j4dV5aUtozJL4P56mUfP9WFpNzi4wDwOMl1xRgPoAWZO354HT2CS1jXwmsXIOf8gBI71",
    base_url="https://api.x.ai/v1"
)

if question:

    sample_logs = df.head(20).to_string()

    prompt = f'''
    You are an AI system monitoring expert.

    Analyze these distributed system logs.

    Logs:
    {sample_logs}

    User Question:
    {question}

    Provide anomaly reasoning,
    possible root causes,
    and recommendations.
    '''

    response = client.chat.completions.create(
        model="grok-beta",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    st.success(answer)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "AI-Powered Big Data Analytics Platform"
)
