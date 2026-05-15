import streamlit as st
import joblib
import numpy as np

# Load files
model = joblib.load('lead_scoring_model.pkl')
scaler = joblib.load('scaler.pkl')

# Title
st.title('Lead Scoring System')

# Inputs
visits = st.number_input('Total Visits')
time_spent = st.number_input('Time Spent on Website')
page_views = st.number_input('Page Views Per Visit')

# Input array
input_data = np.array([[visits, time_spent, page_views]])

# Scaling
input_data = scaler.transform(input_data)

# Prediction
prediction = model.predict_proba(input_data)[0][1]

# Score
score = int(prediction * 100)

# Output
st.subheader(f'Lead Score: {score}')

if prediction >= 0.5:
    st.success('Customer is Likely to Purchase the Product ✅')
else:
    st.error('Customer is Not Likely to Purchase the Product ❌')