import streamlit as st
import joblib
import pandas as pd
import numpy as np

# 1. Load the saved model, scaler, and label encoder
try:
    svc_tuned = joblib.load('svc_tuned_model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
except FileNotFoundError:
    st.error("Error: One or more model components not found. Make sure 'svc_tuned_model.pkl', 'scaler.pkl', and 'label_encoder.pkl' are in the same directory.")
    st.stop()

# 2. Define the 16 feature names (from X_train.columns)
feature_names = [
    'Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'AspectRation',
    'Eccentricity', 'ConvexArea', 'EquivDiameter', 'Extent', 'Solidity',
    'roundness', 'Compactness', 'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3',
    'ShapeFactor4'
]

# 3. Streamlit app title
st.title('Dry Bean Classification App')
st.write('Enter the characteristics of the bean to predict its class.')

# 4. Create input fields for the 16 features
input_data = {}

# Organize inputs into two columns for better layout
col1, col2 = st.columns(2)

with col1:
    input_data['Area'] = st.number_input('Area', min_value=1.0, value=28395.0, format="%.4f")
    input_data['MajorAxisLength'] = st.number_input('Major Axis Length', min_value=1.0, value=208.178117, format="%.4f")
    input_data['AspectRation'] = st.number_input('Aspect Ration', min_value=0.0, value=1.197191, format="%.6f")
    input_data['ConvexArea'] = st.number_input('Convex Area', min_value=1.0, value=28715.0, format="%.4f")
    input_data['Extent'] = st.number_input('Extent', min_value=0.0, value=0.763923, format="%.6f")
    input_data['roundness'] = st.number_input('Roundness', min_value=0.0, value=0.985006, format="%.6f")
    input_data['ShapeFactor1'] = st.number_input('Shape Factor 1', min_value=0.0, value=0.006657, format="%.6f")
    input_data['ShapeFactor3'] = st.number_input('Shape Factor 3', min_value=0.0, value=0.999660, format="%.6f")

with col2:
    input_data['Perimeter'] = st.number_input('Perimeter', min_value=1.0, value=610.291000, format="%.4f")
    input_data['MinorAxisLength'] = st.number_input('Minor Axis Length', min_value=1.0, value=173.888747, format="%.4f")
    input_data['Eccentricity'] = st.number_input('Eccentricity', min_value=0.0, value=0.549581, format="%.6f")
    input_data['EquivDiameter'] = st.number_input('Equivalent Diameter', min_value=1.0, value=190.141097, format="%.4f")
    input_data['Solidity'] = st.number_input('Solidity', min_value=0.0, value=0.987071, format="%.6f")
    input_data['Compactness'] = st.number_input('Compactness', min_value=0.0, value=0.941914, format="%.6f")
    input_data['ShapeFactor2'] = st.number_input('Shape Factor 2', min_value=0.0, value=0.002871, format="%.6f")
    input_data['ShapeFactor4'] = st.number_input('Shape Factor 4', min_value=0.0, value=0.970110, format="%.6f")

# 5. Prediction button
if st.button('Predict Bean Class'):
    # a. Collect user inputs into a pandas DataFrame
    input_df = pd.DataFrame([input_data], columns=feature_names)

    # b. Scale the input data
    input_scaled = scaler.transform(input_df)

    # c. Make a prediction
    prediction_encoded = svc_tuned.predict(input_scaled)

    # d. Inverse transform to get the original class name
    predicted_class = label_encoder.inverse_transform(prediction_encoded)

    # e. Display the predicted bean class
    st.success(f"The predicted bean class is: **{predicted_class[0]}**")

# Optional: Display feature names and their order for debugging/info
st.sidebar.subheader("Feature Order:")
st.sidebar.write(feature_names)
