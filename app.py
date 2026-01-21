import streamlit as st
import joblib
import numpy as np

# 1. Load the saved model and scaler
try:
    model = joblib.load('model/wine_model.joblib')
    scaler = joblib.load('model/wine_scaler.joblib')
except FileNotFoundError:
    st.error("Error: Model or Scaler file not found. Please run 'model_development.py' first.")
    st.stop()

# 2. App Title and Description
st.title("🍷 Wine Cultivar Prediction System")
st.write("""
This system predicts the origin (cultivar) of a wine based on its chemical properties.
Please enter the values for the chemical features below.
""")

# 3. User Input Form
# We create a sidebar or main column for inputs corresponding to our 6 features
st.subheader("Input Chemical Properties")

col1, col2 = st.columns(2)

with col1:
    alcohol = st.number_input("Alcohol", min_value=10.0, max_value=15.0, value=13.0, step=0.1)
    flavanoids = st.number_input("Flavanoids", min_value=0.0, max_value=6.0, value=2.0, step=0.1)
    color_intensity = st.number_input("Color Intensity", min_value=1.0, max_value=13.0, value=5.0, step=0.1)

with col2:
    hue = st.number_input("Hue", min_value=0.0, max_value=2.0, value=1.0, step=0.01)
    proline = st.number_input("Proline", min_value=200, max_value=1700, value=700, step=10)
    magnesium = st.number_input("Magnesium", min_value=60, max_value=170, value=100, step=1)

# 4. Prediction Logic
if st.button("Predict Cultivar"):
    # Create an array of the inputs in the EXACT order used during training
    input_data = np.array([[alcohol, flavanoids, color_intensity, hue, proline, magnesium]])
    
    # Scale the input data using the loaded scaler
    input_data_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_data_scaled)
    prediction_prob = model.predict_proba(input_data_scaled)
    
    # Map class index to Class Name (0-> Class 0, 1-> Class 1, etc.)
    # The sklearn wine dataset target names are 'class_0', 'class_1', 'class_2'
    class_mapping = {0: "Cultivar 1 (Class 0)", 1: "Cultivar 2 (Class 1)", 2: "Cultivar 3 (Class 2)"}
    result = class_mapping.get(prediction[0])
    
    # Display Result
    st.success(f"**Predicted Origin:** {result}")
    
    # Optional: Show confidence scores
    st.write("Confidence Scores:")
    st.bar_chart(prediction_prob[0])