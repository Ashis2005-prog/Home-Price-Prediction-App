import pickle

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")


def add_log_area(X):
    X = X.copy()
    X["log_area"] = np.log(X.pop("area_sqft"))
    return X


# model=pickle.load(open('home_price_prediction_model.pkl', 'rb'))
model = pickle.load(open('home_price_prediction_model.pkl', 'rb'))
columns = model.feature_names_in_

# model = saved["model"]
# columns = saved["columns"]


st.title("🏠 House Price Prediction")

with st.form("house_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        area = st.number_input("Area (sq ft)", 454, 3996, 1500)
        bedrooms = st.number_input("Bedrooms", 1, 6, 3)
        bathrooms = st.number_input("Bathrooms", 1, 5, 2)
        floors = st.number_input("Floors", 1, 4, 2)

    with col2:
        age = st.number_input("Property age (years)", 0, 30, 5)
        parking = st.number_input("Parking spaces", 0, 2, 1)
        distance = st.number_input(
            "Distance to city centre (km)", 0.5, 18.0, 5.0, step=0.5
        )
        locality = st.selectbox("Locality", ["Balasore", "Berhampur", "Bhubaneswar", "Cuttack", "Khurda", "Puri", "Rourkela", "Sambalpur"])

    with col3:
        property_type = st.selectbox("Property type", ["Apartment", "Independent House", "Villa"])
        furnishing = st.selectbox("Furnishing status", ["Furnished", "Semi-Furnished", "Unfurnished"])
        transport = st.selectbox("Public transport", ["Good", "Average", "Poor"])
        school = st.checkbox("School nearby", value=True)
        hospital = st.checkbox("Hospital nearby", value=True)

    submitted = st.form_submit_button("Predict price", type="primary")

if submitted:
    house = pd.DataFrame([{
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floors": floors,
        "property_age_years": age,
        "parking_spaces": parking,
        "furnishing_status": furnishing,
        "property_type": property_type,
        "locality": locality,
        "distance_to_city_center_km": distance,
        "nearby_school": int(school),
        "nearby_hospital": int(hospital),
        "public_transport": transport,
    }])
    encoded = pd.get_dummies(house, dtype=int)

    if "log_area" in columns:   # model trained on log price and log area
        encoded = add_log_area(encoded).reindex(columns=columns, fill_value=0)
        price = np.exp(np.ravel(model.predict(encoded))[0])
    else:                       # normal linear regression
        encoded = encoded.reindex(columns=columns, fill_value=0)
        price = np.ravel(model.predict(encoded))[0]

    st.success(f"Estimated price: ₹ {price:,.2f} lakh")