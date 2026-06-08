import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# ================================
# 1. CONFIG
# ================================
st.set_page_config(page_title="Crop AI System", layout="wide")
st.title("🌱 Crop Recommendation & Yield Prediction")


# ================================
# 2. LOAD MODELS
# ================================
clf_model = joblib.load("crop_classifier.pkl")
yield_model = joblib.load( "yield_regressor.pkl")
le = joblib.load("label_encoder.pkl")

# ================================
# 3. UPLOAD
# ================================
with st.form("form"):
    farm_name = st.text_input("Farm Name")
    file = st.file_uploader("Upload CSV", type=["csv"])
    run = st.form_submit_button("Predict")

# ================================
# 4. PROCESS
# ================================
if run:

    if file is None:
        st.error("Upload CSV")
        st.stop()

    df = pd.read_csv(file)

    # ----------------------------
    # CLEAN COLUMN NAMES
    # ----------------------------
    df.columns = df.columns.str.strip().str.lower()

    rename_map = {
        "n": "N",
        "p": "P",
        "k": "K",
        "temp": "Temperature",
        "temperature": "Temperature",
        "humidity": "Humidity",
        "ph": "ph"
    }

    df = df.rename(columns=rename_map)

    features = ['N','P','K','Temperature','Humidity','ph']

    if any(col not in df.columns for col in features):
        st.error(f"Missing columns: {features}")
        st.stop()

    X = df[features].copy()
    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isnull().any().any():
        st.error("Invalid numeric values found")
        st.stop()

    # ================================
    # STEP 1: CROP PREDICTION
    # ================================
    crop_encoded = clf_model.predict(X)
    crop_name = le.inverse_transform(crop_encoded)

    # ================================
    # STEP 2: YIELD PREDICTION
    # ================================
    X_yield = X.copy()
    X_yield["Crop"] = crop_encoded  # MUST MATCH TRAINING

    X_yield = X_yield[['N','P','K','Temperature','Humidity','ph','Crop']]

    yield_pred = yield_model.predict(X_yield)

    # ================================
    # RESULTS
    # ================================
    results = pd.DataFrame({
        "Crop": crop_name,
        "Yield": yield_pred
    })

    # normalize
    results["Yield (%)"] = (
        (results["Yield"] - results["Yield"].min()) /
        (results["Yield"].max() - results["Yield"].min() + 1e-6)
    ) * 100

    # ================================
    # RANKING
    # ================================
    ranking = results.groupby("Crop").mean(numeric_only=True).reset_index(inplace=False).drop(columns="Yield")
    ranking = ranking.sort_values("Yield (%)", ascending=False, ignore_index=True)
    # ================================
    # UI LAYOUT (SINGLE SCREEN)
    # ================================
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Best Crop", ranking.iloc[0]["Crop"])

    with col2:
        st.metric("Max Yield %", f"{ranking.iloc[0]['Yield (%)']:.2f}")

    with col3:
        st.metric("Samples", len(df))

    # ================================
    #st.subheader("📊 Results Table")
    #st.dataframe(results, use_container_width=True)

    st.subheader("🌾 Ranking")
    st.dataframe(ranking, width= 'stretch')

    # ================================
    st.subheader("📈 Visualization")
    fig, ax = plt.subplots()
    ax.bar(ranking["Crop"], ranking["Yield (%)"])
    plt.xticks(rotation=30)
    st.pyplot(fig)

    # ================================
    # DOWNLOAD
    # ================================
    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Results",
        csv,
        file_name=f"{farm_name}_results.csv"
    )

    st.success("Prediction completed")