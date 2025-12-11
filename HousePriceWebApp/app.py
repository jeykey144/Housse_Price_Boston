import streamlit as st
import folium
from streamlit_folium import st_folium
import joblib
import pandas as pd

# Load mô hình, imputer và danh sách tên cột
model = joblib.load("house_price_rf_model.pkl")
imputer = joblib.load("imputer.pkl")
feature_names = joblib.load("feature_names.pkl")  

st.set_page_config(page_title="Dự đoán giá nhà Boston", layout="centered")
st.title("🏠 Dự đoán giá nhà tại Boston")

st.write("👉 Click vào bản đồ bên dưới để chọn vị trí. Hệ thống sẽ dự đoán giá nhà tại đó.")

# Hiển thị bản đồ Boston
m = folium.Map(location=[42.3601, -71.0589], zoom_start=13, min_zoom=12, max_bounds=True)
m.fit_bounds([[42.30, -71.14], [42.40, -71.00]])
m.add_child(folium.LatLngPopup())

map_data = st_folium(m, height=500, width=700)

# Khi người dùng click
if map_data and map_data["last_clicked"]:
    lat = map_data["last_clicked"]["lat"]
    lon = map_data["last_clicked"]["lng"]
    st.success(f"📍 Vị trí bạn chọn: ({lat:.5f}, {lon:.5f})")

    # Dữ liệu đầu vào
    input_data = {
        "CRIM": 0.1,
        "ZN": 0.0,
        "INDUS": 8.0,
        "CHAS": 0,
        "NOX": 0.5,
        "RM": 6.0,
        "AGE": 65.0,
        "DIS": 4.0,
        "RAD": 4,
        "TAX": 300,
        "PTRATIO": 18.0,
        "B": 390.0,
        "LSTAT": 12.0,
        "lat": lat,
        "lon": lon
    }

    # Chuyển thành DataFrame và sắp xếp đúng thứ tự cột
    df_input = pd.DataFrame([input_data])
    df_input = df_input[feature_names]  

    # Dự đoán
    df_imputed = imputer.transform(df_input)
    predicted_price = model.predict(df_imputed)[0]

    st.subheader(f"💰 Giá nhà dự đoán: **{predicted_price:.2f} nghìn USD**")
