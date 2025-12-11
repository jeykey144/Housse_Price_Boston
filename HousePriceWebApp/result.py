import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# =========================
# 1️⃣ Load dữ liệu & model
# =========================
print("🚀 Đang load dữ liệu và model...")

# Load data
df = pd.read_csv("HousingData.csv")

# Thêm lại lat/lon giả lập để khớp với dữ liệu đã train
np.random.seed(42)
df["lat"] = np.random.uniform(42.30, 42.40, len(df))
df["lon"] = np.random.uniform(-71.14, -71.00, len(df))

# Load model, imputer, feature_names
model = joblib.load("house_price_rf_model.pkl")
imputer = joblib.load("imputer.pkl")
feature_names = joblib.load("feature_names.pkl")

# =========================
# 2️⃣ Chuẩn bị dữ liệu test
# =========================
X = df.drop(columns="MEDV")
y = df["MEDV"]

# Impute missing values
X_imputed = imputer.transform(X)

# Giữ nguyên test split giống lúc train
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

# =========================
# 3️⃣ Dự đoán & Đánh giá
# =========================
print("🔍 Đang đánh giá model...")

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"📊 MAE: {mae:.2f}")
print(f"📊 RMSE: {rmse:.2f}")
print(f"📊 R² Score: {r2:.2f}")

# =========================
# 4️⃣ Vẽ Feature Importance
# =========================
print("📈 Đang vẽ biểu đồ Feature Importance...")

importances = model.feature_importances_
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
importance_df = importance_df.sort_values(by="Importance", ascending=True)  # Để vẽ barh đẹp hơn

plt.figure(figsize=(10, 6))
plt.barh(importance_df["Feature"], importance_df["Importance"], color="skyblue")
plt.xlabel("Feature Importance")
plt.title("Feature Importance (Random Forest Regressor)")
plt.tight_layout()
plt.show()

print("✅ Xong!")
