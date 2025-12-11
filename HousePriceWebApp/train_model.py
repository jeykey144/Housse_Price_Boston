import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import joblib

# Đọc dữ liệu gốc
df = pd.read_csv("HousingData.csv")

# Thêm tọa độ lat/lon giả lập (Boston area)
np.random.seed(42)
df["lat"] = np.random.uniform(42.30, 42.40, len(df))
df["lon"] = np.random.uniform(-71.14, -71.00, len(df))

# Chuẩn bị dữ liệu
X = df.drop(columns="MEDV")
y = df["MEDV"]

# Lưu lại thứ tự tên cột để sử dụng trong app
feature_names = X.columns.tolist()
joblib.dump(feature_names, "feature_names.pkl")

# Xử lý missing
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

# Huấn luyện mô hình
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Lưu mô hình và imputer
joblib.dump(model, "house_price_rf_model.pkl")
joblib.dump(imputer, "imputer.pkl")

print("✅ Đã huấn luyện và lưu mô hình.")
