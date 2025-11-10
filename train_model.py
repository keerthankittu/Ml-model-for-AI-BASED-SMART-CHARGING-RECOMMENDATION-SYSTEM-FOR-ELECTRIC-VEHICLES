import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import matplotlib.pyplot as plt


# -----------------------------
# 1. Load your dataset
# -----------------------------
# Change filename as needed
df = pd.read_csv("C:/Users/Downloads/dataset.csv")

# -----------------------------
# 2. Inspect columns
# -----------------------------
print("Columns:", df.columns.tolist())

# Assuming dataset contains SoC + sensor/time fields:
# Example expected columns: ['time', 'soc', 'speed', 'elevation', 'temperature']

# Drop missing rows
df = df.dropna()

# Feature columns (X) and Target (Y)
target = "soc"
features = [col for col in df.columns if col != target]

X = df[features]
y = df[target]

# -----------------------------
# 3. Train/Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Train Random Forest Model
# -----------------------------
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# 5. Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"R² Score: {r2:.3f}")

# -----------------------------
# 6. Save Model
# -----------------------------
joblib.dump(model, "ev_soc_model.joblib")
print("✅ Model saved as ev_soc_model.joblib")

# -----------------------------
# 7. Feature Importance (Plot)
# -----------------------------
importances = model.feature_importances_
feature_imp = pd.DataFrame({'Feature': features, 'Importance': importances})
feature_imp = feature_imp.sort_values(by='Importance', ascending=False)

print("\nFeature Importance:\n", feature_imp)

plt.figure(figsize=(8,4))
plt.bar(feature_imp['Feature'], feature_imp['Importance'])
plt.xticks(rotation=45)
plt.title("Feature Importance in SoC Prediction")
plt.show()
