import joblib
from sklearn.linear_model import LinearRegression
import numpy as np

# 1. Data giả (Kinh nghiệm -> Lương)
X = np.array([[1], [2], [3], [4], [5], [6], [8], [10]]) # Năm
y = np.array([500, 800, 1200, 1600, 2000, 2500, 3500, 5000]) # Đô la

# 2. Train model
model = LinearRegression()
model.fit(X, y)

# 3. Lưu model (Artifact)
joblib.dump(model, 'salary_model.pkl')
print("✅ Model trained and saved as salary_model.pkl")