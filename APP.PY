import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. LOAD DATASET
df = pd.read_csv("weather_data.csv")

# 2. EXPLORATORY DATA ANALYSIS
print("--- Data Preview ---")
print(df.head())

plt.figure(figsize=(10, 6))
# Updated to match your column name: 'temperature'
sns.histplot(df['temperature'], kde=True) 
plt.title("Temperature Distribution")
plt.show()

# 3. PREPROCESSING
df = df.dropna()

# Updated Features (X) and Target (y) to match your CSV columns
# Removed 'Summary' as it's not in your preview
X = df[['humidity', 'pressure', 'wind_speed']] 
y = df['temperature']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. TRAINING
model = LinearRegression()
model.fit(X_train, y_train)

# 5. EVALUATION
y_pred = model.predict(X_test)
print("\n--- Model Performance ---")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 6. SAVE MODEL
if not os.path.exists('model'):
    os.makedirs('model')

joblib.dump(model, "model/weather_model.pkl")
print("\nModel saved successfully in 'model/weather_model.pkl'")
