import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load the Wine Dataset
data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['cultivar'] = data.target

# 2. Feature Selection
# We are selecting 6 features as requested.
# You can change these, but ensure the App inputs match these exactly.
selected_features = [
    'alcohol',
    'flavanoids',
    'color_intensity',
    'hue',
    'proline',
    'magnesium'
]

X = df[selected_features]
y = df['cultivar']

# 3. Data Preprocessing
# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling (Mandatory)
# We fit the scaler on the training data and transform both train and test data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Model Training
# Using Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Model Evaluation
y_pred = model.predict(X_test_scaled)

print("--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 6. Save the Model and Scaler
# We need to save the scaler too, to scale user inputs in the web app
joblib.dump(model, 'model/wine_model.joblib')
joblib.dump(scaler, 'model/wine_scaler.joblib')

print("\nSuccess: Model and Scaler have been saved to disk.")