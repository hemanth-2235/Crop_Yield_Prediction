import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the dataset
file_path = 'crop_yield.csv'
df = pd.read_csv(file_path)

# 2. Convert boolean-like columns to numeric values
# The dataset uses True/False strings for fertilizer and irrigation values.
df['Fertilizer_Used'] = df['Fertilizer_Used'].astype(str).map({'True': 1, 'False': 0, 'true': 1, 'false': 0}).astype(int)
df['Irrigation_Used'] = df['Irrigation_Used'].astype(str).map({'True': 1, 'False': 0, 'true': 1, 'false': 0}).astype(int)

# 3. Select features and target
feature_columns = [
    'Region',
    'Soil_Type',
    'Crop',
    'Rainfall_mm',
    'Temperature_Celsius',
    'Fertilizer_Used',
    'Irrigation_Used',
    'Weather_Condition',
    'Days_to_Harvest'
]

X = df[feature_columns].copy()
y = df['Yield_tons_per_hectare']

# 4. Encode categorical features for the decision tree
categorical_columns = ['Region', 'Soil_Type', 'Crop', 'Weather_Condition']
encoder = OrdinalEncoder()
X.loc[:, categorical_columns] = encoder.fit_transform(X[categorical_columns])

# 5. Create training and validation sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 6. Train the Decision Tree regression model
model = DecisionTreeRegressor(random_state=42, max_depth=10)
model.fit(X_train, y_train)

# 7. Predict yield on test data
y_pred = model.predict(X_test)

# 8. Evaluate the model using common regression metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print('Decision Tree Regression evaluation')
print('----------------------------------')
print(f'MAE: {mae:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'R2: {r2:.4f}')

# 9. Compare average actual and predicted yield by crop
predictions = X_test.copy()
predictions['Actual_Yield'] = y_test.values
predictions['Predicted_Yield'] = y_pred

# Convert encoded crop values back to their original names
crop_index = categorical_columns.index('Crop')
crop_names = encoder.categories_[crop_index]
predictions['Crop'] = predictions['Crop'].astype(float).round(0).astype(int).map(lambda idx: crop_names[idx])

crop_summary = predictions.groupby('Crop').agg(
    average_actual_yield=('Actual_Yield', 'mean'),
    average_predicted_yield=('Predicted_Yield', 'mean'),
    count=('Actual_Yield', 'count')
).reset_index()

print('\nYield prediction summary by crop')
print(crop_summary.sort_values('Crop').to_string(index=False))

# 10. Example: predict yield for one new sample row
example = pd.DataFrame([
    {
        'Region': 'South',
        'Soil_Type': 'Loam',
        'Crop': 'Rice',
        'Rainfall_mm': 1000.0,
        'Temperature_Celsius': 26.0,
        'Fertilizer_Used': 1,
        'Irrigation_Used': 1,
        'Weather_Condition': 'Rainy',
        'Days_to_Harvest': 120
    }
])
example_encoded = example.copy()
example_encoded[categorical_columns] = encoder.transform(example_encoded[categorical_columns])
example_prediction = model.predict(example_encoded)

print('\nExample prediction for a new sample:')
print(example.to_string(index=False))
print(f'Predicted yield: {example_prediction[0]:.4f} tons per hectare')
