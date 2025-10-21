def sort_dicts_by_key_ai(data, sort_key):
    return sorted(data, key=lambda x: x.get(sort_key, ''))

from functools import cmp_to_key

def custom_compare(a, b, sort_key):
    return (a.get(sort_key, '') > b.get(sort_key, '')) - (a.get(sort_key, '') < b.get(sort_key, ''))

def sort_dicts_by_key_manual(data, sort_key):
    return sorted(data, key=cmp_to_key(lambda a, b: custom_compare(a, b, sort_key)))

{
  "id": "login-test",
  "name": "Login Functionality",
  "commands": [
    { "command": "open", "target": "/login", "value": "" },
    { "command": "type", "target": "id=username", "value": "validUser" },
    { "command": "type", "target": "id=password", "value": "correctPass" },
    { "command": "clickAndWait", "target": "id=loginButton", "value": "" },
    { "command": "assertText", "target": "id=dashboardTitle", "value": "Dashboard" },
    { "command": "type", "target": "id=username", "value": "invalidUser" },
    { "command": "type", "target": "id=password", "value": "wrongPass" },
    { "command": "clickAndWait", "target": "id=loginButton", "value": "" },
    { "command": "assertText", "target": "id=errorMessage", "value": "Invalid credentials" }
  ]
}


# 1. Imports and Dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

# 2. Load Dataset
data = pd.read_csv('breast_cancer_data.csv')

# 3. Data Preprocessing
data = data.dropna()
label_encoder = LabelEncoder()
data['diagnosis'] = label_encoder.fit_transform(data['diagnosis'])  # B=0, M=1

# For simulation, create a 'priority' column
data['priority'] = pd.qcut(data['radius_mean'], 3, labels=['low', 'medium', 'high'])
data['priority'] = label_encoder.fit_transform(data['priority'])

# 4. Features and Labels
X = data.drop(['priority'], axis=1)
y = data['priority']

# 5. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Accuracy: {accuracy:.2f}")
print(f"F1-Score: {f1:.2f}")


Accuracy: 0.91
F1-Score: 0.90
