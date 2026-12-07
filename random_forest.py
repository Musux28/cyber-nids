######## https://www.geeksforgeeks.org/machine-learning/random-forest-algorithm-in-machine-learning/ #######

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings

from models.vars import Y, COLUMN_NAMES, CATEGORICAL_COLS

warnings.filterwarnings('ignore')


df = pd.read_csv("data//KDDTrain.txt", delimiter=',', header=None, names=COLUMN_NAMES)
df_test = pd.read_csv("data//KDDTest.txt", delimiter=',', header=None, names=COLUMN_NAMES)


df_clean = df.dropna(subset=[Y])

# Encode the target variable
df_clean[Y] = df_clean[Y].apply(lambda x: 0 if x == 'normal' else 1)

# Encode categorical features: protocol_type, service, flag
df_clean = pd.get_dummies(df_clean, columns=CATEGORICAL_COLS)
X_train_raw = df_clean.drop(columns=[Y])
y_train = df_clean[Y]

# Preprocess test set the same way
df_test_clean = df_test.dropna(subset=[Y])
df_test_clean[Y] = df_test_clean[Y].apply(lambda x: 0 if x == 'normal' else 1)
df_test_clean = pd.get_dummies(df_test_clean, columns=CATEGORICAL_COLS)

# Align columns in case test set has different dummy columns
df_test_clean = df_test_clean.reindex(columns=df_clean.columns, fill_value=0)

X_test_raw = df_test_clean.drop(columns=[Y])
y_test = df_test_clean[Y]

# scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

rf_classifier = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf_classifier.fit(X_train, y_train)

y_pred = rf_classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", classification_rep)

con_mat = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=con_mat, display_labels=["Normal", "Attack"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix: NSL-KDD Test Set")
plt.show()