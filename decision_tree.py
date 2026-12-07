######## Decision Tree Classifier for NSL-KDD Network Intrusion Detection #######

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings

from models.vars import Y, COLUMN_NAMES, CATEGORICAL_COLS

warnings.filterwarnings('ignore')


# Load the training and test datasets
df = pd.read_csv("data//KDDTrain.txt", delimiter=',', header=None, names=COLUMN_NAMES)
df_test = pd.read_csv("data//KDDTest.txt", delimiter=',', header=None, names=COLUMN_NAMES)


# Clean training dataset - remove rows with missing values in target column
df_clean = df.dropna(subset=[Y])

# Encode the target variable: convert 'normal' to 0 and all other attack types to 1
df_clean[Y] = df_clean[Y].apply(lambda x: 0 if x == 'normal' else 1)

# Encode categorical features using one-hot encoding: protocol_type, service, flag
df_clean = pd.get_dummies(df_clean, columns=CATEGORICAL_COLS)

# Extract features and target variable for training
X_train_raw = df_clean.drop(columns=[Y])
y_train = df_clean[Y]

# Preprocess test set the same way as training set
df_test_clean = df_test.dropna(subset=[Y])
df_test_clean[Y] = df_test_clean[Y].apply(lambda x: 0 if x == 'normal' else 1)
df_test_clean = pd.get_dummies(df_test_clean, columns=CATEGORICAL_COLS)

# Align columns in test set to match training set (in case some dummy columns are missing)
df_test_clean = df_test_clean.reindex(columns=df_clean.columns, fill_value=0)


# Extract features and target variable for testing
X_test_raw = df_test_clean.drop(columns=[Y])
y_test = df_test_clean[Y]

print(f"Training samples : {X_train_raw.shape[0]}")
print(f"Test samples     : {X_test_raw.shape[0]}")
print(f"Features         : {X_train_raw.shape[1]}")
print(f"\nValue Counts:\n{y_train.value_counts()}")

# Scale features using StandardScaler for consistency
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# Create and train the Decision Tree classifier
# max_depth limits tree depth to prevent overfitting
# min_samples_split ensures nodes have sufficient samples before splitting
dt_classifier = DecisionTreeClassifier(max_depth=20, class_weight='balanced', min_samples_split=10, random_state=42)
dt_classifier.fit(X_train, y_train)

# Make predictions on the test set
y_pred = dt_classifier.predict(X_test)

# Calculate accuracy and generate classification report
accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", classification_rep)

# Generate and display confusion matrix
con_mat = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=con_mat, display_labels=["Normal", "Attack"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix: NSL-KDD Test Set (Decision Tree)")
plt.show()
