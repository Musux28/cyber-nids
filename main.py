import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from models.vars import COLUMN_NAMES, CATEGORICAL_COLS, COLUMNS, TARGET_COL_INDX

BATCH_SIZE = 32
EPOCHS = 25


# Load the dataset
df = pd.read_csv("data//KDDTrain.txt", delimiter=',', header=None, names=COLUMN_NAMES)

## Preprocessing the data

df = df.dropna()

# Encode the target variable
df[TARGET_COL_INDX] = df[TARGET_COL_INDX].apply(lambda x: 0 if x == 'normal' else 1)

df = df[COLUMNS + [TARGET_COL_INDX]]
# Encode categorical features: protocol_type, service, flag
df_clean = pd.get_dummies(df, columns=CATEGORICAL_COLS)

# Extract features
X_train_raw = df_clean.drop(columns=[TARGET_COL_INDX])

y_train = df_clean[TARGET_COL_INDX]

# Load and preprocess test set
df_test = pd.read_csv("data//KDDTest.txt", delimiter=',', header=None, names=COLUMN_NAMES)
df_test = df_test.dropna()
df_test[TARGET_COL_INDX] = df_test[TARGET_COL_INDX].apply(lambda x: 0 if x == 'normal' else 1)
df_test_clean = pd.get_dummies(df_test, columns=CATEGORICAL_COLS)
df_test_clean = df_test_clean.reindex(columns=df_clean.columns, fill_value=0)

X_test_raw = df_test_clean.drop(columns=[TARGET_COL_INDX])
y_test = df_test_clean[TARGET_COL_INDX]

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"Training samples : {X_train.shape[0]}")
print(f"Test samples     : {X_test.shape[0]}")
print(f"Features         : {X_train.shape[1]}")
print(f"\nValue Counts:\n{y_train.value_counts()}")

# Initialize the model
model = models.Sequential([ layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)), 
                           layers.Dropout(0.3),
                           layers.Dense(256, activation='relu'), 
                           layers.Dropout(0.3), # Dropout layer to prevent overfitting
                           layers.Dense(512, activation='relu'), 
                           layers.Dropout(0.3),
                           layers.Dense(128, activation='relu'), 
                           layers.Dropout(0.3), # Dropout layer to prevent overfitting
                           layers.Dense(64, activation='relu'),
                           layers.Dense(1, activation='sigmoid'),], name="Intrusion_Detection_NN")
# Compile the model
model.compile(optimizer='adam', # A popular version of Mini-Batch Gradient Descent
              loss='binary_crossentropy', # Loss function for binary classification
              metrics=['accuracy'])

model.summary()

########################## Train the model #############################

# Train the model

#model.fit command starts the iterative process of forward pass, loss calculation, backprogragation, and weight updates
early_stopping = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

history = model.fit(X_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_split=0.2, # Uses 20% of train data to check for overfitting
                    callbacks=[early_stopping],
                    verbose=1)

# Evaluate on the unseen test set and print confusion matrix
print("\n\nEvaluating on the test set")
test_loss, test_acc = model.evaluate(X_test, y_test)


print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

## Confusion matrix
# NN outputs probabilities from 0 to 1 because of the sigmoid func, so we need to threshold them to get class predictions 
y_pred = (model.predict(X_test) >= 0.5).astype(int)

con_mat = tf.math.confusion_matrix(y_test, y_pred, num_classes=2)
disp = ConfusionMatrixDisplay(confusion_matrix=con_mat.numpy(), display_labels=["Normal", "Attack"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix: NSL-KDD Test Set") 
plt.show()
