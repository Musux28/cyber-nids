import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler, LabelEncoder
from models.vars import Y, COLUMN_NAMES, CATEGORICAL_COLS, TARGET_COL_INDX, TARGET_CLASSES

BATCH_SIZE = 32
EPOCHS = 25

# load the dataset
df = pd.read_csv("data//KDDTrain+.txt", delimiter=',', header=None, names=COLUMN_NAMES)

print(df['class'].value_counts())

## Preprocessing the data

df = df.dropna()  # Drop rows with missing values
df = df.drop(columns=['difficulty'])  # Not a feature

# Map specific attack names to 5 categories
attack_map = {
    'normal': 'normal',
    # DoS
    'back': 'dos', 'land': 'dos', 'neptune': 'dos', 'pod': 'dos',
    'smurf': 'dos', 'teardrop': 'dos', 'mailbomb': 'dos', 'apache2': 'dos',
    'processtable': 'dos', 'udpstorm': 'dos',
    # Probe
    'ipsweep': 'probe', 'nmap': 'probe', 'portsweep': 'probe', 'satan': 'probe',
    'mscan': 'probe', 'saint': 'probe',
    # R2L
    'ftp_write': 'r2l', 'guess_passwd': 'r2l', 'imap': 'r2l', 'multihop': 'r2l',
    'phf': 'r2l', 'spy': 'r2l', 'warezclient': 'r2l', 'warezmaster': 'r2l',
    'sendmail': 'r2l', 'named': 'r2l', 'snmpattack': 'r2l', 'snmpgetattack': 'r2l', 'snmpguess': 'r2l',
    'worm': 'r2l', 'xlock': 'r2l', 'xsnoop': 'r2l', 'httptunnel': 'r2l',
    # U2R
    'buffer_overflow': 'u2r', 'loadmodule': 'u2r', 'perl': 'u2r', 'rootkit': 'u2r',
    'sqlattack': 'u2r', 'xterm': 'u2r', 'ps': 'u2r',
}
df[TARGET_COL_INDX] = df[TARGET_COL_INDX].map(attack_map).fillna('unknown')

# Encode the target variable
le = LabelEncoder()
df[TARGET_COL_INDX] = le.fit_transform(df[TARGET_COL_INDX])
num_classes = len(le.classes_)

# Encode categorical features: protocol_type, service, flag
df_clean = pd.get_dummies(df, columns=CATEGORICAL_COLS)


# Extract features for clustering
X = df_clean.drop(columns=[TARGET_COL_INDX])  # All columns except the class label
Y = df_clean[Y]


# Train/test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"Training samples : {X_train.shape[0]}")
print(f"Test samples     : {X_test.shape[0]}")
print(f"Features         : {X_train.shape[1]}")
print(f"\nValue Counts:\n{Y.value_counts()}")


# Initialize the model
model = models.Sequential([ layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)), 
                           layers.Dense(128, activation='relu'), 
                           layers.Dropout(0.25), # Dropout layer to prevent overfitting
                           layers.Dense(64, activation='relu'), 
                           layers.Dropout(0.25), # Dropout layer to prevent overfitting
                           layers.Dense(32, activation='relu'),
                           layers.Dense(num_classes, activation='softmax'),])
# Compile the model
model.compile(optimizer='adam', # A popular version of Mini-Batch Gradient Descent
              loss='sparse_categorical_crossentropy', # Loss function for multi-class classification
              metrics=['accuracy'])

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
# Softmax outputs a probability per class, take the argmax to get the predicted class
y_pred = np.argmax(model.predict(X_test), axis=1)

con_mat = tf.math.confusion_matrix(y_test, y_pred, num_classes=num_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=con_mat.numpy(), display_labels=le.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix: NSL-KDD Attack Categories")
plt.show()
