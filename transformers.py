import tensorflow as tf 
from tensorflow.keras import layers, Model, callbacks 
import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay 
import matplotlib.pyplot as plt 
from sklearn.preprocessing import StandardScaler
import seaborn as sns 
import re
from models.vars import COLUMN_NAMES, CATEGORICAL_COLS, COLUMNS, TARGET_COL_INDX


 
EMBED_DIM = 64 
 
NUM_HEADS = 4 
 
FF_DIM = 64 # Hidden dimension size in the feed-forward network  

NUM_TRANSFORMER_BLOCKS = 2 # Number of stacked transformer encoder layers. More layers = more capacity but slower training. (try 1–2) 

DROPOUT_RATE = 0.3 # Fraction of neurons randomly set to zero during training to prevent overfitting  

BATCH_SIZE = 256 # Number of email samples processed before updating model weights. 

EPOCHS = 15 # Maximum number of complete passes through the  training data.


################### Load and preprocess the dataset ###################

# Load the dataset
df = pd.read_csv("data//KDDTrain.txt", delimiter=',', header=None, names=COLUMN_NAMES)
df = df.dropna()

# Encode the target variable
df[TARGET_COL_INDX] = df[TARGET_COL_INDX].apply(lambda x: 0 if x == 'normal' else 1)

# Encode categorical features: protocol_type, service, flag
df_clean = pd.get_dummies(df, columns=CATEGORICAL_COLS)

X_train_raw = df_clean.drop(columns=[TARGET_COL_INDX])
y_train     = df_clean[TARGET_COL_INDX].values.astype(np.float32)

# Load and preprocess test set
df_test = pd.read_csv("data//KDDTest.txt", delimiter=',', header=None, names=COLUMN_NAMES)
df_test = df_test.dropna()
df_test[TARGET_COL_INDX] = df_test[TARGET_COL_INDX].apply(lambda x: 0 if x == 'normal' else 1)
df_test_clean = pd.get_dummies(df_test, columns=CATEGORICAL_COLS)
df_test_clean = df_test_clean.reindex(columns=df_clean.columns, fill_value=0)

X_test_raw = df_test_clean.drop(columns=[TARGET_COL_INDX])
y_test     = df_test_clean[TARGET_COL_INDX].values.astype(np.float32)

################### Isolation Forest outlier scoring ###################
# Fit only on training data — gives each connection a "strangeness" score.
# More negative = more anomalous. Appended as an extra feature so the
# https://medium.com/data-has-better-idea/ai-based-anomaly-detection-integrating-autoencoders-and-isolation-forests-d1cc5314e486
from sklearn.ensemble import IsolationForest

iso = IsolationForest(n_estimators=150, contamination=0.5, random_state=42)
iso.fit(X_train_raw)

X_train_raw = X_train_raw.copy()
X_test_raw  = X_test_raw.copy()
X_train_raw['iso_score'] = iso.score_samples(X_train_raw)
X_test_raw['iso_score']  = iso.score_samples(X_test_raw)
# iso_score is scaled alongside all other features in the StandardScaler step below
########################################################################


# Scale features — fit only on train to avoid data leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

print(f"Training samples : {X_train.shape[0]}")
print(f"Test samples     : {X_test.shape[0]}")
print(f"Features         : {X_train.shape[1]}")
print(f"\nValue Counts:\n{pd.Series(y_train).value_counts()}")




 
# Inspect the dataset
print(f"Dataset shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nLabel distribution:")
print(df[TARGET_COL_INDX].value_counts())
print(f"\nLabel percentages:")
print(df[TARGET_COL_INDX].value_counts(normalize=True).map(lambda x: f"{x:.2%}"))
print(f"\nNumerical feature stats:")
print(X_train_raw.describe())

################################################################

###################### Reshape for transformer input ######################


# Reshape for transformer input: (samples, features) → (samples, features, 1)
# Reshape tells the transformer to treat each feature as a "token" in a sequence, allowing it to learn relationships between features.
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test  = X_test.reshape(X_test.shape[0],  X_test.shape[1],  1)


 
print(f"Training samples: {len(X_train)}") 
print(f"Testing samples:  {len(X_test)}") 
print(f"Train class distribution: {np.bincount(y_train.astype(int))}") 
print(f"Test  class distribution: {np.bincount(y_test.astype(int))}")



################### Handle class imbalance  ###################################
# Class weights help the model pay more attention to the minority class 
counts = np.bincount(y_train.astype(int)) 
class_weight = { 
    0: len(y_train) / (2 * counts[0]), 
    1: len(y_train) / (2 * counts[1]), 
} 
print(f"Class weights: {class_weight}")


################### Build the Transformer-based model ###################

class PositionalEmbedding(layers.Layer): 
    """Token embedding + learned position embedding, with 
masking."""
    def __init__(self, seq_len, embed_dim, **kw):
        super().__init__(**kw) 
        self.proj = layers.Dense(embed_dim) ##note: we project the feature values to the embedding dimension using a Dense layer
        self.pos = layers.Embedding(seq_len, embed_dim) 
 
    def call(self, x):
        positions = tf.range(tf.shape(x)[1])
        return self.proj(x) + self.pos(positions)
 
 
def transformer_block(x, embed_dim, num_heads, ff_dim, dropout): 
    # Self-attention + residual connection + layer norm 
    a = layers.MultiHeadAttention( 
        num_heads=num_heads, 
        key_dim=embed_dim // num_heads, 
        dropout=dropout, 
    )(x, x) 
    a = layers.Dropout(dropout)(a) 
    x = layers.LayerNormalization(epsilon=1e-6)(x + a) 
 
    # Feed-forward network + residual connection + layer norm 
    f = layers.Dense(ff_dim, activation='relu')(x) 
    f = layers.Dense(embed_dim)(f) 
    f = layers.Dropout(dropout)(f) 
    return layers.LayerNormalization(epsilon=1e-6)(x + f) 
 
 
def build_model(n_features):
    inp = layers.Input(shape=(n_features, 1))
    x = PositionalEmbedding(n_features, EMBED_DIM)(inp)
 
    for _ in range(NUM_TRANSFORMER_BLOCKS): 
        x = transformer_block(x, EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT_RATE) 
 
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(DROPOUT_RATE)(x) 
    x = layers.Dense(64, activation='relu')(x) 
    out = layers.Dense(1, activation='sigmoid')(x) 
 
    return Model(inp, out)

model = build_model(X_train.shape[1])

model.compile( 
    optimizer=tf.keras.optimizers.Adam(1e-3), 
    loss='binary_crossentropy', 
    metrics=[ 
        'accuracy', 
        tf.keras.metrics.Precision(name='precision'), 
        tf.keras.metrics.Recall(name='recall'), 
        tf.keras.metrics.AUC(name='auc'), 
    ], 
) 
model.summary()




################### Train the model ###################


cbs = [ 
    callbacks.EarlyStopping(monitor='val_loss', patience=3, 
                            restore_best_weights=True, verbose=1), 
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, 
                                patience=2, min_lr=1e-6, verbose=1), 
] 
 
history = model.fit( 
    X_train, y_train, 
    validation_split=0.1, 
    batch_size=BATCH_SIZE, 
    epochs=EPOCHS, 
    callbacks=cbs, 
    class_weight=class_weight, 
    verbose=1,
)

# Plot training history
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(history.history['loss'], label='Training Loss', color='#2196F3', linewidth=2)
ax.plot(history.history['val_loss'], label='Validation Loss', color='#FF7043', linewidth=2)
ax.set_title('Binary Crossentropy Loss', fontsize=13, fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (Binary Crossentropy)')
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()

print(f"\nFinal Training Loss:   {history.history['loss'][-1]:.6f}")
print(f"Final Validation Loss: {history.history['val_loss'][-1]:.6f}")

################### Evaluate the model  ###################

# Evaluate on the unseen test set and print confusion matrix
print("\n\nEvaluating on the test set")
test_loss, test_acc, test_pre, test_rec, test_auc = model.evaluate(X_test, y_test)


print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# reduced threshold to 0.35 to increase recall for spam. 
# Low false negative rate is crucial in spam detection, even if it means more false positives (ham misclassified as spam).
y_pred = (model.predict(X_test) > 0.3).astype(int).flatten() 


##############################################################################

##############################################################################
con_mat = tf.math.confusion_matrix(y_test, y_pred, num_classes=2)
disp = ConfusionMatrixDisplay(confusion_matrix=con_mat.numpy(), display_labels=["Normal", "Anomaly"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix: Transformer Model on KDDTest")
plt.show()



