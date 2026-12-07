import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import re
from models.vars import Y, COLUMN_NAMES, CATEGORICAL_COLS

"""
    Load and examine data
"""
# Load dataset
df = pd.read_csv("data//KDDTrain.txt", delimiter=',', header=None, names=COLUMN_NAMES)
df_test = pd.read_csv("data//KDDTest.txt", delimiter=',', header=None, names=COLUMN_NAMES)

DATA_COLS = COLUMN_NAMES.copy()
DATA_COLS.remove(Y)

"""
    Clean Test and Training Datasets
"""
# Clean training dataset - remove rows with missing values in target column
df_clean = df.dropna(subset=[Y])
# Encode the target variable: convert 'normal' to 0 and all other attack types to 1
df_clean[Y] = df_clean[Y].apply(lambda x: 0 if x == 'normal' else 1)
# Extract features and target variable for training
X_train_raw = df_clean.drop(columns=[Y])
y_train = df_clean[Y]

# Preprocess test set the same way as training set
df_test_clean = df_test.dropna(subset=[Y])
df_test_clean[Y] = df_test_clean[Y].apply(lambda x: 0 if x == 'normal' else 1)

# Extract features and target variable for testing
X_test_raw = df_test_clean.drop(columns=[Y])
y_test = df_test_clean[Y]


# Combine fields for processing
X_train_raw['text_sequence'] = X_train_raw[DATA_COLS].apply(lambda x: ' | '.join([f"{col}: {x[col]}" for col in DATA_COLS]), axis=1)
X_test_raw['text_sequence'] = X_test_raw[DATA_COLS].apply(lambda x: ' | '.join([f"{col}: {x[col]}" for col in DATA_COLS]), axis=1)




"""
    Model Parameters
"""

# maximum number of unique words to keep in vocabulary (5k - 10k)
MAX_VOCAB = 1000
# max length of tokens (128 - 256)
MAX_SEQUENCE_LEN = 128
# dimension of embedding vector of each token (32 - 64)
EMBED_DIM = 32
# Number of attention heads/cells (2 - 4)
NUM_HEADS = 2
# Hidden dimension size of feed-forward network in each transformer block (128)
FF_DIM = 128
# Number of stacked transformer encoder layers (1 - 2)
NUM_TRANSFORMER_BLOCKS = 2
# fraction of neurons randomly ignored during training, prevent overfitting
DROPOUT_RATE = 0.2
# number of samples processed before updating weights
BATCH_SIZE = 64
# max number of complete passes through training data
EPOCHS = 5

"""
    Text Vectorization
"""
text_vectorizer = layers.TextVectorization(
    max_tokens = MAX_VOCAB,
    output_sequence_length = MAX_SEQUENCE_LEN,
    standardize = 'lower_and_strip_punctuation'
)
text_vectorizer.adapt(X_train_raw['text_sequence'].values)
X = text_vectorizer(X_train_raw['text_sequence'].values).numpy()
y = y_train.values.astype(np.float32)

# # Option 1: use separate provided test data
# text_vectorizer.adapt(X_test_raw['text_sequence'].values)
# X_test = text_vectorizer(X_test_raw['text_sequence'].values).numpy()
# y_test = y_test.values.astype(np.float32)


# Option 2: Split the one training data set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 42, stratify = y
)


print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Train class distribution: {np.bincount(y_train.astype(int))}")
print(f"Test class distribution: {np.bincount(y_test.astype(int))}")


"""
    Class Imbalance
"""
# Class weights help the model pay more attention to the minority class
counts = np.bincount(y_train.astype(int))
class_weight = {
    0: len(y_train) / (2 * counts[0]),
    1: len(y_train) / (2 * counts[1]),
}
print(f"Class weights: {class_weight}")


"""
    Build the transformer
"""
class PositionalEmbedding(layers.Layer):
    """Token embedding + learned position embedding, with masking."""
    def __init__(self, seq_len, vocab_size, embed_dim, **kw):
        super().__init__(**kw)
        self.tok = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.pos = layers.Embedding(seq_len, embed_dim)


    def call(self, x):
        positions = tf.range(tf.shape(x)[-1])
        return self.tok(x) + self.pos(positions)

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


def build_model():
    inp = layers.Input(shape=(MAX_SEQUENCE_LEN,))
    x = PositionalEmbedding(MAX_SEQUENCE_LEN, MAX_VOCAB, EMBED_DIM)(inp)
    for _ in range(NUM_TRANSFORMER_BLOCKS):
        x = transformer_block(x, EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT_RATE)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(32, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    return Model(inp, out)

model = build_model()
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
# model.summary()

"""
    Train the model
"""
cbs = [
    callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1),
]
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=cbs,
    class_weight=class_weight,
    verbose=1,
)

final_loss = history.history["loss"][-1]
final_val  = history.history["val_loss"][-1]

print(f"Final train loss: {final_loss:.6f}")
print(f"val loss: {final_val:.6f}")


# Plot training history
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(history.history['loss'], label='Training Loss', color='#2196F3', linewidth=2)
ax.plot(history.history['val_loss'], label='Validation Loss', color='#FF7043', linewidth=2)
ax.set_title('Transformer Training Loss (MSE)', fontsize=13, fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (MSE)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
# plt.show()

"""
    Evaluate model's performance on test data
"""
# get predictions, and use 0.5 as threshold for classification
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Anomaly'])
disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix: Cyberattack Detection Transformer')
plt.show()

# classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))


