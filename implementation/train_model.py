import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout

# 1. Path Configuration based on project structure
DATA_DIR = os.path.join('..', 'data')
DATA_PATH = os.path.join(DATA_DIR, 'imdb_reviews.csv')
MODEL_DIR = os.path.join('..', 'models')

# Fallback paths if running the script directly from the root folder instead of inside /implementation
if not os.path.exists(os.path.join('..', 'implementation')):
    DATA_DIR = os.path.join('data')
    DATA_PATH = os.path.join(DATA_DIR, 'imdb_reviews.csv')
    MODEL_DIR = os.path.join('models')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 2. Automatically Download/Load the Dataset
if not os.path.exists(DATA_PATH):
    print("Dataset not found locally. Downloading IMDB Sentiment Dataset...")
    url = "https://raw.githubusercontent.com/Ankit152/IMDB-sentiment-analysis/master/IMDB-Dataset.csv"
    try:
        df = pd.read_csv(url)
        df.columns = ['review', 'sentiment']
        df.to_csv(DATA_PATH, index=False)
        print(f"Dataset successfully saved to: {DATA_PATH}")
    except Exception as e:
        raise Exception(f"Failed to download the dataset automatically: {e}")
else:
    print(f"Dataset found locally at: {DATA_PATH}")
    # Force engine='python' to prevent PyArrow backend issues
    df = pd.read_csv(DATA_PATH, engine='python')

# Drop any accidental missing values to avoid data parsing corruption
df = df.dropna().reset_index(drop=True)

# Take a subset (e.g., 5000 rows) to keep training fast and lightweight for standard deployment
df = df.sample(n=5000, random_state=42).reset_index(drop=True)

# 3. Text Preprocessing & Label Encoding
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# Drop any rows that failed to map correctly
df = df.dropna().reset_index(drop=True)

# FOOLPROOF FIX: Extract data using standard values approach and explicit list comprehension
X = [str(review) for review in df['review'].values]
y = [int(val) for val in df['sentiment'].values]

# Split into training and testing sets seamlessly
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Tokenization & Sequence Padding
MAX_WORDS = 10000  # Only consider the top 10k most frequent words
MAX_LEN = 150      # Cut off reviews after 150 words

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

# Transform text strings to sequences of integers
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# Pad sequences so they all have the exact same length
X_train_padded = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding='post', truncating='post')
X_test_padded = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding='post', truncating='post')

# Convert target labels explicitly to native numpy structures for TensorFlow compatibility
y_train = np.array(y_train, dtype=np.int32)
y_test = np.array(y_test, dtype=np.int32)

# Save the tokenizer vocabulary to the models directory
tokenizer_path = os.path.join(MODEL_DIR, 'tokenizer.pkl')
with open(tokenizer_path, 'wb') as f:
    pickle.dump(tokenizer, f)
print(f"Tokenizer saved successfully to {tokenizer_path}")

# 5. Build the Recurrent Neural Network (RNN)
model = Sequential([
    Embedding(input_dim=MAX_WORDS, output_dim=32, input_length=MAX_LEN),
    SimpleRNN(units=32, dropout=0.2, recurrent_dropout=0.2),
    Dense(units=1, activation='sigmoid')
])

# Compile the RNN
model.compile(optimizer='rmsprop', 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

# 6. Train the Model
print("\nTraining the Recurrent Neural Network...")
model.fit(X_train_padded, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=1)

# Evaluate model performance
loss, accuracy = model.evaluate(X_test_padded, y_test, verbose=0)
print(f"\nModel Training Complete.")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# 7. Save the Finished RNN Model
model_path = os.path.join(MODEL_DIR, 'rnn_model.h5')
model.save(model_path)
print(f"RNN model saved successfully to {model_path}")