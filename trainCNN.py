import numpy as np
import pandas as pd
import keras
from keras import layers


# Configuration
MAX_WORDS = 3
EMBEDDING_DIM = 50
EPOCHS = 200
BATCH_SIZE = 16
GLOVE_PATH = 'glove.6B.50d.txt'
DATA_PATH = 'attacks_training_data.csv'
MODEL_PATH = 'attack_cnn_model.keras'


# Load GloVe embeddings
def load_glove_embedding(path):
    embeddings = {}
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings[word] = vector
            if i % 100000 == 0 and i > 0:
                print(f"  {i} words loaded...")
    print(f"Done. {len(embeddings)} words loaded.")
    return embeddings


def encode_attack(name, glove):
    phrase = name.lower().split()[:MAX_WORDS]
    input_matrix = np.zeros((MAX_WORDS, EMBEDDING_DIM))
    for i, word in enumerate(phrase):
        if word in glove:
            input_matrix[i] = glove[word]
        else:
            raise ValueError(f"'{word}' is not a recognised word")
    return input_matrix

def build_model():
    model = keras.Sequential([
        keras.Input(shape=(MAX_WORDS, EMBEDDING_DIM)),
        layers.Conv1D(filters=128, kernel_size=2, activation='relu', padding='same'),
        layers.Conv1D(filters=64, kernel_size=2, activation='relu', padding='same'),
        layers.GlobalMaxPooling1D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(2, activation='sigmoid')
    ])
    return model

if __name__ == '__main__':
    glove = load_glove_embedding(GLOVE_PATH)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} examples from {DATA_PATH}")

    phrases = np.array([encode_attack(name, glove) for name in df['attack_name']])
    values = np.array(df[['damage', 'energy']].values, dtype='float32')

    print(f"X shape: {phrases.shape}")
    print(f"y shape: {values.shape}")

    model = build_model()
    model.summary()

    model.compile(
        optimizer = 'adam',
        loss = 'mse',
        metrics = ['mae']
    )

    history = model.fit(
        phrases, values,
        epochs = EPOCHS,
        batch_size = BATCH_SIZE,
        validation_split = 0.1,
        verbose = 1
    )

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


    test_attacks = [
        "ember",
        "scratch",
        "fire blast",
        "hyper beam",
        "tiny punch",
        "massive strike",
        "ancient fire storm",
        "ultimate thunder blast",
        "gentle heal",
        "mega heal"
    ]

    print("\nSanity checks:")
    print(f"{'Attack':<30} {'Damage':>8} {'Energy':>8}")
    print("-" * 48)
    for name in test_attacks:
        x = encode_attack(name, glove).reshape(1, MAX_WORDS, EMBEDDING_DIM)
        pred = model.predict(x, verbose=0)[0]
        print(f"{name:<30} {pred[0]:>8.2f} {pred[1]:>8.2f}")