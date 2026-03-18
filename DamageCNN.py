import numpy as np
import tensorflow as tf
import keras
from keras import layers

def build_cnn():
    model = keras.Sequential([
        layers.Input(shape=(4, 100)),
        layers.Conv1D(filters=64, kernel_size=2, activation='relu', padding='same'),
        layers.Conv1D(filters=32, kernel_size=2, activation='relu', padding='same'),
        layers.GlobalMaxPooling1D(),
        layers.Dense(32, activation='relu'),
        layers.Dense(2, activation='sigmoid')
    ])
    return model

model = build_cnn()
model.summary()