import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# load data
df = pd.read_csv("data.csv")

X = df[["value"]].values.astype(np.float32)
y = df["label"].values.astype(np.int32)

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

# model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

# compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# train
model.fit(X_train, y_train, epochs=100)

# save
model.save("model.keras")

print("Model trained!")