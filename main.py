import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

from sklearn.metrics import classification_report, accuracy_score
from sklearn.neural_network import BernoulliRBM
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

# Load data (10,000 samples for training/testing)
def load_data_and_labels(data, labels, n=10000):
    data_df = pd.read_csv(data, header=None, nrows=n)
    X = data_df.values.reshape((-1, 28, 28, 4)).clip(0, 255).astype(np.uint8)
    labels_df = pd.read_csv(labels, header=None, nrows=n)
    # Assuming labels are one-hot vectors, convert to class indices:
    Y = np.argmax(labels_df.values, axis=1)
    return X, Y

X_train, y_train = load_data_and_labels('Datasets/X_train_sat6.csv', 'Datasets/y_train_sat6.csv')
X_test, y_test = load_data_and_labels('Datasets/X_test_sat6.csv', 'Datasets/y_test_sat6.csv')

# One-hot encode labels for CNN and DenseNet
y_train_cat = to_categorical(y_train, num_classes=6)
y_test_cat = to_categorical(y_test, num_classes=6)

# CNN model
cnn_model = models.Sequential([
    layers.Conv2D(32, 5, activation="relu", padding='same', input_shape=(28, 28, 4)),
    layers.MaxPool2D(),
    layers.Dropout(0.3),

    layers.Conv2D(64, 3, activation="relu", padding='same', strides=2),
    layers.Dropout(0.3),

    layers.Conv2D(128, 3, activation="relu", padding='same', strides=2),
    layers.Dropout(0.3),

    layers.Conv2D(256, 3, activation="relu", padding='same'),
    layers.MaxPool2D(),
    layers.Dropout(0.3),

    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dense(6, activation='softmax')
])

cnn_model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
cnn_model.summary()

cnn_model_history = cnn_model.fit(X_train, y_train_cat, batch_size=200, epochs=20, validation_data=(X_test, y_test_cat))

# Plot CNN accuracy
plt.plot(cnn_model_history.history['accuracy'], label='Train Acc')
plt.plot(cnn_model_history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title("CNN Accuracy")
plt.show()

y_pred_cnn = np.argmax(cnn_model.predict(X_test), axis=1)
print(classification_report(y_test, y_pred_cnn))
print("CNN Test Accuracy: %.2f%%" % (100 * accuracy_score(y_test, y_pred_cnn)))

# DBN model
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.reshape(-1, 28*28*4))
X_test_scaled = scaler.transform(X_test.reshape(-1, 28*28*4))

dbn_model = Pipeline([
    ('rbm', BernoulliRBM(n_components=100, n_iter=20, learning_rate=0.01, verbose=True)),
    ('logistic', LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='auto'))
])

dbn_model.fit(X_train_scaled, y_train)
y_pred_dbn = dbn_model.predict(X_test_scaled)
print("DBN Accuracy: %.2f%%" % (100 * accuracy_score(y_test, y_pred_dbn)))
print(classification_report(y_test, y_pred_dbn))

# DenseNet121 preprocessing
def preprocess_images_for_densenet(X):
    rgb_imgs = []
    for img in X:
        img_rgb = img[:, :, :3]  # Take only RGB channels
        img_resized = tf.image.resize(img_rgb, (224, 224)).numpy()
        img_preprocessed = preprocess_input(img_resized)
        rgb_imgs.append(img_preprocessed)
    return np.stack(rgb_imgs)

X_train_dn = preprocess_images_for_densenet(X_train)
X_test_dn = preprocess_images_for_densenet(X_test)

y_train_dn = to_categorical(y_train, num_classes=6)
y_test_dn = to_categorical(y_test, num_classes=6)

base_model = DenseNet121(include_top=False, input_shape=(224, 224, 3), weights=None)
x = base_model.output
x = GlobalAveragePooling2D()(x)
predictions = Dense(6, activation='softmax')(x)
densenet_model = Model(inputs=base_model.input, outputs=predictions)

densenet_model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

history_dn = densenet_model.fit(X_train_dn, y_train_dn, batch_size=64, epochs=10,
                               validation_data=(X_test_dn, y_test_dn))

y_pred_dn = np.argmax(densenet_model.predict(X_test_dn), axis=1)
print("DenseNet121 Accuracy: %.2f%%" % (100 * accuracy_score(y_test, y_pred_dn)))
print(classification_report(y_test, y_pred_dn))