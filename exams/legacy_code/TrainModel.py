import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

NUM_WORDS = 1000
(train_data, train_labels), (test_data, test_labels) = tf.keras.datasets.imdb.load_data(num_words = NUM_WORDS)

def multi_hot_sequences(sequences, dimension):
    results = np.zeros((len(sequences), dimension))
    for i, word_indices in enumerate(sequences):
        results[i, word_indices] = 1.0
    return results

def plot_history(histories, key='binary_crossentropy'):
    plt.figure(figsize=(16, 10))

    for name, history in histories:
        val = plt.plot(history.epoch, history.history['val_' + key], '--', label=name.title() + 'Val')
        plt.plot(history.epoch, history.history[key], color=val[0].get_color(), label=name.title() + 'Train')

    plt.xlabel('Epochs')
    plt.ylabel(key.replace('_',' ').title())
    plt.legend()
    plt.xlim([0, max(history.epoch)])
    plt.show()

def get_baseline_model():
    baseline_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(NUM_WORDS,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])
    baseline_model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy', 'binary_crossentropy']
    )
    baseline_model.summary()
    return baseline_model

if __name__ == '__main__':
    train_data = multi_hot_sequences(train_data, dimension=NUM_WORDS)
    test_data = multi_hot_sequences(test_data, dimension=NUM_WORDS)

    train_labels = train_labels.reshape(-1, 1)
    test_labels = test_labels.reshape(-1, 1)

    baseline_model = get_baseline_model()

    checkpoint_path = "baseline_model/cp.weights.h5"
    checkpoint_dir = os.path.dirname(checkpoint_path)

    cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path, save_weights_only=True, verbose=1)

    baseline_history = baseline_model.fit(train_data, train_labels, epochs=20, batch_size=512, validation_data=(test_data, test_labels), callbacks=[cp_callback], verbose=2)

    plot_history([('baseline', baseline_history)], "accuracy")