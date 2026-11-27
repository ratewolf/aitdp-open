import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

NUM_WORDS = 1000
(train_data, train_labels), (test_data, test_labels) = tf.keras.datasets.imdb.load_data(num_words = NUM_WORDS)

def multi_hot_sequences(sequences, dimension):
    results = np.zeros((len(sequences), dimension))
    for i, word_indices in enumerate(sequences):
        results[i, word_indices] = 1.0
    return results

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

def get_dpt_and_l2_baseline_model():
    dpt_and_l2_baseline_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(NUM_WORDS,)),
        tf.keras.layers.Dense(16, kernel_regularizer=tf.keras.regularizers.l2(0.001), activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(16, kernel_regularizer=tf.keras.regularizers.l2(0.001), activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])
    dpt_and_l2_baseline_model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy', 'binary_crossentropy']
    )
    dpt_and_l2_baseline_model.summary()
    return dpt_and_l2_baseline_model

def get_smaller_model():
    smaller_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(NUM_WORDS,)),
        tf.keras.layers.Dense(4, activation='relu'),
        tf.keras.layers.Dense(4, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])
    smaller_model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy', 'binary_crossentropy']
    )
    smaller_model.summary()
    return smaller_model

def plot_history(histories, key='binary_crossentropy'):
    plt.figure(figsize=(16, 10))
    for name, history in histories:
        val = plt.plot(history.epoch, history.history['val_' + key], '--', label=name.title() + ' Val')
        plt.plot(history.epoch, history.history[key], color=val[0].get_color(),
                 label=name.title() + ' Train')
    plt.xlabel('Epochs')
    plt.ylabel(key.replace('_', ' ').title())
    plt.legend()
    plt.xlim([0, max(history.epoch)])
    plt.show()

if __name__ == '__main__':
    train_data = multi_hot_sequences(train_data, dimension=NUM_WORDS)
    test_data = multi_hot_sequences(test_data, dimension=NUM_WORDS)

    print("#### baseline model ####")
    baseline_model = get_baseline_model()

    print("#### smaller model ####")
    smaller_model = get_smaller_model()

    print("#### dpt and l2 model ####")
    dpt_and_l2_model = get_dpt_and_l2_baseline_model()

    train_labels = np.asarray(train_labels, dtype=np.float32).reshape(-1, 1)
    test_labels = np.asarray(test_labels, dtype=np.float32).reshape(-1, 1)

    baseline_history = baseline_model.fit(train_data, train_labels, epochs=25, batch_size=512, validation_data=(test_data, test_labels), verbose=2)
    smaller_history = smaller_model.fit(train_data, train_labels, epochs=25, batch_size=512, validation_data=(test_data, test_labels), verbose=2)
    dpt_and_l2_model_history = dpt_and_l2_model.fit(train_data, train_labels, epochs=25, batch_size=512, validation_data=(test_data, test_labels), verbose=2)

    plot_history([
        ('baseline', baseline_history),
        ('smaller', smaller_history),
        ('L2+Dpt', dpt_and_l2_model_history)
    ])

    plot_history([
        ('baseline', baseline_history),
        ('smaller', smaller_history),
        ('L2+Dpt', dpt_and_l2_model_history)
    ], key='accuracy')