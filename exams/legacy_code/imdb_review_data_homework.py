import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

def decode_rebiew(reverse_word_index, text):
    return ' '.join([reverse_word_index.get(i, '?') for i in text])

def padding_sequences(word_index, data):
    return tf.keras.preprocessing.sequence.pad_sequences(data, value=word_index["<PAD>"], padding='post', maxlen=256)

def get_model():
    vocab_size = 10000

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(256,), dtype=tf.int32),
        tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=16, mask_zero=True),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(2, activation='softmax')
    ])
    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    model.summary()
    return model

if __name__ == '__main__':
    imdb_review = tf.keras.datasets.imdb
    (train_data, train_labels), (test_data, test_labels) = imdb_review.load_data(num_words = 10000)
    print("훈련 샘플: {}, 레이블: {}".format(len(train_data), len(train_labels)))

    new_train_labels = []
    for label in train_labels:
        if label == 0:
            new_train_labels.append([1, 0])
        else:
            new_train_labels.append([0, 1])
    train_labels = np.array(new_train_labels)

    new_test_labels = []
    for label in test_labels:
        if label == 0:
            new_test_labels.append([1, 0])
        else:
            new_test_labels.append([0, 1])
    test_labels = np.array(new_test_labels)

    # train_labels = tf.keras.utils.to_categorical(
    #     train_labels,
    #     num_classes=2
    # )

    # test_labels = tf.keras.utils.to_categorical(
    #     test_labels,
    #     num_classes=2
    # )

    print(train_labels[0])

    word_index = imdb_review.get_word_index()

    word_index = {k:(v+3) for k, v in word_index.items()}
    word_index["<PAD>"] = 0
    word_index["<START>"] = 1
    word_index["<UNK>"] = 2
    word_index["<UNUSED>"] = 3

    reverse_word_index = dict([(value, key) for (key, value) in word_index.items()])

    print(decode_rebiew(reverse_word_index, train_data[0]))

    print(len(train_data[0]), len(train_data[1]))

    test_data = padding_sequences(word_index, test_data)
    train_data = padding_sequences(word_index, train_data)

    print(len(train_data[0]), len(train_data[1]))

    model = get_model()

    x_val = train_data[:10000]
    partial_x_train = train_data[10000:]

    y_val = train_labels[:10000]
    partial_y_train = train_labels[10000:]

    history = model.fit(partial_x_train, partial_y_train, epochs=40, batch_size=512, validation_data=(x_val, y_val), verbose=1)
    results = model.evaluate(test_data, test_labels, verbose=2)
    print(results)

    history_dict = history.history
    print(history_dict.keys())

    acc = history_dict['accuracy']
    val_acc = history_dict['val_accuracy']
    loss = history_dict['loss']
    val_loss = history_dict['val_loss']

    epochs = range(1, len(acc) + 1)

    plt.plot(epochs, loss, 'bo', label='Training loss')
    plt.plot(epochs, val_loss, 'b', label='Validation loss')
    plt.title('Training and validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.show()

    plt.clf()

    plt.plot(epochs, acc, 'bo', label='Training acc')
    plt.plot(epochs, val_acc, 'b', label='Validation acc')
    plt.title('Training and validation accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.show()