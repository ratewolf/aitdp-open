import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

def get_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='leaky_relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='leaky_relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='leaky_relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    model.summary()

    return model

def plot_image(i, predictions_array, true_label, img):
    true_label, img = true_label[i], img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])

    plt.imshow(img, cmap=plt.cm.binary)

    predicted_label = np.argmax(predictions_array)
    if predicted_label == true_label:
        color = 'blue'
    else:
        color = 'red'

    plt.xlabel("{} {:2.0f}% ({})".format(class_names[predicted_label], 100*np.max(predictions_array), class_names[true_label]), color=color)

def plot_value_array(i, predictions_array, true_label):
    true_label = true_label[i]
    plt.grid(False)
    plt.xticks(range(10))
    plt.yticks([])
    thisplot = plt.bar(range(10), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)

    thisplot[predicted_label].set_color('red')
    thisplot[true_label].set_color('blue')



def plot_wrong_predictions(predictions, test_images, test_labels):
    # 모델이 예측한 숫자
    predicted_labels = np.argmax(predictions, axis=1)

    # 예측이 틀린 이미지의 인덱스 추출
    wrong_indices = np.where(predicted_labels != test_labels)[0]

    print(f"전체 테스트 이미지: {len(test_labels)}개")
    print(f"잘못 예측한 이미지: {len(wrong_indices)}개")

    # 잘못 예측한 이미지 중 최대 15개 출력
    num_rows = 5
    num_cols = 3
    num_images = min(num_rows * num_cols, len(wrong_indices))

    plt.figure(figsize=(2 * 2 * num_cols, 2 * num_rows))

    for i in range(num_images):
        idx = wrong_indices[i]

        # 왼쪽: 잘못 예측한 이미지
        plt.subplot(num_rows, 2 * num_cols, 2 * i + 1)
        plot_image(idx, predictions[idx], test_labels, test_images)

        # 오른쪽: 예측 확률 그래프
        plt.subplot(num_rows, 2 * num_cols, 2 * i + 2)
        plot_value_array(idx, predictions[idx], test_labels)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    train_images = train_images.reshape((60000, 28, 28, 1))
    test_images = test_images.reshape((10000, 28, 28, 1))

    train_images, test_images = train_images / 255.0, test_images / 255.0

    model = get_model()

    checkpoint_path = "cnn_fashion_model/cp.weights.h5"
    checkpoint_dir = os.path.dirname(checkpoint_path)

    loss, acc = model.evaluate(test_images, test_labels, verbose=2)
    print("훈련되지 않은 모델 / 손실: {:4f}%, 정확도: {:5.2f}%".format(loss, 100*acc))

    model.load_weights(checkpoint_path)
    loss, acc = model.evaluate(test_images, test_labels, verbose=2)
    print("복원된 모델 / 오차: {:4f}%, 정확도: {:5.2f}%".format(loss, 100*acc))

    predictions = model.predict(test_images)
    print(predictions[0])
    print(class_names[np.argmax(predictions[0])])

    num_rows = 5
    num_cols = 3
    num_images = num_cols*num_rows
    plt.figure(figsize=(2*2*num_cols, 2*num_rows))

    for i in range(num_images):
        plt.subplot(num_rows, 2*num_cols, 2*i+1)
        plot_image(i, predictions[i], test_labels, test_images)
        plt.subplot(num_rows, 2*num_cols, 2*i+2)
        plot_value_array(i, predictions[i], test_labels)
    plt.tight_layout()
    plt.show()

    plot_wrong_predictions(predictions, test_images, test_labels)