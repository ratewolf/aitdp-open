import numpy as np
import tensorflow as tf
import os
from PIL import Image
import matplotlib.pyplot as plt
from keras import Input
from keras.models import Model
from keras.layers import Dense

def get_model():
    input = Input(shape=(784, ), name="Input")
    hidden = Dense(512, activation='relu', name="Hidden1")(input)
    output = Dense(10, activation='softmax', name="Output")(hidden)
    model = Model(inputs=[input], outputs=[output])
    opt = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
    model.summary()
    return model

if __name__ == '__main__':
    shapes = []
    all_files = []
    for i in range(0, 10):
        path_dir = './images/training/{0}'.format(i)
        file_list = os.listdir(path_dir)
        file_list.sort()
        all_files.append(file_list)

    x_train_datas = []
    y_train_datas = []

    for num in range(0, 10):
        for numbers in all_files[num]:
            img_path = './images/training/{0}/{1}'.format(num, numbers)
            print("load : " + img_path)
            img = Image.open(img_path)
            img_arr = (np.array(img) / 127.5) - 1
            x_train_datas.append(np.reshape(img_arr, shape=(784, 1)))
            y_tmp = np.zeros(shape=(10))
            y_tmp[num] = 1
            y_train_datas.append(y_tmp)

    # print("all_files shape    :" + np.shape(all_files))
    # print("x_train_datas shape: ", np.shape(x_train_datas))
    # print("y_train_datas shape: ", np.shape(y_train_datas))
    shapes.append(np.shape(x_train_datas))
    shapes.append(np.shape(y_train_datas))

    eval_files = []
    for i in range(0, 10):
        path_dir = './images/testing/{0}'.format(i)
        file_list = os.listdir(path_dir)
        file_list.sort()
        eval_files.append(file_list)

    x_test_datas = []
    y_test_datas = []

    for num in range(0, 10):
        for numbers in eval_files[num]:
            img_path = './images/testing/{0}/{1}'.format(num, numbers)
            print("load : " + img_path)
            img = Image.open(img_path)
            img_arr = (np.array(img) / 127.5) - 1
            x_test_datas.append(np.reshape(img_arr, shape=(784, 1)))
            y_tmp = np.zeros(shape=(10))
            y_tmp[num] = 1
            y_test_datas.append(y_tmp)

    # print("eval_files shape    : " + np.shape(eval_files))
    # print("x_test_datas shape: ", np.shape(x_test_datas))
    # print("y_test_datas shape: ", np.shape(y_test_datas))
    shapes.append(np.shape(x_test_datas))
    shapes.append(np.shape(y_test_datas))

    x_train_datas = np.reshape(x_train_datas, shape=(-1, 784))
    y_train_datas = np.reshape(y_train_datas, shape=(-1, 10))

    shapes.append(np.shape(x_train_datas))
    shapes.append(np.shape(y_train_datas))

    model = get_model()
    model.fit(x_train_datas, y_train_datas, epochs=5, shuffle=True)

    x_test_datas = np.reshape(x_test_datas, shape=(-1, 784))
    y_test_datas = np.reshape(y_test_datas, shape=(-1, 10))

    shapes.append(np.shape(x_test_datas))
    shapes.append(np.shape(y_test_datas))

    test_loss, test_acc = model.evaluate(x_test_datas, y_test_datas)
    print(shapes)
    print("테스트 정확도 :", test_acc)