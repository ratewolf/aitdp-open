import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

EPOCHS = 20
BATCH_SIZE = 512
SAMPLE_SECONDS = 0.1

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', '_Merged_Data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'kang_gas_simple')

COLUMNS = ('Temp1', 'Press1', 'Temp2', 'Press2', 'Acc', 'Gas')
COLS_COUNT = len(COLUMNS)

TOTAL_COUNT = 1000
TRAIN_COUNT = 700
VAL_COUNT = TOTAL_COUNT - TRAIN_COUNT

def get_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(COLS_COUNT, ), dtype=tf.float32),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(COLS_COUNT),
    ])
    # 연속적인 센서 값을 예측하므로 선형 출력과 회귀 손실을 사용한다.
    model.compile(
        loss='mse',
        optimizer='adam',
        metrics=['mae'],
    )
    model.summary()
    return model

def load_data(file_list):
    data = []
    for file_name in file_list:
        values = np.loadtxt(os.path.join(DATA_DIR, file_name), delimiter=',', dtype=np.float32, ndmin=2)
        data.append(values)
    return data

def make_dataset(data, steps):
    x = []
    y = []
    for values in data:
        count = len(values) - steps
        x.append(values[:count, 1:])
        y.append(values[steps:steps + count, 1:])
    return np.concatenate(x), np.concatenate(y)

def plot_history(histories, key='loss'):
    # 기존 TrainModel.py와 같은 방식: 실선은 학습, 점선은 검증 오차.
    plt.figure(figsize=(16, 10))
    for name, history in histories:
        epochs = np.asarray(history.epoch) + 1
        val = plt.plot(epochs, history.history['val_' + key], '--',
                       label=name + ' Val')
        plt.plot(epochs, history.history[key], color=val[0].get_color(),
                 label=name + ' Train')
    plt.xlabel('Epochs')
    plt.ylabel('Normalized ' + key.upper())
    plt.title('Training and validation: 3s / 30s')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'history_' + key + '.png'))


def plot_predictions(seconds, data, y_test, predictions, file_name):
    count = len(data) - 300
    steps = int(seconds / SAMPLE_SECONDS)
    time = data[steps:steps + count, 0] * SAMPLE_SECONDS
    plt.figure(figsize=(16, 10))
    for i, column in enumerate(COLUMNS):
        plt.subplot(3, 2, i + 1)
        plt.plot(time, y_test[:count, i], label='Actual')
        plt.plot(time, predictions[:count, i], label='Dense', alpha=0.8)
        plt.plot(time, data[:count, i + 1], label='Persistence', alpha=0.5)
        plt.title(column)
        plt.xlabel('Target time (s)')
        plt.legend()
    plt.suptitle(f'{seconds}s prediction: {file_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{seconds}s_predictions.png'))


def plot_comparison(results):
    plt.figure(figsize=(12, 5))
    for i, key in enumerate(['MAE', 'RMSE']):
        plt.subplot(1, 2, i + 1)
        for j, method in enumerate(['Dense', 'Persistence']):
            errors = [row[i + 2] for row in results if row[1] == method]
            plt.bar(np.arange(2) + j * 0.35, errors, width=0.35, label=method)
        plt.xticks(np.arange(2) + 0.175, ['3s', '30s'])
        plt.ylabel('Normalized ' + key)
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'comparison.png'))

if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    file_list = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    file_list.sort()

    total_data = load_data(file_list)

    train_data = total_data[:TRAIN_COUNT]
    val_data = total_data[TRAIN_COUNT:]

    total_values = np.concatenate([values[:, 1:] for values in total_data])
    scale = np.max(total_values, axis=0)
    del total_values

    histories = []
    results = []
    sensor_results = []

    for seconds in [3, 30]:
        print(f'#### {seconds}s model ####')
        steps = int(seconds / SAMPLE_SECONDS)  # 3초=30행, 30초=300행
        x_train, y_train = make_dataset(train_data, steps)
        x_val, y_val = make_dataset(val_data, steps)
    
        x_train = x_train / scale
        y_train = y_train / scale
        x_val = x_val / scale
        y_val = y_val / scale

        model = get_model()

        checkpoint_path = os.path.join(OUTPUT_DIR, f'{seconds}s.weights.h5')
        cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path, save_weights_only=True, save_best_only=True, monitor='val_loss', verbose=1)
        model_history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(x_val, y_val), callbacks=[cp_callback], verbose=2)
        histories.append((f'{seconds}s', model_history))

        model.load_weights(checkpoint_path)
        model.save(os.path.join(OUTPUT_DIR, f'{seconds}s.keras'))

        # 검증 입력은 이미 정규화되어 있으므로 그대로 예측한다.
        predictions = model.predict(x_val, batch_size=BATCH_SIZE, verbose=0)
        predictions = predictions * scale
        # 그래프와 오차 계산에서는 예측값, 현재값, 정답의 단위를 맞춘다.
        x_val_original = x_val * scale
        y_val_original = y_val * scale

        for method, values in [('Dense', predictions), ('Persistence', x_val_original)]:
            error = values - y_val_original
            normalized_error = error / scale
            mae = float(np.mean(np.abs(normalized_error)))
            rmse = float(np.sqrt(np.mean(normalized_error ** 2)))
            results.append([seconds, method, mae, rmse])
            print(f'{seconds}s {method}: normalized MAE={mae:.6f}, RMSE={rmse:.6f}')
            for i, column in enumerate(COLUMNS):
                sensor_results.append([seconds, method, column, float(np.mean(np.abs(error[:, i]))), float(np.sqrt(np.mean(error[:, i] ** 2)))])

        plot_predictions(seconds, val_data[0], y_val_original, predictions, file_list[TRAIN_COUNT])

    plot_history(histories, 'loss')
    plot_history(histories, 'mae')
    plot_comparison(results)
    print(f'결과 저장: {OUTPUT_DIR}')

    plt.show()
