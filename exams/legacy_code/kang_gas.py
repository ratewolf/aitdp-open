import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import csv

# 실행 설정은 명령행 옵션 대신 여기에서 수정한다.
EPOCHS = 20
BATCH_SIZE = 512
SAMPLE_SECONDS = 0.1  # index 한 칸 = 0.1초
COLUMNS = ['Temp1', 'Press1', 'Temp2', 'Press2', 'Acc', 'Gas']
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', '_Merged_Data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'kang_gas_simple')


def get_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(6,), dtype=tf.float32),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(6),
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
        # 헤더 없음: index, Temp1, Press1, Temp2, Press2, Acc, Gas
        values = np.loadtxt(os.path.join(DATA_DIR, file_name), delimiter=',',
                            dtype=np.float32, ndmin=2)
        if values.shape[1] != 7 or not np.isfinite(values).all():
            raise ValueError(f'{file_name}: 유한한 숫자로 된 7개 열이 필요합니다.')
        if len(values) <= 300 or not np.allclose(np.diff(values[:, 0]), 1):
            raise ValueError(f'{file_name}: 301행 이상, 1씩 증가하는 index가 필요합니다.')
        data.append(values)
    return data


def make_dataset(data, steps):
    x = []
    y = []
    for values in data:
        # 두 모델의 입력 시점을 동일하게 맞춘다. 파일 경계를 넘지 않는다.
        count = len(values) - 300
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
    tf.keras.utils.set_random_seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    file_list = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    file_list = sorted(file_list)
    if len(file_list) < 3:
        raise ValueError('CSV 파일이 최소 3개 필요합니다.')

    # 같은 파일의 행이 학습/평가에 동시에 들어가지 않도록 파일 단위 분할.
    order = np.random.default_rng(42).permutation(len(file_list))
    file_list = [file_list[i] for i in order]
    test_count = max(1, int(len(file_list) * 0.15))
    val_count = max(1, int(len(file_list) * 0.15))
    test_files = file_list[:test_count]
    val_files = file_list[test_count:test_count + val_count]
    train_files = file_list[test_count + val_count:]
    print(f'파일 수: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}')
    with open(os.path.join(OUTPUT_DIR, 'split.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'file'])
        for name, files in [('train', train_files), ('validation', val_files), ('test', test_files)]:
            writer.writerows((name, file_name) for file_name in files)

    train_data = load_data(train_files)
    val_data = load_data(val_files)
    test_data = load_data(test_files)

    # 정규화 기준은 학습 데이터에서만 계산하고 검증/평가에도 동일하게 사용.
    train_values = np.concatenate([values[:, 1:] for values in train_data])
    minimum = np.min(train_values, axis=0)
    scale = np.max(train_values, axis=0) - minimum
    scale[scale == 0] = 1
    del train_values
    np.savez(os.path.join(OUTPUT_DIR, 'scaler.npz'), minimum=minimum,
             scale=scale, columns=np.array(COLUMNS), sample_seconds=SAMPLE_SECONDS)

    histories = []
    results = []
    sensor_results = []
    for seconds in [3, 30]:
        print(f'#### {seconds}s model ####')
        steps = int(seconds / SAMPLE_SECONDS)  # 3초=30행, 30초=300행
        x_train, y_train = make_dataset(train_data, steps)
        x_val, y_val = make_dataset(val_data, steps)
        x_test, y_test = make_dataset(test_data, steps)

        x_train = (x_train - minimum) / scale
        y_train = (y_train - minimum) / scale
        x_val = (x_val - minimum) / scale
        y_val = (y_val - minimum) / scale

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        model = get_model()
        checkpoint_path = os.path.join(OUTPUT_DIR, f'{seconds}s.weights.h5')
        cp_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path, save_weights_only=True,
            save_best_only=True, monitor='val_loss', verbose=1,
        )
        model_history = model.fit(
            x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
            validation_data=(x_val, y_val), callbacks=[cp_callback], verbose=2,
        )
        histories.append((f'{seconds}s', model_history))
        with open(os.path.join(OUTPUT_DIR, f'{seconds}s_history.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'loss', 'mae', 'val_loss', 'val_mae'])
            for epoch in model_history.epoch:
                writer.writerow([epoch + 1] + [model_history.history[key][epoch]
                                for key in ['loss', 'mae', 'val_loss', 'val_mae']])

        # 검증 오차가 가장 작았던 가중치로, 따로 남겨 둔 평가 데이터를 예측.
        model.load_weights(checkpoint_path)
        model.save(os.path.join(OUTPUT_DIR, f'{seconds}s.keras'))
        predictions = model.predict((x_test - minimum) / scale,
                                    batch_size=BATCH_SIZE, verbose=0)
        predictions = predictions * scale + minimum
        for method, values in [('Dense', predictions), ('Persistence', x_test)]:
            error = values - y_test
            normalized_error = error / scale
            mae = float(np.mean(np.abs(normalized_error)))
            rmse = float(np.sqrt(np.mean(normalized_error ** 2)))
            results.append([seconds, method, mae, rmse])
            print(f'{seconds}s {method}: normalized MAE={mae:.6f}, RMSE={rmse:.6f}')
            for i, column in enumerate(COLUMNS):
                sensor_results.append([seconds, method, column,
                                       float(np.mean(np.abs(error[:, i]))),
                                       float(np.sqrt(np.mean(error[:, i] ** 2)))])

        with open(os.path.join(OUTPUT_DIR, f'{seconds}s_predictions.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file', 'current_index', 'target_index'] +
                            ['actual_' + c for c in COLUMNS] + ['predicted_' + c for c in COLUMNS])
            start = 0
            for file_name, data in zip(test_files, test_data):
                count = len(data) - 300
                for i in range(count):
                    writer.writerow([file_name, data[i, 0], data[i + steps, 0]] +
                                    y_test[start + i].tolist() + predictions[start + i].tolist())
                start += count
        plot_predictions(seconds, test_data[0], y_test, predictions, test_files[0])

    with open(os.path.join(OUTPUT_DIR, 'comparison.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seconds', 'method', 'normalized_MAE', 'normalized_RMSE'])
        writer.writerows(results)
    with open(os.path.join(OUTPUT_DIR, 'metrics.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seconds', 'method', 'sensor', 'MAE', 'RMSE'])
        writer.writerows(sensor_results)

    plot_history(histories, 'loss')
    plot_history(histories, 'mae')
    plot_comparison(results)
    print(f'결과 저장: {OUTPUT_DIR}')
    # 학습이 모두 끝나면 예측, 학습/검증 오차, 비교 그래프를 함께 표시한다.
    plt.show()
