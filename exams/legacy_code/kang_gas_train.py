"""Dense 회귀로 가스환경의 3초/30초 후를 예측하고 비교한다.

실행: python python/kang_gas_train.py
빠른 실행 확인: python python/kang_gas_train.py --max-files 12 --epochs 1
CSV 열: index, Temp1, Press1, Temp2, Press2, Acc, Gas (헤더 없음).
index 한 칸은 기본 0.1초이며 --sample-seconds로 변경할 수 있다.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

COLUMNS = ('Temp1', 'Press1', 'Temp2', 'Press2', 'Acc', 'Gas')
ROOT = Path(__file__).resolve().parents[1]


def get_model(cols=6):
    # 기존 TrainModel.py의 Dense/ReLU, Adam, MSE 기반 회귀 모델.
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(cols,), dtype=tf.float32),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(cols),
    ])
    # 회귀 출력은 선형: 학습 범위 밖의 값도 예측할 수 있다.
    model.compile(loss='mse', optimizer='adam', metrics=['mae'])
    return model


def load_records(paths):
    records = []
    for path in paths:
        data = np.loadtxt(path, delimiter=',', dtype=np.float32, ndmin=2)
        if data.shape[1] != 7 or not np.isfinite(data).all():
            raise ValueError(f'{path}: 유한한 숫자로 구성된 7개 열이 필요합니다.')
        if len(data) < 2 or not np.allclose(np.diff(data[:, 0]), 1, rtol=0, atol=1e-5):
            raise ValueError(f'{path}: index가 1씩 증가해야 합니다.')
        records.append((path.name, data))
    return records


def make_pairs(records, steps, max_steps):
    # 두 시점 모두 동일한 현재 시점에서 비교한다. 파일 경계를 넘지 않는다.
    xs, ys = [], []
    for name, data in records:
        count = len(data) - max_steps
        if count <= 0:
            raise ValueError(f'{name}: 최소 {max_steps + 1}행이 필요합니다.')
        xs.append(data[:count, 1:])
        ys.append(data[steps:steps + count, 1:])
    return np.concatenate(xs), np.concatenate(ys)


def save_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/_Merged_Data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/kang_gas')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--sample-seconds', type=float, default=0.1)
    parser.add_argument('--max-files', type=int, default=None, help='실행 확인용 파일 수 제한')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.sample_seconds <= 0:
        parser.error('epochs, batch-size, sample-seconds는 양수여야 합니다.')
    if args.max_files is not None and args.max_files < 3:
        parser.error('max-files는 3 이상이어야 합니다.')
    horizons = (3, 30)
    offsets = [round(sec / args.sample_seconds) for sec in horizons]
    if any(step < 1 or not np.isclose(step * args.sample_seconds, sec)
           for sec, step in zip(horizons, offsets)):
        parser.error('sample-seconds로 3초와 30초를 정확히 표현할 수 있어야 합니다.')
    paths = sorted(args.data_dir.glob('*.csv'))
    if args.max_files is not None:
        paths = paths[:args.max_files]
    if len(paths) < 3:
        parser.error(f'{args.data_dir}: CSV 파일이 최소 3개 필요합니다.')
    tf.keras.utils.set_random_seed(args.seed)
    # 파일마다 독립 실험이므로 재현 가능한 파일 단위 분할을 사용한다.
    order = np.random.default_rng(args.seed).permutation(len(paths))
    n_test = max(1, int(len(paths) * 0.15))
    n_val = max(1, int(len(paths) * 0.15))
    groups = {
        'train': [paths[i] for i in order[n_test + n_val:]],
        'validation': [paths[i] for i in order[n_test:n_test + n_val]],
        'test': [paths[i] for i in order[:n_test]],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / 'split.csv', ['split', 'file'],
             ((split, p.name) for split, files in groups.items() for p in files))
    records = {split: load_records(files) for split, files in groups.items()}
    max_steps = max(offsets)
    # 스케일은 학습 파일의 관측값으로만 계산한다.
    train_values = np.concatenate([d[:, 1:] for _, d in records['train']])
    low = train_values.min(axis=0)
    scale = train_values.max(axis=0) - low
    scale[scale == 0] = 1
    np.savez(args.output_dir / 'scaler.npz', minimum=low, scale=scale,
             columns=np.array(COLUMNS), sample_seconds=args.sample_seconds)
    del train_values
    print('파일 분할:', {k: len(v) for k, v in groups.items()})
    metric_rows = []
    scores = []
    for seconds, steps in zip(horizons, offsets):
        pairs = {key: make_pairs(value, steps, max_steps) for key, value in records.items()}
        x_train, y_train = pairs['train']
        x_val, y_val = pairs['validation']
        x_test, y_test = pairs['test']
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        model = get_model()
        checkpoint = args.output_dir / f'{seconds}s.weights.h5'
        history = model.fit(
            (x_train - low) / scale, (y_train - low) / scale,
            validation_data=((x_val - low) / scale, (y_val - low) / scale),
            epochs=args.epochs, batch_size=args.batch_size, verbose=2,
            callbacks=[tf.keras.callbacks.ModelCheckpoint(
                str(checkpoint), save_weights_only=True, save_best_only=True,
                monitor='val_loss')],
        )
        model.load_weights(checkpoint)
        model.save(args.output_dir / f'{seconds}s.keras')
        pred = model.predict((x_test - low) / scale, batch_size=args.batch_size, verbose=0) * scale + low
        for method, estimate in [('Dense', pred), ('Persistence', x_test)]:
            error = estimate - y_test
            # 단위가 다른 열은 정규화한 뒤 전체 오차를 비교한다.
            normalized = error / scale
            nmae = float(np.mean(np.abs(normalized)))
            nrmse = float(np.sqrt(np.mean(normalized ** 2)))
            scores.append((seconds, method, nmae, nrmse))
            print(f'{seconds:2d}s {method}: normalized MAE={nmae:.6f}, RMSE={nrmse:.6f}')
            for i, col in enumerate(COLUMNS):
                metric_rows.append((seconds, method, col,
                                    float(np.mean(np.abs(error[:, i]))),
                                    float(np.sqrt(np.mean(error[:, i] ** 2)))))
        save_csv(args.output_dir / f'{seconds}s_history.csv',
                 ['epoch', 'loss', 'mae', 'val_loss', 'val_mae'],
                 ((i + 1, *(history.history[k][i] for k in ['loss', 'mae', 'val_loss', 'val_mae']))
                  for i in range(len(history.epoch))))
        # 모든 평가 샘플에 원본 파일과 현재/목표 index를 기록한다.
        def prediction_rows():
            cursor = 0
            for name, data in records['test']:
                for i in range(len(data) - max_steps):
                    yield (name, data[i, 0], data[i + steps, 0],
                           *y_test[cursor], *pred[cursor])
                    cursor += 1
        save_csv(args.output_dir / f'{seconds}s_predictions.csv',
                 ['file', 'current_index', 'target_index'] +
                 [f'actual_{c}' for c in COLUMNS] + [f'predicted_{c}' for c in COLUMNS],
                 prediction_rows())
        count = len(records['test'][0][1]) - max_steps
        times = records['test'][0][1][steps:steps + count, 0] * args.sample_seconds
        fig, axes = plt.subplots(3, 2, figsize=(14, 10))
        for i, ax in enumerate(axes.flat):
            ax.plot(times, y_test[:count, i], label='Actual')
            ax.plot(times, pred[:count, i], label='Dense', alpha=0.8)
            ax.plot(times, x_test[:count, i], label='Persistence', alpha=0.5)
            ax.set(title=COLUMNS[i], xlabel='Target time (s)')
            ax.legend()
        fig.suptitle(f'{seconds}s forecast: {records["test"][0][0]}')
        fig.tight_layout()
        fig.savefig(args.output_dir / f'{seconds}s_predictions.png')
        plt.close(fig)
    save_csv(args.output_dir / 'metrics.csv', ['seconds', 'method', 'sensor', 'MAE', 'RMSE'], metric_rows)
    save_csv(args.output_dir / 'comparison.csv', ['seconds', 'method', 'normalized_MAE', 'normalized_RMSE'], scores)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, index in zip(axes, ['Normalized MAE', 'Normalized RMSE'], [2, 3]):
        for j, method in enumerate(['Dense', 'Persistence']):
            ax.bar(np.arange(2) + j * 0.35, [r[index] for r in scores if r[1] == method],
                   width=0.35, label=method)
        ax.set_xticks(np.arange(2) + 0.175, ['3s', '30s'])
        ax.set_ylabel(metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / 'comparison.png')
    plt.close(fig)
    print(f'결과 저장: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
