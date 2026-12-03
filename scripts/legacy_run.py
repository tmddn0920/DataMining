"""실행 예: .venv/bin/python -m scripts.legacy_run --subjects S2 --epochs 3 --output results/smoke"""
import argparse
import csv
import json
import os
import pickle
import platform
import subprocess
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.preprocess import prepare
from src.experiment import fit_model

ROOT = Path(__file__).resolve().parents[1]


from src.io import write_csv


def plot_preprocessing(path, arrays, cfg):
    raw, clean, groups = arrays
    ix = np.flatnonzero(groups == 1)
    start = ix[0]
    end = min(start + 120*cfg['sample_rate'], ix[-1]+1)
    t = np.arange(start, end)/cfg['sample_rate']
    fig, axes = plt.subplots(len(cfg['sensors']), 1, figsize=(10, 3*len(cfg['sensors'])), squeeze=False)
    for c, sensor in enumerate(cfg['sensors']):
        ax = axes[c, 0]
        ax.plot(t, raw[start:end, c], label='Raw', alpha=.6)
        ax.plot(t, clean[start:end, c], label='Preprocessed', linewidth=1)
        unit = 'microsiemens' if sensor == 'EDA' else 'degrees C'
        ax.set(xlabel='Seconds from recording start', ylabel=f'{sensor} ({unit})', title=f'{path.parent.name}: training baseline, {sensor}')
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scores(path, scores, data, threshold, subject, model):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in ('baseline_test', 'stress', 'amusement'):
        ax.scatter(data[name+'_seconds']/60, scores[name], label=name, s=18)
    ax.axhline(threshold, color='black', linestyle='--', label='Baseline validation threshold')
    ax.set(xlabel='Minutes from recording start', ylabel='Standardized reconstruction MSE',
           title=f'{subject} / {model}: held-out window anomaly scores')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def validate_config(cfg):
    if not cfg['sensors'] or len(set(cfg['sensors'])) != len(cfg['sensors']) or not set(cfg['sensors']) <= {'EDA', 'TEMP'}:
        raise ValueError('센서는 EDA, TEMP 중 중복 없이 선택하세요.')
    if cfg['sample_rate'] != 4 or not 0 < cfg['threshold_quantile'] < 1:
        raise ValueError('샘플링/임계값 설정을 확인하세요.')
    if not (0 < cfg['train_fraction'] < 1 and 0 < cfg['validation_fraction'] < 1-cfg['train_fraction']):
        raise ValueError('학습/검증 비율을 확인하세요.')
    for k in ('epochs', 'batch_size', 'patience', 'latent_dim', 'window_seconds', 'train_stride_seconds', 'eval_stride_seconds'):
        if cfg[k] <= 0:
            raise ValueError(f'{k}는 양수여야 합니다.')
    if cfg['filter'] not in ('none', 'lowpass'):
        raise ValueError('filter는 none 또는 lowpass여야 합니다.')


def main():
    started = time.perf_counter()
    p = argparse.ArgumentParser(description='WESAD: 정상만 학습하는 개인별 이상치 탐지')
    p.add_argument('--config', type=Path, default=ROOT/'configs/legacy.json')
    p.add_argument('--data', type=Path, default=ROOT/'data/raw/WESAD')
    p.add_argument('--subjects', nargs='+', default=['S2'], help='예: S2 S3 또는 all')
    p.add_argument('--models', nargs='+', choices=['pca', 'mlp', 'lstm', 'cnn'], default=['pca', 'mlp', 'lstm', 'cnn'])
    p.add_argument('--sensors', nargs='+', choices=['EDA', 'TEMP'])
    p.add_argument('--filter', choices=['none', 'lowpass'])
    p.add_argument('--epochs', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--output', type=Path, default=ROOT/'results/first_run')
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    for key in ('sensors', 'filter', 'epochs', 'seed'):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    validate_config(cfg)
    available = torch.cuda.is_available()
    if args.device == 'cuda' and not available:
        raise RuntimeError('CUDA를 사용할 수 없습니다. GPU 접근 권한과 CUDA용 PyTorch를 확인하세요.')
    cfg['device'] = ('cuda' if available else 'cpu') if args.device == 'auto' else args.device
    print(f"실행 장치: {cfg['device']}", flush=True)
    subjects = sorted((d.name for d in args.data.glob('S*') if d.is_dir()), key=lambda s: int(s[1:])) if args.subjects == ['all'] else args.subjects
    if not subjects or any(not (args.data/s/f'{s}.pkl').is_file() for s in subjects):
        raise ValueError('선택한 피험자의 데이터 경로를 확인하세요.')
    # 이전 결과를 조용히 덮어쓰지 않는다.
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'config.json').write_text(json.dumps({**cfg, 'subjects': subjects, 'models': args.models,
                                                     'data': str(args.data.resolve()), 'python': platform.python_version()}, indent=2))
    (args.output/'environment.txt').write_text(subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True))
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    all_rows = []
    for subject in subjects:
        out = args.output/subject
        out.mkdir()
        print(f'[{subject}] 신호 정리 및 정상 데이터 분할', flush=True)
        data, metadata, arrays = prepare(args.data/subject/f'{subject}.pkl', cfg)
        (out/'preprocessing.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        np.savez_compressed(out/'windows.npz', **data)
        plot_preprocessing(out/'preprocessing.png', arrays, cfg)
        del arrays
        for name in args.models:
            print(f'[{subject}] {name} 학습 및 평가', flush=True)
            rows, scores, history, fitted = fit_model(name, data, cfg)
            all_rows.extend([{'subject': subject, **r} for r in rows])
            write_csv(args.output/'metrics.csv', all_rows)
            write_csv(out/f'{name}_learning_curve.csv', history)
            if history:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.plot([r['epoch'] for r in history], [r['train_mse'] for r in history], label='Training baseline')
                ax.plot([r['epoch'] for r in history], [r['validation_mse'] for r in history], label='Validation baseline')
                ax.set(xlabel='Epoch', ylabel='Standardized reconstruction MSE', title=f'{subject} / {name}: learning curve')
                ax.legend()
                fig.tight_layout()
                fig.savefig(out/f'{name}_learning_curve.png', dpi=150)
                plt.close(fig)
            with open(out/(f'{name}_model.'+('pkl' if name == 'pca' else 'pt')), 'wb') as f:
                if name == 'pca':
                    pickle.dump(fitted, f)
                else:
                    torch.save(fitted, f)
            score_rows = [{'split': split, 'start_seconds': float(t), 'mse': float(s),
                           'threshold': rows[0]['threshold'], 'alarm': int(s > rows[0]['threshold'])}
                          for split, values in scores.items() for t, s in zip(data[split+'_seconds'], values)]
            write_csv(out/f'{name}_scores.csv', score_rows)
            plot_scores(out/f'{name}_scores.png', scores, data, rows[0]['threshold'], subject, name)
            print(f"  AUROC={rows[0]['auroc']:.3f}, 정상 오경보율={rows[0]['baseline_false_alarm_rate']:.3f}", flush=True)
    # 윈도우를 한꺼번에 합치지 않고 개인별 지표를 동등하게 평균한다.
    summary = []
    metric_names = ['auroc', 'average_precision', 'precision', 'recall', 'f1', 'baseline_false_alarm_rate', 'amusement_alarm_rate']
    for model in args.models:
        for scenario in sorted({r['scenario'] for r in all_rows}):
            chosen = [r for r in all_rows if r['model'] == model and r['scenario'] == scenario]
            row = {'model': model, 'scenario': scenario, 'subjects': len(chosen)}
            for metric in metric_names:
                values = [r[metric] for r in chosen]
                row[metric+'_mean'] = float(np.mean(values))
                row[metric+'_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else ''
            summary.append(row)
    write_csv(args.output/'summary.csv', summary)
    (args.output/'runtime.json').write_text(json.dumps({'total_seconds': time.perf_counter()-started, 'device': cfg['device']}, indent=2))
    (args.output/'COMPLETE').write_text('Run completed. These results apply only to the saved configuration and subjects.\n')
    print(f'완료: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
