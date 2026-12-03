"""시간 분할을 먼저 수행해 학습 데이터로 테스트 정보가 새지 않도록 한다."""
import pickle
import numpy as np
from scipy.signal import butter, sosfiltfilt


SPLITS = {1: 'train', 2: 'validation', 3: 'baseline_test', 4: 'stress', 5: 'amusement'}


def runs(values):
    """동일한 값이 연속되는 [시작, 끝) 구간."""
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def align_labels(labels, n, fs=4):
    """700Hz 라벨을 시간으로 대응. 0.25초 내 라벨이 섞이면 제외(-1)."""
    if fs != 4:
        raise ValueError('현재 파이프라인은 손목 EDA/TEMP 4Hz를 지원합니다.')
    block = 700 // fs
    if len(labels) < n * block:
        raise ValueError('센서보다 라벨 기록이 짧습니다.')
    y = labels[:n * block].reshape(n, block)
    return np.where(y.min(axis=1) == y.max(axis=1), y[:, 0], -1)


def assign_splits(labels, cfg):
    """정상 구간을 시간 순서대로 60/20/20 분리하고 경계 주변에 간격을 둔다."""
    groups = np.zeros(len(labels), dtype=np.int8)
    baseline = np.flatnonzero(labels == 1)
    a = int(len(baseline) * cfg['train_fraction'])
    b = int(len(baseline) * (cfg['train_fraction'] + cfg['validation_fraction']))
    for code, ix in enumerate((baseline[:a], baseline[a:b], baseline[b:]), start=1):
        groups[ix] = code
    groups[labels == 2] = 4
    groups[labels == 3] = 5
    gap = int(cfg['boundary_gap_seconds'] * cfg['sample_rate'])
    # 분할 경계 양쪽을 비워 인접 신호의 강한 유사성도 줄인다.
    for cut in (a, b):
        if 0 < cut < len(baseline):
            t = baseline[cut]
            groups[max(0, t-gap):t+gap] = 0
    return groups


def clean_segment(raw, cfg):
    """긴 결측은 유지하고, 양쪽 관측값이 있는 짧은 결측만 보간한다."""
    x = raw.astype(np.float64, copy=True)
    max_gap = int(cfg['max_interpolation_seconds'] * cfg['sample_rate'])
    filled = 0
    for c, sensor in enumerate(cfg['sensors']):
        bad = ~np.isfinite(x[:, c])
        for a, b in runs(bad):
            if bad[a] and b-a <= max_gap and a > 0 and b < len(x):
                x[a:b, c] = np.linspace(x[a-1, c], x[b, c], b-a+2)[1:-1]
                filled += b-a
        if cfg['filter'] == 'lowpass':
            sos = butter(2, cfg['lowpass_hz'][sensor], fs=cfg['sample_rate'], output='sos')
            good = np.isfinite(x[:, c])
            for a, b in runs(good):
                if good[a] and b-a > 12:
                    # 오프라인 양방향 필터: 미래값을 사용하므로 실시간 성능 주장은 하지 않는다.
                    x[a:b, c] = sosfiltfilt(sos, x[a:b, c])
    return x, filled


def prepare(path, cfg):
    # 공식 배포처에서 받은 pickle만 읽는다.
    with open(path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    wrist = data['signal']['wrist']
    lengths = [len(wrist[s]) for s in cfg['sensors']]
    if len(set(lengths)) != 1:
        raise ValueError('선택한 4Hz 센서의 길이가 서로 다릅니다.')
    raw = np.column_stack([np.asarray(wrist[s]).reshape(-1) for s in cfg['sensors']])
    labels = align_labels(np.asarray(data['label']), len(raw), cfg['sample_rate'])
    del data, wrist
    groups = assign_splits(labels, cfg)
    fs = cfg['sample_rate']
    width = int(cfg['window_seconds'] * fs)
    windows = {name: [] for name in SPLITS.values()}
    times = {name: [] for name in SPLITS.values()}
    quality = {name: {'candidates': 0, 'rejected_nonfinite': 0, 'rejected_flat': 0,
                      'interpolated_values': 0} for name in SPLITS.values()}
    cleaned = np.full(raw.shape, np.nan)
    usable_train_samples = np.zeros(len(raw), dtype=bool)
    for a, b in runs(groups):
        code = int(groups[a])
        if code == 0:
            continue
        name = SPLITS[code]
        segment, filled = clean_segment(raw[a:b], cfg)
        cleaned[a:b] = segment
        quality[name]['interpolated_values'] += filled
        step = int((cfg['train_stride_seconds'] if code == 1 else cfg['eval_stride_seconds']) * fs)
        for start in range(a, b-width+1, step):
            quality[name]['candidates'] += 1
            chunk = cleaned[start:start+width]
            original = raw[start:start+width]
            if not np.isfinite(chunk).all():
                quality[name]['rejected_nonfinite'] += 1
                continue
            # 필터가 만든 미세 변화로 센서 정지를 숨기지 않도록 원신호를 검사한다.
            if any(np.isfinite(original[:, c]).all() and np.ptp(original[:, c]) <= 1e-12
                   for c in range(raw.shape[1])):
                quality[name]['rejected_flat'] += 1
                continue
            windows[name].append(chunk.copy())
            times[name].append(start / fs)
            if code == 1:
                usable_train_samples[start:start+width] = True
    train_values = cleaned[usable_train_samples]
    if not len(train_values):
        raise ValueError('유효한 정상 학습 구간이 없습니다.')
    # 중첩 윈도우 때문에 같은 샘플을 여러 번 세지 않고 통계를 계산한다.
    mean, scale = train_values.mean(axis=0), train_values.std(axis=0)
    if (scale < 1e-8).any():
        raise ValueError('학습 신호의 변화량이 너무 작습니다. 센서 품질을 확인하세요.')
    result = {}
    for name in windows:
        if not windows[name]:
            raise ValueError(f'{name}: 유효 윈도우가 없습니다.')
        x = np.stack(windows[name])
        result[name] = ((x-mean)/scale).astype(np.float32)
        result[name+'_seconds'] = np.asarray(times[name])
        quality[name]['accepted'] = len(x)
    if min(len(result[k]) for k in ('train', 'validation', 'baseline_test')) < 3:
        raise ValueError('학습/검증/테스트에 최소 3개 윈도우가 필요합니다.')
    metadata = {'sensors': cfg['sensors'], 'mean': mean.tolist(), 'scale': scale.tolist(),
                'label_seconds': {str(k): float(np.sum(labels == k)/fs) for k in np.unique(labels)},
                'quality': quality,
                'protocol': 'personalized offline; baseline-only training and calibration'}
    return result, metadata, (raw, cleaned, groups)
