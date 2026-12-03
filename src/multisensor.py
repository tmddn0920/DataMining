"""WESAD 전 센서를 5초 특징 시계열로 변환한다.
원래 파형을 억지로 4Hz에 맞추지 않고, 센서별 처리 후 시간 구간으로 정렬한다.
모든 필터/박동 탐지는 학습·검증·보정·테스트로 분리된 구간 내부에서만 수행한다.
"""
import pickle
from fractions import Fraction
import warnings
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, find_peaks, welch, iirnotch, filtfilt
import neurokit2 as nk
from .preprocess import runs

# (측정 위치, 원본 키, 원본 Hz, 처리 Hz)
SENSORS = [('chest','ECG',700,250), ('wrist','BVP',64,64),
           ('chest','EDA',700,4), ('wrist','EDA',4,4),
           ('chest','Resp',700,10), ('chest','EMG',700,700),
           ('chest','Temp',700,4), ('wrist','TEMP',4,4),
           ('chest','ACC',700,32), ('wrist','ACC',32,32)]
SPLITS = {1:'train',2:'validation',3:'calibration',4:'baseline_test',5:'stress',6:'amusement'}
KNOWN_BAD = {'S2': {'chest_Temp': 'Official subject readme: chest temperature sensor not fully attached.'},
             'S17': {'chest_Temp': 'Official subject readme: chest temperature sensor not fully attached.'}}


def segments(labels, cfg, role):
    """사람을 먼저 나눈다. 검증 사람의 정상 구간만 시간으로 두 용도로 분리."""
    g = np.zeros(len(labels), dtype=np.int8)
    normal = np.flatnonzero(labels == 1)
    if role == 'train':
        g[normal] = 1
    elif role == 'validation':
        cut = int(len(normal)*cfg['validation_early_stop_fraction'])
        g[normal[:cut]] = 2
        g[normal[cut:]] = 3
    elif role == 'test':
        g[normal] = 4
        g[labels == 2] = 5
        g[labels == 3] = 6
    else:
        raise ValueError(role)
    trim = cfg['edge_trim_seconds']
    return [(SPLITS[int(g[a])], int(np.ceil(a/700))+trim, int(np.floor(b/700))-trim)
            for a,b in runs(g) if g[a] and b-a > (60+2*trim)*700]


def repair(x, fs, sensor):
    """센서 특성에 따라 아주 짧은 내부 결측만 선형 보간. 긴 결측은 남긴다."""
    x = np.asarray(x, dtype=float).copy()
    if x.ndim == 1:
        x = x[:,None]
    gap_seconds = .05 if sensor in ('ECG','BVP') else (.02 if sensor == 'EMG' else .5)
    count = 0
    for c in range(x.shape[1]):
        bad = ~np.isfinite(x[:,c])
        for a,b in runs(bad):
            if bad[a] and a > 0 and b < len(x) and b-a <= int(fs*gap_seconds):
                x[a:b,c] = np.linspace(x[a-1,c],x[b,c],b-a+2)[1:-1]
                count += b-a
    return x, count


def filter_block(x, fs, sensor):
    if sensor == 'ECG':
        return nk.ecg_clean(x, sampling_rate=fs, method='neurokit')
    if sensor == 'BVP':
        return nk.ppg_clean(x, sampling_rate=fs, method='elgendi')
    cutoff = {'EDA':1.0, 'Temp':.1, 'TEMP':.1, 'Resp':[.05,1.0], 'EMG':[20,250], 'ACC':10}[sensor]
    sos = butter(2, cutoff, btype='bandpass' if isinstance(cutoff,list) else 'lowpass', fs=fs, output='sos')
    filtered = sosfiltfilt(sos,x)
    if sensor == 'EMG':
        b,a = iirnotch(50,30,fs=fs)
        filtered = filtfilt(b,a,filtered)
    return filtered


def process_signal(raw, orig_fs, fs, sensor, site):
    x, filled = repair(raw, orig_fs, sensor)
    if site == 'wrist' and sensor == 'ACC':
        x /= 64.0  # E4 가속도 단위 1/64g -> g
    n = int(len(x)*fs/orig_fs)
    processed = np.full((n,x.shape[1]),np.nan)
    finite = np.isfinite(x).all(axis=1)
    ratio = Fraction(fs,orig_fs)
    for a,b in runs(finite):
        if not finite[a] or b-a < orig_fs*2:
            continue
        chunk = x[a:b]
        if fs != orig_fs:
            # Extend endpoints rather than padding with zero: absolute EDA/temperature
            # levels must not collapse at a segment boundary during downsampling.
            chunk = resample_poly(chunk,ratio.numerator,ratio.denominator,axis=0,padtype='line')
        for c in range(chunk.shape[1]):
            chunk[:,c] = filter_block(chunk[:,c], fs, sensor)
        start = int(round(a*fs/orig_fs))
        end = min(start+len(chunk),n)
        processed[start:end] = chunk[:end-start]
    return processed, filled


def detect_peaks(x, fs, sensor):
    """결측을 가로지르지 않고 긴 유효 구간에서만 박동/호흡 검출."""
    result = []
    failures = []
    finite = np.isfinite(x)
    for a,b in runs(finite):
        if not finite[a] or b-a < 10*fs or np.ptp(x[a:b]) < 1e-10:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                if sensor == 'ECG':
                    _,info = nk.ecg_peaks(x[a:b],sampling_rate=fs,correct_artifacts=False)
                    p = info['ECG_R_Peaks']
                elif sensor == 'BVP':
                    _,info = nk.ppg_peaks(x[a:b],sampling_rate=fs,correct_artifacts=False)
                    p = info['PPG_Peaks']
                else:
                    p,_ = find_peaks(x[a:b],distance=int(fs*1.5),prominence=max(np.std(x[a:b])*.15,1e-8))
            result.extend((np.asarray(p)+a)/fs)
        except (ValueError, IndexError, ZeroDivisionError) as exc:
            failures.append(type(exc).__name__+': '+str(exc))
    return np.asarray(result), failures


def stats(x, seconds):
    return {'mean':float(np.mean(x)), 'std':float(np.std(x)),
            'slope':float(np.polyfit(np.linspace(0,seconds,len(x)),x,1)[0])}


def local_features(x, fs, sensor):
    """5초의 파형 요약. HRV는 여기서 계산하지 않고 60초 창에서 별도 계산."""
    if not np.isfinite(x).all() or len(x)<fs or np.ptp(x)<1e-10:
        return None
    if sensor == 'ACC':
        mag = np.linalg.norm(x,axis=1)
        dynamic = x-np.mean(x,axis=0)
        return {'magnitude_mean':float(mag.mean()), 'magnitude_std':float(mag.std()),
                'dynamic_rms':float(np.sqrt(np.mean(dynamic**2))),
                'jerk_rms':float(np.sqrt(np.mean((np.diff(x,axis=0)*fs)**2)))}
    v = x[:,0]
    if sensor in ('ECG','BVP'):
        return {'std':float(v.std()), 'rms':float(np.sqrt(np.mean(v*v))),
                'range':float(np.ptp(v))}
    if sensor == 'EMG':
        f,p = welch(v,fs=fs,nperseg=min(len(v),fs))
        power = p.sum()
        return {'rms':float(np.sqrt(np.mean(v*v))), 'mean_abs':float(np.mean(abs(v))),
                'mean_frequency':float(np.sum(f*p)/power) if power>0 else np.nan}
    out = stats(v,len(v)/fs)
    if sensor == 'EDA':
        # 짧은 구간에서 불안정한 SCR 분해 대신 관측 가능한 변화 속도를 사용한다.
        out['mean_abs_derivative'] = float(np.mean(np.abs(np.diff(v)))*fs)
    if sensor == 'Resp':
        out['range'] = float(np.ptp(v))
    return out


LOCAL_KEYS = {'ECG':['std','rms','range'], 'BVP':['std','rms','range'],
              'EDA':['mean','std','slope','mean_abs_derivative'],
              'Temp':['mean','std','slope'], 'TEMP':['mean','std','slope'],
              'Resp':['mean','std','slope','range'], 'EMG':['rms','mean_abs','mean_frequency'],
              'ACC':['magnitude_mean','magnitude_std','dynamic_rms','jerk_rms']}
CARDIAC_KEYS = ['rate_bpm','interval_sd_ms','rmssd_ms']


def interval_features(peaks, start, stop, sensor):
    p = peaks[(peaks>=start)&(peaks<stop)]
    rr = np.diff(p)
    if sensor in ('ECG','BVP'):
        good = (rr>=.3)&(rr<=2.)
        if len(rr)<10 or good.mean()<.8:
            return [np.nan]*3
        r = rr[good]
        # 서로 이웃한 유효 간격끼리만 차분: 제거된 간격을 건너 연결하지 않는다.
        successive = np.diff(rr)[good[:-1]&good[1:]]
        rmssd = np.sqrt(np.mean(successive**2))*1000 if len(successive)>3 else np.nan
        return [60/np.mean(r),np.std(r,ddof=1)*1000,rmssd]
    good = (rr>=1.)&(rr<=15.)
    if len(rr)<3 or good.mean()<.8:
        return [np.nan,np.nan]
    return [60/np.mean(rr[good]),float(np.std(rr[good]))]


def extract_subject(path, cfg, role):
    subject = path.stem
    with open(path,'rb') as f:
        d = pickle.load(f,encoding='latin1')
    labels = np.asarray(d['label'])
    partitions = segments(labels,cfg,role)
    names = [f'{site}_{sensor}.{key}' for site,sensor,_,_ in SENSORS for key in LOCAL_KEYS[sensor]]
    extra_names = [f'{site}_{sensor}.{key}_60s' for site,sensor in [('chest','ECG'),('wrist','BVP')]
                   for key in CARDIAC_KEYS]
    extra_names += ['chest_Resp.rate_bpm_60s','chest_Resp.interval_sd_seconds_60s']
    names += extra_names
    width = cfg['window_seconds']//cfg['bin_seconds']
    required = {'train':['train'], 'validation':['validation','calibration'], 'test':['baseline_test','stress','amusement']}[role]
    output = {v:[] for v in required}
    times = {v:[] for v in required}
    audit = {'subject':subject,'role':role,'known_exclusions':KNOWN_BAD.get(subject,{}),'segments':[],
             'feature_names':names,'input_shape_before_selection':[width,len(names)],
             'label_seconds':{str(k):float(np.sum(labels==k)/700) for k in np.unique(labels)}}
    preview = {}
    for split,start,stop in partitions:
        seconds = stop-start
        bins = seconds//cfg['bin_seconds']
        features = []
        peaks = {}
        info = {'split':split,'start_seconds':start,'stop_seconds':stop,'sensors':{}}
        for site,sensor,orig_fs,fs in SENSORS:
            key = site+'_'+sensor
            values = np.asarray(d['signal'][site][sensor][start*orig_fs:stop*orig_fs])
            sensor_info = {'interpolated_values':0,'invalid_bins':bins,'peak_count':0,'peak_errors':[]}
            block = np.full((bins,len(LOCAL_KEYS[sensor])),np.nan)
            if key not in KNOWN_BAD.get(subject,{}):
                clean,filled = process_signal(values,orig_fs,fs,sensor,site)
                sensor_info['interpolated_values'] = filled
                for j in range(bins):
                    v = clean[j*cfg['bin_seconds']*fs:(j+1)*cfg['bin_seconds']*fs]
                    raw_bin = values[j*cfg['bin_seconds']*orig_fs:(j+1)*cfg['bin_seconds']*orig_fs]
                    # 필터가 평탄하거나 끊긴 센서를 정상처럼 보이게 만들지 못하게 한다.
                    if len(raw_bin)==0 or not np.isfinite(raw_bin).any():
                        continue
                    if np.isfinite(raw_bin).all() and np.ptp(raw_bin,axis=0).max()<1e-10:
                        continue
                    r = local_features(v,fs,sensor)
                    if r is not None:
                        block[j] = [r[k] for k in LOCAL_KEYS[sensor]]
                if sensor in ('ECG','BVP','Resp'):
                    peaks[key],errors = detect_peaks(clean[:,0],fs,sensor)
                    sensor_info['peak_count'] = len(peaks[key])
                    sensor_info['peak_errors'] = errors
                if split == 'train' and key not in preview:
                    # 그래프용 첫 20초만 저장. 전체 원시 신호의 복제는 피한다.
                    preview[key+'_raw'] = values[:20*orig_fs: max(1,orig_fs//100),0]
                    if site == 'wrist' and sensor == 'ACC':
                        preview[key+'_raw'] = preview[key+'_raw'] / 64.0
                    preview[key+'_raw_fs'] = orig_fs/max(1,orig_fs//100)
                    preview[key+'_clean'] = clean[:20*fs:max(1,fs//100),0]
                    preview[key+'_clean_fs'] = fs/max(1,fs//100)
                    if key in peaks:
                        preview[key+'_peaks'] = peaks[key][peaks[key]<20]
                del clean
            sensor_info['invalid_bins'] = int(np.any(~np.isfinite(block),axis=1).sum())
            info['sensors'][key] = sensor_info
            features.append(block)
        matrix = np.concatenate(features,axis=1)
        stride = cfg['train_stride_seconds'] if split == 'train' else cfg['eval_stride_seconds']
        for i in range(0,bins-width+1,stride//cfg['bin_seconds']):
            t = i*cfg['bin_seconds']
            extra = []
            for key,sensor in [('chest_ECG','ECG'),('wrist_BVP','BVP'),('chest_Resp','Resp')]:
                extra.extend(interval_features(peaks.get(key,np.array([])),t,t+cfg['window_seconds'],sensor))
            # 동일 60초 특징은 각 위치에 반복: 모든 모델에 같은 정보가 제공된다.
            window = np.concatenate([matrix[i:i+width],np.tile(extra,(width,1))],axis=1)
            output[split].append(window)
            times[split].append(start+t)
        audit['segments'].append(info)
    del d
    for split in list(output):
        if not output[split]:
            raise ValueError(f'{subject} {split}: 60초 구간 없음')
        output[split] = np.stack(output[split])
        output[split+'_seconds'] = np.asarray(times[split])
    return output,audit,preview


def fit_scaler(train, names, cfg):
    """9명의 학습 데이터만으로 특징 선택·보완 값·정규화 통계를 확정."""
    train = train.reshape(-1,len(names))
    coverage = np.mean(np.isfinite(train),axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(train,axis=0)
        q25,q75 = np.nanpercentile(train,[25,75],axis=0)
    scale = (q75-q25)/1.349
    keep = (coverage >= 1-cfg['max_missing_fraction_train']) & np.isfinite(scale) & (scale>1e-7)
    if keep.sum()<10:
        raise ValueError('학습에서 사용 가능한 특징이 10개 미만입니다.')
    selected = [n for n,k in zip(names,keep) if k]
    modality = [n.split('.')[0] for n in selected]
    weights = np.array([1/np.sqrt(modality.count(m)) for m in modality])
    return {'all_features':names,'selected_features':selected,'keep':keep.tolist(),
            'median':median[keep].tolist(),'scale':scale[keep].tolist(),'weights':weights.tolist(),
            'train_coverage':coverage.tolist(),
            'dropped_features':[n for n,k in zip(names,keep) if not k]}


def transform_features(raw, state, cfg):
    """검증·시험에서는 이미 확정한 통계를 적용만 한다. 재학습하지 않는다."""
    keep=np.asarray(state['keep'],dtype=bool)
    median=np.asarray(state['median']); scale=np.asarray(state['scale']); weights=np.asarray(state['weights'])
    transformed={};quality={}
    for split in [k for k in raw if not k.endswith('_seconds')]:
        v=raw[split][:,:,keep]
        missing=np.mean(~np.isfinite(v),axis=(1,2))
        accept=missing<=cfg['max_missing_fraction_window']
        v=v[accept]
        replaced=int(np.sum(~np.isfinite(v)))
        v=np.where(np.isfinite(v),v,median)
        transformed[split]=(((v-median)/scale)*weights).astype(np.float32)
        transformed[split+'_seconds']=raw[split+'_seconds'][accept]
        quality[split]={'candidates':len(accept),'accepted':int(accept.sum()),
                        'rejected_missing':int((~accept).sum()),'imputed_values':replaced}
        if len(v)<2:raise ValueError(f'{split}: 유효 구간 부족')
    return transformed,quality
