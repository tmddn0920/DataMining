"""학습은 baseline만 사용. stress/amusement는 최종 평가에만 사용한다."""
import copy
import time
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score, confusion_matrix)
from .models import MODELS


def fit_model(name, data, cfg):
    device = torch.device(cfg.get('device', 'cpu'))
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()
    sync()
    start = time.perf_counter()
    x, val = data['train'], data['validation']
    history = []
    if name in ('lof', 'iforest', 'ocsvm'):
        flat = x.reshape(len(x), -1)
        if name == 'lof':
            model = LocalOutlierFactor(n_neighbors=min(cfg.get('lof_neighbors', 15),len(x)-1), novelty=True)
        elif name == 'iforest':
            model = IsolationForest(n_estimators=cfg.get('iforest_estimators',200), random_state=cfg['seed'], n_jobs=2)
        else:
            model = OneClassSVM(kernel='rbf', gamma='scale', nu=cfg.get('ocsvm_nu',.05))
        model.fit(flat)
        def score(v):
            return -model.score_samples(v.reshape(len(v),-1))
        fitted = model
        parameters = None
    elif name == 'pca':
        flat = x.reshape(len(x), -1)
        model = PCA(n_components=min(cfg['latent_dim'], len(x)-1, flat.shape[1]), svd_solver='full')
        model.fit(flat)
        def score(v):
            f = v.reshape(len(v), -1)
            return np.mean((f-model.inverse_transform(model.transform(f)))**2, axis=1)
        fitted = model
        parameters = int(model.components_.size + model.mean_.size)
    else:
        torch.manual_seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        model = MODELS[name](x.shape[1], x.shape[2], cfg['latent_dim']).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
        loader = torch.utils.data.DataLoader(torch.from_numpy(x), batch_size=cfg['batch_size'], shuffle=True)
        best_loss, stale, best_state = float('inf'), 0, None
        for epoch in range(cfg['epochs']):
            model.train()
            total = 0.0
            for batch in loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                loss = ((model(batch)-batch)**2).mean()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            model.eval()
            with torch.no_grad():
                v = torch.from_numpy(val).to(device)
                loss_val = ((model(v)-v)**2).mean().item()
            history.append({'epoch': epoch+1, 'train_mse': total/len(x), 'validation_mse': loss_val})
            if not np.isfinite(loss_val):
                raise ValueError('학습 중 유한하지 않은 오차가 발생했습니다.')
            if loss_val < best_loss:
                best_loss, stale = loss_val, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= cfg['patience']:
                    break
        model.load_state_dict(best_state)
        model.eval()
        def score(v):
            with torch.no_grad():
                batches = torch.from_numpy(v).to(device).split(cfg['batch_size'])
                return torch.cat([((model(b)-b)**2).mean(dim=(1, 2)) for b in batches]).cpu().numpy()
        fitted = {k: v.cpu() for k, v in model.state_dict().items()}
        parameters = sum(p.numel() for p in model.parameters())
    sync()
    fit_seconds = time.perf_counter()-start
    t = time.perf_counter()
    splits = [k for k in ['validation', 'baseline_test', 'stress', 'amusement'] if k in data]
    if 'calibration' in data:
        splits.append('calibration')
    scores = {k: score(data[k]) for k in splits}
    if any(not np.isfinite(s).all() for s in scores.values()):
        raise ValueError('유한하지 않은 이상 점수가 있습니다.')
    sync()
    infer_seconds = time.perf_counter()-t
    timing = {'device': 'cpu' if name in ('pca','lof','iforest','ocsvm') else str(device),
              'fit_seconds': fit_seconds, 'inference_ms_per_window': 1000*infer_seconds/sum(map(len,scores.values())),
              'parameters_or_pca_coefficients': parameters, 'epochs_run': len(history)}
    if 'stress' in scores:
        rows = evaluate_scores(name, scores, cfg, timing)
    else:
        rows = [{'model':name, **timing, 'threshold':float(np.quantile(scores['calibration'],cfg['threshold_quantile']))}]
    return rows, scores, history, fitted


def evaluate_scores(name, scores, cfg, timing):
    threshold = float(np.quantile(scores['calibration' if 'calibration' in scores else 'validation'], cfg['threshold_quantile']))
    rows = []
    for scenario, normal in [('baseline_vs_stress', scores['baseline_test']),
                             ('baseline_amusement_vs_stress', np.r_[scores['baseline_test'], scores['amusement']])]:
        s = np.r_[normal, scores['stress']]
        y = np.r_[np.zeros(len(normal)), np.ones(len(scores['stress']))]
        predicted = s > threshold
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows.append({'model': name, 'device': timing['device'], 'scenario': scenario, 'auroc': float(roc_auc_score(y, s)),
                     'average_precision': float(average_precision_score(y, s)),
                     'precision': float(precision_score(y, predicted, zero_division=0)),
                     'recall': float(recall_score(y, predicted, zero_division=0)),
                     'f1': float(f1_score(y, predicted, zero_division=0)),
                     'baseline_false_alarm_rate': float(np.mean(scores['baseline_test'] > threshold)),
                     'amusement_alarm_rate': float(np.mean(scores['amusement'] > threshold)),
                     'threshold': threshold, 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
                     'fit_seconds': timing['fit_seconds'], 'inference_ms_per_window': timing['inference_ms_per_window'],
                     'parameters_or_pca_coefficients': timing['parameters_or_pca_coefficients'], 'epochs_run': timing['epochs_run']})
    return rows


def predict_fitted(name, fitted, x, cfg):
    """최종 시험에는 학습 완료한 모델을 로드하여 추론만 수행한다."""
    if name == 'pca':
        f=x.reshape(len(x),-1)
        return np.mean((f-fitted.inverse_transform(fitted.transform(f)))**2,axis=1)
    if name in ('lof','iforest','ocsvm'):
        return -fitted.score_samples(x.reshape(len(x),-1))
    device=torch.device(cfg['device'])
    model=MODELS[name](x.shape[1],x.shape[2],cfg['latent_dim']).to(device)
    model.load_state_dict(fitted);model.eval()
    with torch.no_grad():
        return torch.cat([((model(b)-b)**2).mean(dim=(1,2)) for b in torch.from_numpy(x).to(device).split(cfg['batch_size'])]).cpu().numpy()
