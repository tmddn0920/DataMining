"""저장된 산출물에서 사람 분리, 학습 통계, threshold, 완료 여부를 재검증."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from src.multisensor import fit_scaler


def verify(folder):
    cfg=json.loads((folder/'config.json').read_text())
    split=cfg['subject_split'];names=sum(split.values(),[])
    assert len(names)==15 and len(set(names))==15
    assert (folder/'COMPLETE').exists() and (folder/'TRAINING_FROZEN').exists()
    scaler=json.loads((folder/'scaler.json').read_text())
    training=[]
    counts={}
    for role,subjects in split.items():
        allowed={'train':{'train'},'validation':{'validation','calibration'},'test':{'baseline_test','stress','amusement'}}[role]
        for subject in subjects:
            with np.load(folder/subject/'raw_features.npz') as raw:
                assert {k for k in raw.files if not k.endswith('_seconds')}==allowed
                if role=='train':training.append(raw['train'])
                if role=='validation':
                    assert raw['validation_seconds'].max()+cfg['window_seconds'] < raw['calibration_seconds'].min()
            with np.load(folder/subject/'model_input.npz') as data:
                assert all(np.isfinite(data[k]).all() for k in data.files)
                counts[subject]={k:len(data[k]) for k in allowed}
            if role=='test':
                assert (folder/'TRAINING_FROZEN').stat().st_mtime <= (folder/subject/'raw_features.npz').stat().st_mtime
    # 저장한 통계가 실제 Train 9명의 특징만으로 동일하게 재계산되는지 확인.
    recomputed=fit_scaler(np.concatenate(training),scaler['all_features'],cfg)
    assert recomputed==scaler
    metrics=list(csv.DictReader(open(folder/'metrics.csv',encoding='utf-8-sig')))
    assert len(metrics)==3*len(cfg['models'])*len(cfg['seeds'])*2
    for r in metrics:
        assert r['subject'] in split['test']
        t=folder/'models'/('seed_'+r['seed'])
        with np.load(t/(r['model']+'_calibration.npz')) as c:
            expected=float(np.quantile(c['calibration'],cfg['threshold_quantile']))
        assert float(r['threshold'])==expected
        assert (t/(r['model']+'_training.json')).stat().st_mtime <= (folder/'TRAINING_FROZEN').stat().st_mtime
    result={'passed':True,'checks':['disjoint subjects','allowed signal roles','validation-calibration time separation',
            'finite inputs','training-only scaler recomputation','all test rows present','calibration-only thresholds',
            'models frozen before test feature files'],'subjects':split,'window_counts':counts}
    (folder/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);args=p.parse_args()
    print(json.dumps(verify(args.folder),indent=2))
