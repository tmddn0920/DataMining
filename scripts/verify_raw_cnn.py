"""원파형 실행 기록과 동일 시간창 비교를 사후 점검한다."""
import argparse,csv,json
from pathlib import Path
import numpy as np


def verify(folder):
    cfg=json.loads((folder/'config.json').read_text());split=cfg['subject_split']
    assert [len(split[k]) for k in ('train','validation','test')]==[9,3,3]
    assert len(set(sum(split.values(),[])))==15
    assert (folder/'COMPLETE').exists()
    dev=json.loads((folder/'development_windows.json').read_text())
    for k,role in [('train','train'),('validation','validation'),('calibration','validation')]:
        assert dev[k]['windows']
        assert all(s in split[role] and part==k for s,part,t in dev[k]['windows'])
    for s in split['validation']:
        ends=[t+60 for person,k,t in dev['validation']['windows'] if person==s]
        starts=[t for person,k,t in dev['calibration']['windows'] if person==s]
        assert max(ends)<min(starts)
    test=json.loads((folder/'test_windows.json').read_text())
    assert len(test)==9
    assert all(r['subject'] in split['test'] and r['seconds'] and len(r['seconds'])<=r['reference_count'] for r in test)
    freeze=(folder/'TRAINING_FROZEN').stat().st_mtime
    rows=list(csv.DictReader(open(folder/'paired_metrics.csv',encoding='utf-8-sig')))
    assert len(rows)==3*3*2*8
    for seed in cfg['seeds']:
        trial=folder/f'seed_{seed}'
        threshold=float(np.quantile(np.load(trial/'calibration.npy'),cfg['threshold_quantile']))
        timing=json.loads((trial/'training.json').read_text())
        assert threshold==timing['threshold']
        for file in ('model.pt','calibration.npy','training.json'):assert (trial/file).stat().st_mtime<=freeze
        for r in rows:
            if r['model']=='raw_cnn' and int(r['seed'])==seed:assert float(r['threshold'])==threshold
        for r in test:
            file=folder/r['subject']/f'seed_{seed}'/'raw_cnn_scores.csv'
            assert file.stat().st_mtime>=freeze
            score_rows=list(csv.DictReader(open(file,encoding="utf-8-sig")))
            selected=[a for a in score_rows if a['split']==r['split']]
            assert [float(a['start_seconds']) for a in selected]==r['seconds']
            assert np.isfinite([float(a['score']) for a in selected]).all()
    # Each model must be evaluated on the same positive and negative sample counts.
    for s in split['test']:
        for seed in cfg['seeds']:
            for scenario in ('baseline_vs_stress','baseline_amusement_vs_stress'):
                rs=[r for r in rows if r['subject']==s and int(r['seed'])==seed and r['scenario']==scenario]
                assert len(rs)==8
                assert len({int(r['tp'])+int(r['fn']) for r in rs})==1
                assert len({int(r['tn'])+int(r['fp']) for r in rs})==1
    result={'passed':True,'checks':['subject-disjoint 9/3/3','normal-only development windows','validation/calibration time gap','thresholds from normal calibration','weights frozen before test score writes','saved scores match accepted timestamps','all eight models evaluated on same sample counts'],
            'test_reference_windows':sum(r['reference_count'] for r in test),'test_accepted_windows':sum(len(r['seconds']) for r in test)}
    (folder/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();print(json.dumps(verify(a.folder),indent=2))
