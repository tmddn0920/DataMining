"""최초 holdout은 그대로 보존하고 고정된 5개 피험자 그룹을 회전한다.
추가 하이퍼파라미터 탐색 없이 9/3/3 설정을 반복하는 탐색적 견고성 검사.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--initial',type=Path,default=ROOT/'results/subject_holdout_v2')
    p.add_argument('--output',type=Path,default=ROOT/'results/subject_cv5_v2')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    original=json.loads((args.initial/'config.json').read_text())
    if not (args.initial/'COMPLETE').exists():raise ValueError('최초 실험 미완료')
    split=original['subject_split']
    ordered=split['train']+split['validation']+split['test']
    groups=[ordered[i:i+3] for i in range(0,15,3)]
    plan={'purpose':'Exploratory robustness after initial holdout; no hyperparameter tuning',
          'development_subject':'S2 was used during implementation; CV is not a new pristine external test',
          'initial_run_reused':str(args.initial.resolve()),'groups':groups,'folds':[]}
    for fold,test_group in enumerate([4,0,1,2,3]):
        val_group=(test_group-1)%5
        training=sum([g for i,g in enumerate(groups) if i not in (test_group,val_group)],[])
        cfg={**original,'protocol':'exploratory_subject_5fold',
             'subject_split':{'train':training,'validation':groups[val_group],'test':groups[test_group]}}
        path=args.output/f'fold_{fold}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        output=args.initial if fold==0 else args.output/f'fold_{fold}'
        plan['folds'].append({'fold':fold,'config':str(path.resolve()),'output':str(output.resolve()),'split':cfg['subject_split']})
    (args.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    # 다섯 분할의 역할을 미리 고정한다. 점수에 맞춰 사람을 바꾸지 않는다.
    for fold in plan['folds'][1:]:
        print(f"CV fold {fold['fold']} / test {fold['split']['test']}",flush=True)
        with open(args.output/f"fold_{fold['fold']}.log",'w') as log:
            subprocess.run([sys.executable,'-m','scripts.run_multisensor','--config',fold['config'],
                            '--output',fold['output'],'--device','cuda'],check=True,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
    rows=[]
    for fold in plan['folds']:
        output=Path(fold['output'])
        assert (output/'COMPLETE').exists()
        with open(output/'metrics.csv',encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                r['protocol']='exploratory_subject_5fold'
                r['fold']=fold['fold']
                for k in ('seed',):r[k]=int(r[k])
                for k in ('auroc','average_precision','precision','recall','f1','baseline_false_alarm_rate','amusement_alarm_rate'):
                    r[k]=float(r[k])
                rows.append(r)
    from scripts.run_multisensor import aggregate,write_csv
    write_csv(args.output/'metrics.csv',rows)
    aggregate(rows,args.output)
    assert len(rows)==15*7*3*2
    (args.output/'COMPLETE').write_text('5 predefined subject folds, 15 unique held-out subjects, 7 models x 3 seeds. No additional tuning.\n')
    print('교차검증 완료: '+str(args.output),flush=True)


if __name__=='__main__':main()
