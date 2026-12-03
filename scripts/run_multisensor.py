"""전 센서 7모델 비교. 사람 단위 9/3/3 분리; 시험 대상 적응 없음."""
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('MPLCONFIGDIR',str(Path('.cache/matplotlib').resolve()))
import argparse
import json
import pickle
import time
import shutil
import hashlib
import subprocess
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.multisensor import extract_subject,fit_scaler,transform_features,SPLITS
from src.experiment import fit_model,evaluate_scores,predict_fitted
from src.io import write_csv

ROOT=Path(__file__).resolve().parents[1]
METRICS=['auroc','average_precision','precision','recall','f1','baseline_false_alarm_rate','amusement_alarm_rate']


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def preview_plot(out, preview, subject):
    keys=[k[:-4] for k in preview if k.endswith('_raw')]
    fig,axes=plt.subplots(len(keys),1,figsize=(12,len(keys)*2.1))
    for ax,key in zip(np.atleast_1d(axes),keys):
        raw=preview[key+'_raw']; clean=preview[key+'_clean']
        ax.plot(np.arange(len(raw))/preview[key+'_raw_fs'],raw,label='Raw',alpha=.5,lw=.8)
        ax.plot(np.arange(len(clean))/preview[key+'_clean_fs'],clean,label='Filtered',lw=.9)
        ax.set(xlabel='Seconds within training segment',ylabel='Sensor units',title=key)
        # 박동 위치를 표시하여 파형과 검출 위치를 확인한다.
        if key+'_peaks' in preview:
            for p in preview[key+'_peaks']:
                ax.axvline(p,alpha=.15,color='black',lw=.5)
        ax.legend(loc='upper right',fontsize=7)
    fig.suptitle(f'{subject}: preprocessing and detected beats (training only)',y=1.0)
    fig.tight_layout();fig.savefig(out/'preprocessing.png',dpi=120);plt.close(fig)


def save_trial(out,name,data,rows,scores,history,fitted):
    out.mkdir(parents=True,exist_ok=True)
    extension='pt' if name in ('mlp','lstm','cnn') else 'pkl'
    with open(out/f'{name}_model.{extension}','wb') as f:
        if extension=='pt':torch.save(fitted,f)
        else:pickle.dump(fitted,f)
    if history:write_csv(out/f'{name}_learning.csv',history)
    write_csv(out/f'{name}_scores.csv',[
        {'split':split,'start_seconds':float(t),'score':float(s),'threshold':rows[0]['threshold'],'alarm':int(s>rows[0]['threshold'])}
        for split,values in scores.items() for t,s in zip(data[split+'_seconds'],values)])


def plot_subject(out, name, data, scores, threshold):
    fig,ax=plt.subplots(figsize=(10,4))
    for split in ('baseline_test','stress','amusement'):
        ax.scatter(data[split+'_seconds']/60,scores[split],s=12,label=split)
    ax.axhline(threshold,color='black',ls='--',label='Normal calibration threshold')
    ax.set(xlabel='Minutes from recording start',ylabel='Anomaly score (model-specific units)',title=name)
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'{name}_scores.png',dpi=130);plt.close(fig)


def aggregate(rows,out):
    summary=[];subject_means=[]
    rng=np.random.default_rng(2026)
    for protocol in sorted({r['protocol'] for r in rows}):
        for model in sorted({r['model'] for r in rows}):
            for scenario in sorted({r['scenario'] for r in rows}):
                chosen=[r for r in rows if r['protocol']==protocol and r['model']==model and r['scenario']==scenario]
                subjects=sorted({r['subject'] for r in chosen})
                if not subjects:continue
                per=[]
                for s in subjects:
                    rs=[r for r in chosen if r['subject']==s]
                    item={'protocol':protocol,'model':model,'scenario':scenario,'subject':s,'seeds':len(rs)}
                    item.update({m:float(np.mean([r[m] for r in rs])) for m in METRICS})
                    subject_means.append(item);per.append(item)
                item={'protocol':protocol,'model':model,'scenario':scenario,'subjects':len(subjects),'seeds':len({r['seed'] for r in chosen})}
                for m in METRICS:
                    values=np.array([r[m] for r in per])
                    boot=values[rng.integers(0,len(values),size=(2000,len(values)))].mean(axis=1)
                    item[m+'_mean']=float(values.mean())
                    item[m+'_subject_sd']=float(values.std(ddof=1)) if len(values)>1 else ''
                    item[m+'_ci_low']=float(np.quantile(boot,.025)) if len(values)>1 else ''
                    item[m+'_ci_high']=float(np.quantile(boot,.975)) if len(values)>1 else ''
                summary.append(item)
    write_csv(out/'summary.csv',summary);write_csv(out/'subject_means.csv',subject_means)
    for scenario in sorted({r['scenario'] for r in rows}):
        fig,axes=plt.subplots(1,3,figsize=(15,5))
        models=sorted({r['model'] for r in summary}); protocols=sorted({r['protocol'] for r in summary})
        for ax,metric,title in zip(axes,['auroc','recall','baseline_false_alarm_rate'],['AUROC (higher is better)','Stress recall (higher is better)','Normal false alarm rate (lower is better)']):
            for k,protocol in enumerate(protocols):
                chosen=[next(r for r in summary if r['protocol']==protocol and r['model']==m and r['scenario']==scenario) for m in models]
                y=np.array([r[metric+'_mean'] for r in chosen])
                ax.bar(np.arange(len(models))+(k-(len(protocols)-1)/2)*.35,y,width=.35,label=protocol)
            ax.set(xticks=np.arange(len(models)),xticklabels=models,ylim=(0,1.05),ylabel='Mean across subjects',title=title)
            ax.tick_params(axis='x',rotation=45);ax.legend(fontsize=7)
        fig.suptitle(scenario+' | 3-seed mean per person, then equal-person average')
        fig.tight_layout();fig.savefig(out/f'comparison_{scenario}.png',dpi=150);plt.close(fig)
    return summary


def main():
    t0=time.perf_counter()
    p=argparse.ArgumentParser(description='사람 단위 9 train / 3 validation / 3 test')
    p.add_argument('--config',type=Path,default=ROOT/'configs/multisensor.json')
    p.add_argument('--output',type=Path,default=ROOT/'results/subject_holdout_v2')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args();cfg=json.loads(args.config.read_text());cfg['device']=args.device
    assert cfg['window_seconds']==60 and cfg['bin_seconds']==5
    split=cfg['subject_split']
    assert [len(split[k]) for k in ('train','validation','test')]==[9,3,3]
    assert len(set(sum(split.values(),[])))==15, '사람 중복!'
    if cfg.get('protocol') == 'subject_disjoint_9_3_3':
        assert 'S2' in split['train'], '개발에 사용한 S2는 최초 최종 시험에서 제외'
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU 접근 불가')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',cfg)
    (out/'environment.txt').write_text(subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True))
    snapshot=out/'source';snapshot.mkdir()
    for file in [Path(__file__),ROOT/'src/multisensor.py',ROOT/'src/experiment.py',ROOT/'src/models.py',ROOT/'src/preprocess.py',ROOT/'src/io.py',args.config]:
        shutil.copy2(file,snapshot/file.name)
    save_json(out/'source_sha256.json',{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.iterdir()})
    raw_by_subject={};prep_times={};feature_names=None
    for role in ('train','validation'):
        for subject in split[role]:
            t=time.perf_counter();folder=out/subject;folder.mkdir()
            print(f'[{role} {subject}] 신호 처리',flush=True)
            raw,audit,preview=extract_subject(ROOT/f'data/raw/WESAD/{subject}/{subject}.pkl',cfg,role)
            if feature_names is None:feature_names=audit['feature_names']
            assert feature_names==audit['feature_names']
            raw_by_subject[subject]=raw
            save_json(folder/'signal_quality.json',audit)
            np.savez_compressed(folder/'raw_features.npz',**raw)
            if preview:preview_plot(folder,preview,subject)
            prep_times[subject]=time.perf_counter()-t
    # 이 시점까지 최종 시험 세 명의 pkl은 열지 않았다.
    train=np.concatenate([raw_by_subject[s]['train'] for s in split['train']])
    scaler=fit_scaler(train,feature_names,cfg);save_json(out/'scaler.json',scaler)
    transformed={}
    for subject,raw in raw_by_subject.items():
        data,quality=transform_features(raw,scaler,cfg);transformed[subject]=data
        save_json(out/subject/'window_quality.json',quality)
        np.savez_compressed(out/subject/'model_input.npz',**data)
    learning={}
    for part,subjects in [('train',split['train']),('validation',split['validation']),('calibration',split['validation'])]:
        learning[part]=np.concatenate([transformed[s][part] for s in subjects])
        learning[part+'_seconds']=np.concatenate([transformed[s][part+'_seconds'] for s in subjects])
    print('선택한 특징:',len(scaler['selected_features']),'학습/검증/보정:',[len(learning[k]) for k in ('train','validation','calibration')],flush=True)
    save_json(out/'split_manifest.json',{'subjects':split,'fit_statistics_subjects':split['train'],
              'early_stopping_subjects':split['validation'],'threshold_calibration_subjects':split['validation'],
              'test_adaptation':False,'feature_count':len(scaler['selected_features']),
              'window_counts':{s:{k:len(v) for k,v in d.items() if not k.endswith('_seconds')} for s,d in transformed.items()}})
    trials=[];fit_total=0
    for seed in cfg['seeds']:
        cfg['seed']=seed
        for model in cfg['models']:
            print(f'[9명 정상 학습 / seed={seed}] {model}',flush=True)
            rows,scores,history,fitted=fit_model(model,learning,cfg)
            trial=out/'models'/f'seed_{seed}'
            save_trial(trial,model,learning,rows,scores,history,fitted)
            timing=rows[0];fit_total+=timing['fit_seconds']
            save_json(trial/f'{model}_training.json',timing)
            np.savez_compressed(trial/f'{model}_calibration.npz',**scores)
            if history:
                fig,ax=plt.subplots(figsize=(7,4))
                for key in ('train_mse','validation_mse'):ax.plot([r['epoch'] for r in history],[r[key] for r in history],label=key)
                ax.set(xlabel='Epoch',ylabel='Weighted feature reconstruction MSE',title=f'{model}, seed {seed}')
                ax.legend();fig.tight_layout();fig.savefig(trial/f'{model}_learning.png',dpi=130);plt.close(fig)
            trials.append((seed,model,timing,scores['calibration']))
    (out/'TRAINING_FROZEN').write_text('All models, preprocessing and thresholds frozen before loading final test subjects.\n')
    # 저장한 모델을 시험 데이터로 다시 학습하거나 기준을 맞추지 않는다.
    all_rows=[]
    for subject in split['test']:
        print(f'[최종 시험 {subject}] 동결된 모델로 추론',flush=True)
        t=time.perf_counter();folder=out/subject;folder.mkdir()
        raw,audit,_=extract_subject(ROOT/f'data/raw/WESAD/{subject}/{subject}.pkl',cfg,'test')
        data,quality=transform_features(raw,scaler,cfg)
        save_json(folder/'signal_quality.json',audit);save_json(folder/'window_quality.json',quality)
        np.savez_compressed(folder/'raw_features.npz',**raw);np.savez_compressed(folder/'model_input.npz',**data)
        prep_times[subject]=time.perf_counter()-t
        for seed,model,timing,calibration in trials:
            cfg['seed']=seed
            path=out/'models'/f'seed_{seed}'
            if model in ('mlp','lstm','cnn'):fitted=torch.load(path/f'{model}_model.pt',map_location='cpu',weights_only=True)
            else:
                with open(path/f'{model}_model.pkl','rb') as f:fitted=pickle.load(f)
            scores={k:predict_fitted(model,fitted,data[k],cfg) for k in ('baseline_test','stress','amusement')}
            scores['calibration']=calibration
            assert all(np.isfinite(v).all() for v in scores.values())
            rows=evaluate_scores(model,scores,cfg,timing)
            assert rows[0]['threshold']==timing['threshold']
            all_rows.extend([{'protocol':'subject_holdout','subject':subject,'seed':seed,**r} for r in rows])
            score_dir=folder/f'seed_{seed}';score_dir.mkdir(exist_ok=True)
            write_csv(score_dir/f'{model}_scores.csv',[{'split':k,'start_seconds':float(t),'score':float(v),
                       'threshold':timing['threshold'],'alarm':int(v>timing['threshold'])} for k in ('baseline_test','stress','amusement') for t,v in zip(data[k+'_seconds'],scores[k])])
            if seed==cfg['seeds'][0]:plot_subject(score_dir,model,data,scores,timing['threshold'])
            write_csv(out/'metrics.csv',all_rows)
    aggregate(all_rows,out)
    save_json(out/'runtime.json',{'total_seconds':time.perf_counter()-t0,'preprocessing_seconds':prep_times,'sum_model_fit_seconds':fit_total,'fit_count':len(trials)})
    (out/'COMPLETE').write_text('9 train + 3 validation + 3 unseen test; 7 models x 3 seeds completed.\n')
    print('완료: '+str(out.resolve()),flush=True)


if __name__=='__main__':main()
