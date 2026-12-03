"""고정한 5개 피험자 분할에서 원파형 CNN을 학습하고 같은 시간창으로 비교한다."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('MPLCONFIGDIR',os.path.abspath('.cache/matplotlib'))
import argparse,copy,csv,hashlib,json,shutil,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.raw_cnn import extract,fit_scaler,WaveWindows,RawCNN,errors,KEYS
from src.experiment import evaluate_scores
from scripts.run_multisensor import aggregate,write_csv,save_json,plot_subject
ROOT=Path(__file__).resolve().parents[1]


def batches(dataset,cfg,shuffle=False):
    return torch.utils.data.DataLoader(dataset,batch_size=cfg['batch_size'],shuffle=shuffle,num_workers=0,pin_memory=cfg['device']=='cuda')


def move(batch,device):
    return [[v.to(device,non_blocking=True) for v in part] for part in batch]


def score(model,dataset,cfg):
    model.eval();values=[]
    with torch.no_grad():
        for batch in batches(dataset,cfg):
            x,m=move(batch,cfg['device']);values.extend(errors(model(x),x,m).cpu().numpy().tolist())
    a=np.asarray(values)
    if not len(a) or not np.isfinite(a).all():raise ValueError('Invalid or empty scores')
    return a


def train(trainset,valset,calset,cfg,out):
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    model=RawCNN(cfg['latent_dim']).to(cfg['device']);opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    best=float('inf');state=None;stale=0;history=[];t=time.perf_counter()
    for epoch in range(cfg['epochs']):
        model.train();total=0
        for batch in batches(trainset,cfg,True):
            x,m=move(batch,cfg['device']);opt.zero_grad(set_to_none=True)
            loss=errors(model(x),x,m).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();opt.step();total+=loss.item()*len(x[0])
        val=float(score(model,valset,cfg).mean())
        history.append({'epoch':epoch+1,'train_mse':total/len(trainset),'validation_mse':val})
        print(f"seed={cfg['seed']} epoch={epoch+1} train={total/len(trainset):.5f} val={val:.5f}",flush=True)
        if val<best:
            best=val;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=cfg['patience']:break
    model.load_state_dict(state)
    if cfg['device']=='cuda':torch.cuda.synchronize()
    fit_time=time.perf_counter()-t;t=time.perf_counter();cal=score(model,calset,cfg)
    if cfg['device']=='cuda':torch.cuda.synchronize()
    timing={'device':cfg['device'],'fit_seconds':fit_time,'inference_ms_per_window':1000*(time.perf_counter()-t)/len(cal),
            'parameters_or_pca_coefficients':sum(p.numel() for p in model.parameters()),'epochs_run':len(history),
            'threshold':float(np.quantile(cal,cfg['threshold_quantile']))}
    out.mkdir();torch.save(state,out/'model.pt');np.save(out/'calibration.npy',cal)
    save_json(out/'training.json',timing);write_csv(out/'learning.csv',history)
    fig,ax=plt.subplots(figsize=(7,4))
    for k in ('train_mse','validation_mse'):ax.plot([r['epoch'] for r in history],[r[k] for r in history],label=k)
    ax.set(xlabel='Epoch',ylabel='Sensor-balanced masked MSE');ax.legend();fig.tight_layout();fig.savefig(out/'learning.png');plt.close(fig)
    # Training-only reconstruction preview; no test data used to inspect architecture.
    x,m=trainset[0];model.eval()
    with torch.no_grad():
        pred=model([v.unsqueeze(0).to(cfg['device']) for v in x])
    fig,axes=plt.subplots(10,1,figsize=(12,20))
    from src.raw_cnn import SENSORS
    for j,(ax,key) in enumerate(zip(axes,KEYS)):
        fs=SENSORS[j][3];n=5*fs;ticks=np.arange(n)/fs
        actual=x[j][0,:n].numpy().copy();actual[~m[j][0,:n].numpy()]=np.nan
        ax.plot(ticks,actual,label='Normalized input',lw=.7)
        ax.plot(ticks,pred[j][0,0,:n].cpu().numpy(),label='Reconstruction',lw=.7)
        ax.set(title=key,xlabel='Seconds (first training window)',ylabel='Train-scaled units');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'training_reconstruction.png',dpi=100);plt.close(fig)
    return timing


def reference(folder,subjects):
    result={}
    for s in subjects:
        with np.load(folder/s/'model_input.npz') as z:
            for k in z.files:
                if k.endswith('_seconds'):result[(s,k[:-8])]=z[k].tolist()
    return result


def run_fold(entry,cfg,out):
    start=time.perf_counter();out.mkdir(exist_ok=True);ref=Path(entry['output']);split=entry['split']
    if not ref.exists():ref=ROOT/'results'/ref.name
    if not ref.exists():raise FileNotFoundError(f'기존 비교 결과가 필요합니다: {ref}')
    cfg={**cfg,'subject_split':split};save_json(out/'config.json',cfg)
    blocks=[]
    for role in ('train','validation'):
        for s in split[role]:
            print(f"fold={entry['fold']} preprocess {role} {s}",flush=True)
            blocks.extend(extract(ROOT/f'data/raw/WESAD/{s}/{s}.pkl',cfg,role))
    scaler=fit_scaler([b for b in blocks if b['split']=='train'])
    if (out/'scaler.json').exists():assert json.loads((out/'scaler.json').read_text())==scaler
    save_json(out/'scaler.json',scaler)
    refs=reference(ref,split['train']+split['validation'])
    datasets={k:WaveWindows([b for b in blocks if b['split']==k],scaler,cfg,refs) for k in ('train','validation','calibration')}
    manifest={k:{'windows':[d.meta(i) for i in range(len(d))],'rejected':d.rejected} for k,d in datasets.items()}
    save_json(out/'development_windows.json',manifest)
    if any(not len(d) for d in datasets.values()):raise ValueError('Empty partition')
    timings={}
    for seed in cfg['seeds']:
        cfg['seed']=seed;trial=out/f'seed_{seed}'
        if (trial/'training.json').exists():
            assert (trial/'model.pt').exists() and (trial/'calibration.npy').exists()
            timings[seed]=json.loads((trial/'training.json').read_text())
            print(f'Reuse frozen seed {seed}',flush=True)
        else:timings[seed]=train(datasets['train'],datasets['validation'],datasets['calibration'],cfg,trial)
    if not (out/'TRAINING_FROZEN').exists():(out/'TRAINING_FROZEN').write_text('Weights, train-only scaler and normal-only calibration frozen before opening test raw signals.\n')
    # Test files are opened only after all seeds are frozen for this fold.
    del datasets,blocks
    rows=[];paired=[];test_manifest=[]
    for s in split['test']:
        bs=extract(ROOT/f'data/raw/WESAD/{s}/{s}.pkl',cfg,'test');refs=reference(ref,[s])
        ds={k:WaveWindows([b for b in bs if b['split']==k],scaler,cfg,refs) for k in ('baseline_test','stress','amusement')}
        for k,d in ds.items():test_manifest.append({'subject':s,'split':k,'seconds':[d.meta(i)[2] for i in range(len(d))],'rejected':d.rejected,'reference_count':len(refs[(s,k)])})
        for seed in cfg['seeds']:
            cfg['seed']=seed;model=RawCNN(cfg['latent_dim']).to(cfg['device'])
            model.load_state_dict(torch.load(out/f'seed_{seed}/model.pt',map_location=cfg['device'],weights_only=True))
            scores={k:score(model,d,cfg) for k,d in ds.items()};scores['calibration']=np.load(out/f'seed_{seed}/calibration.npy')
            trial=out/s/f'seed_{seed}';trial.mkdir(parents=True,exist_ok=True)
            write_csv(trial/'raw_cnn_scores.csv',[{'split':k,'start_seconds':d.meta(i)[2],'score':float(scores[k][i]),'threshold':timings[seed]['threshold']} for k,d in ds.items() for i in range(len(d))])
            rows.extend([{'protocol':'paired_subject_5fold','fold':entry['fold'],'subject':s,'seed':seed,**r} for r in evaluate_scores('raw_cnn',scores,cfg,timings[seed])])
            if seed==cfg['seeds'][0]:
                times={k+'_seconds':np.array([d.meta(i)[2] for i in range(len(d))]) for k,d in ds.items()}
                plot_subject(trial,'raw_cnn',times,scores,timings[seed]['threshold'])
            # Recompute existing model metrics on EXACTLY the same accepted test windows.
            for name in cfg['models']:
                old=list(csv.DictReader(open(ref/s/f'seed_{seed}'/(name+'_scores.csv'),encoding='utf-8-sig')))
                lookup={(r['split'],float(r['start_seconds'])):float(r['score']) for r in old}
                old_scores={k:np.array([lookup[(k,d.meta(i)[2])] for i in range(len(d))]) for k,d in ds.items()}
                with np.load(ref/'models'/f'seed_{seed}'/(name+'_calibration.npz')) as z:old_scores['calibration']=z['calibration']
                timing=json.loads((ref/'models'/f'seed_{seed}'/(name+'_training.json')).read_text())
                paired.extend([{'protocol':'paired_subject_5fold','fold':entry['fold'],'subject':s,'seed':seed,**r} for r in evaluate_scores(name,old_scores,cfg,timing)])
        del bs,ds
    save_json(out/'test_windows.json',test_manifest);write_csv(out/'raw_metrics.csv',rows);write_csv(out/'paired_metrics.csv',paired+rows)
    save_json(out/'runtime.json',{'total_seconds':time.perf_counter()-start,'sum_model_fit_seconds':sum(t['fit_seconds'] for t in timings.values())})
    (out/'COMPLETE').write_text('Frozen raw-waveform model evaluated; baseline scores matched by subject and timestamp.\n')
    return paired+rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/raw_cnn.json');p.add_argument('--output',type=Path,default=ROOT/'results/raw_cnn_v1');p.add_argument('--device',default='cuda',choices=['cpu','cuda']);p.add_argument('--resume',action='store_true');args=p.parse_args()
    cfg=json.loads(args.config.read_text());cfg['device']=args.device
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    out=args.output;out.mkdir(parents=True,exist_ok=args.resume)
    if args.resume:assert json.loads((out/'config.json').read_text())==cfg
    save_json(out/'config.json',cfg)
    plan=json.loads((ROOT/cfg['comparison_plan']).read_text());save_json(out/'plan.json',plan)
    source=out/('resume_source' if args.resume else 'source');source.mkdir(exist_ok=True)
    for path in [Path(__file__),ROOT/'src/raw_cnn.py',ROOT/'src/multisensor.py',ROOT/'src/experiment.py',ROOT/'scripts/run_multisensor.py',ROOT/'src/preprocess.py',ROOT/'src/io.py']:
        shutil.copy2(path,source/path.name)
    save_json(out/('resume_source_sha256.json' if args.resume else 'source_sha256.json'),{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()})
    import subprocess,sys
    (out/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    rows=[]
    for entry in plan['folds']:
        rows.extend(run_fold(entry,cfg,out/f"fold_{entry['fold']}"));write_csv(out/'metrics.csv',rows)
    aggregate(rows,out);(out/'COMPLETE').write_text('5 folds, 3 seeds, raw CNN + 7 matched feature baselines.\n')
    print('COMPLETE '+str(out),flush=True)

if __name__=='__main__':main()
