"""센서별 원파형 CNN AE. 분할 내부 처리, Train 통계, 결측 마스킹."""
import pickle
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .multisensor import SENSORS, KNOWN_BAD, segments, process_signal

KEYS=[site+'_'+sensor for site,sensor,_,_ in SENSORS]
CHANNELS=[3 if sensor=='ACC' else 1 for _,sensor,_,_ in SENSORS]
LENGTHS=[60*fs for _,_,_,fs in SENSORS]


def extract(path,cfg,role):
    with open(path,'rb') as f:d=pickle.load(f,encoding='latin1')
    subject=path.stem; blocks=[]
    for split,start,stop in segments(np.asarray(d['label']),cfg,role):
        signals=[]
        for key,(site,sensor,orig_fs,fs),channels in zip(KEYS,SENSORS,CHANNELS):
            raw=np.asarray(d['signal'][site][sensor][start*orig_fs:stop*orig_fs])
            if key in KNOWN_BAD.get(subject,{}):
                clean=np.full(((stop-start)*fs,channels),np.nan)
            else:
                clean,_=process_signal(raw,orig_fs,fs,sensor,site)
                # Entirely flat 5-second raw blocks are treated as sensor failure.
                for a in range(0,stop-start,5):
                    chunk=raw[a*orig_fs:(a+5)*orig_fs]
                    if len(chunk) and np.isfinite(chunk).all() and np.ptp(chunk,axis=0).max()<1e-10:
                        clean[a*fs:(a+5)*fs]=np.nan
            signals.append(clean.astype(np.float32))
        blocks.append({'subject':subject,'split':split,'start':start,'stop':stop,'signals':signals})
    return blocks


def fit_scaler(blocks):
    """Only unique training samples, never overlapping window copies or held-out signals."""
    assert blocks and all(b['split']=='train' for b in blocks)
    result=[]
    for j,key in enumerate(KEYS):
        x=np.concatenate([b['signals'][j] for b in blocks])
        coverage=np.isfinite(x).mean(axis=0)
        median=np.nanmedian(x,axis=0);q=np.nanpercentile(x,[25,75],axis=0)
        scale=(q[1]-q[0])/1.349
        keep=(coverage>=.7)&np.isfinite(scale)&(scale>1e-7)
        result.append({'key':key,'median':np.where(keep,median,0).tolist(),
                       'scale':np.where(keep,scale,1).tolist(),'keep':keep.tolist(),
                       'coverage':coverage.tolist()})
    return result


class WaveWindows(torch.utils.data.Dataset):
    def __init__(self,blocks,scaler,cfg,reference):
        self.blocks=blocks;self.scaler=scaler;self.items=[];self.rejected=[]
        for bi,b in enumerate(blocks):
            stride=cfg['train_stride_seconds'] if b['split']=='train' else cfg['eval_stride_seconds']
            allowed=set(reference[(b['subject'],b['split'])])
            for offset in range(0,b['stop']-b['start']-59,stride):
                second=b['start']+offset
                if second not in allowed:continue
                valid=[]
                for j,(_,_,_,fs) in enumerate(SENSORS):
                    v=b['signals'][j][offset*fs:(offset+60)*fs]
                    keep=np.asarray(scaler[j]['keep'])
                    valid.append(float(np.isfinite(v[:,keep]).mean()) if keep.any() else 0.)
                # Equal weight per sensor stream, not per sample rate.
                if np.mean(valid)<.75:
                    self.rejected.append((b['subject'],b['split'],second));continue
                self.items.append((bi,offset))
    def __len__(self):return len(self.items)
    def meta(self,i):
        bi,o=self.items[i];b=self.blocks[bi]
        return b['subject'],b['split'],b['start']+o
    def __getitem__(self,i):
        bi,o=self.items[i];b=self.blocks[bi];xs=[];ms=[]
        for j,(_,_,_,fs) in enumerate(SENSORS):
            v=b['signals'][j][o*fs:(o+60)*fs];s=self.scaler[j]
            mask=np.isfinite(v)&np.asarray(s['keep'])[None,:]
            x=np.where(mask,(v-np.asarray(s['median']))/np.asarray(s['scale']),0).astype(np.float32)
            xs.append(torch.from_numpy(x.T.copy()));ms.append(torch.from_numpy(mask.T.copy()))
        return xs,ms


class FixedPool(nn.Module):
    def forward(self,x):
        # Mean pooling for long streams; duplicate positions for very short streams.
        if x.shape[-1]>=8:
            return torch.stack([v.mean(-1) for v in torch.tensor_split(x,8,dim=-1)],-1)
        idx=torch.arange(8,device=x.device)*x.shape[-1]//8
        return x[:,:,idx]


class RawCNN(nn.Module):
    def __init__(self,latent=32):
        super().__init__()
        self.encoders=nn.ModuleList([nn.Sequential(nn.Conv1d(c,8,9,4,4),nn.ReLU(),
            nn.Conv1d(8,16,9,4,4),nn.ReLU(),nn.Conv1d(16,16,9,4,4),nn.ReLU(),
            FixedPool(),nn.Flatten(),nn.Linear(128,16)) for c in CHANNELS])
        self.fusion=nn.Linear(16*len(KEYS),latent)
        self.expands=nn.ModuleList([nn.Linear(latent,128) for _ in KEYS])
        self.decoders=nn.ModuleList([nn.Sequential(nn.ConvTranspose1d(16,16,8,4,2),nn.ReLU(),
            nn.ConvTranspose1d(16,8,8,4,2),nn.ReLU(),nn.ConvTranspose1d(8,c,8,4,2)) for c in CHANNELS])
    def forward(self,xs):
        z=self.fusion(torch.cat([enc(x) for enc,x in zip(self.encoders,xs)],dim=1))
        outputs=[]
        for x,expand,decoder in zip(xs,self.expands,self.decoders):
            n=x.shape[-1];h=expand(z).reshape(-1,16,8)
            # Integer indexing avoids nondeterministic interpolation backward on CUDA.
            length=(n+63)//64;indices=torch.arange(length,device=h.device)*8//length
            outputs.append(decoder(h[:,:,indices])[:,:,:n])
        return outputs


def errors(outputs,xs,masks):
    values=[];available=[]
    for pred,x,m in zip(outputs,xs,masks):
        count=m.sum((1,2));values.append(((pred-x).square()*m).sum((1,2))/count.clamp_min(1))
        available.append(count>0)
    e=torch.stack(values,1);a=torch.stack(available,1)
    return (e*a).sum(1)/a.sum(1).clamp_min(1)
