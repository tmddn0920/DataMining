import unittest
import numpy as np
import torch
from src.raw_cnn import RawCNN,CHANNELS,LENGTHS,errors,fit_scaler,KEYS

class RawCNNTests(unittest.TestCase):
    def test_shapes_and_backward_all_sensor_rates(self):
        torch.set_num_threads(2)
        x=[torch.randn(2,c,n) for c,n in zip(CHANNELS,LENGTHS)]
        model=RawCNN();y=model(x)
        self.assertEqual([a.shape for a in x],[a.shape for a in y])
        loss=errors(y,x,[torch.ones_like(a,dtype=torch.bool) for a in x]).mean()
        loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
    def test_loss_is_sensor_balanced_and_ignores_missing(self):
        x=[torch.zeros(1,1,100),torch.zeros(1,1,10)]
        y=[torch.ones_like(x[0]),torch.full_like(x[1],3)]
        masks=[torch.ones_like(a,dtype=torch.bool) for a in x]
        self.assertAlmostEqual(errors(y,x,masks).item(),5.)
        masks[1][:]=False
        self.assertAlmostEqual(errors(y,x,masks).item(),1.)
    def test_scaler_refuses_validation_and_has_known_median(self):
        signals=[np.tile(np.arange(20,dtype=float)[:,None],(1,c)) for c in CHANNELS]
        b={'split':'train','signals':signals}
        scaler=fit_scaler([b]);self.assertEqual(scaler[0]['median'],[9.5])
        with self.assertRaises(AssertionError):fit_scaler([{**b,'split':'validation'}])

    def test_windows_match_reference_and_mask_missing_streams(self):
        from src.raw_cnn import WaveWindows,SENSORS
        signals=[np.ones((70*fs,c),dtype=np.float32) for (_,_,_,fs),c in zip(SENSORS,CHANNELS)]
        signals[0][:]=np.nan
        block={'subject':'S2','split':'train','start':100,'stop':170,'signals':signals}
        scaler=[{'median':[0]*c,'scale':[1]*c,'keep':[True]*c} for c in CHANNELS]
        cfg={'train_stride_seconds':5,'eval_stride_seconds':15}
        dataset=WaveWindows([block],scaler,cfg,{('S2','train'):[100,110]})
        self.assertEqual([dataset.meta(i)[2] for i in range(len(dataset))],[100,110])
        x,m=dataset[0];self.assertTrue((x[0]==0).all());self.assertFalse(m[0].any())
        signals[1][:]=np.nan;signals[2][:]=np.nan
        rejected=WaveWindows([block],scaler,cfg,{('S2','train'):[100,110]})
        self.assertEqual(len(rejected),0);self.assertEqual(len(rejected.rejected),2)
