"""최종 시험 독립성, 시간 분할, 보정 데이터 분리, 특징 계산을 검증."""
import json
import unittest
from pathlib import Path
import numpy as np
from src.multisensor import segments,fit_scaler,transform_features,interval_features,repair,local_features
from src.experiment import fit_model

ROOT=Path(__file__).resolve().parents[1]


class SubjectHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'configs/multisensor.json').read_text())

    def test_people_disjoint(self):
        split=self.cfg['subject_split']
        self.assertEqual([len(split[k]) for k in ('train','validation','test')],[9,3,3])
        self.assertEqual(len(set(sum(split.values(),[]))),15)
        self.assertNotIn('S2',split['test'])

    def test_train_never_uses_stress_and_validation_has_no_overlap(self):
        y=np.r_[np.ones(1200*700),np.full(600*700,2)].astype(np.int8)
        train=segments(y,self.cfg,'train')
        self.assertEqual([r[0] for r in train],['train'])
        self.assertLess(train[-1][2],1200)
        val=segments(y,self.cfg,'validation')
        self.assertEqual([r[0] for r in val],['validation','calibration'])
        self.assertLess(val[0][2],val[1][1])

    def test_transform_cannot_fit_test_data(self):
        rng=np.random.default_rng(5)
        names=[f'sensor_{i//3}.f{i}' for i in range(15)]
        train=rng.normal(size=(20,12,15))
        cfg=self.cfg
        state=fit_scaler(train,names,cfg)
        before=json.dumps(state,sort_keys=True)
        raw={'baseline_test':rng.normal(size=(4,12,15)), 'baseline_test_seconds':np.arange(4)*60}
        raw['baseline_test'][0,0,0]=np.nan
        a,_=transform_features(raw,state,cfg)
        raw['baseline_test'][1:]+=10000
        b,_=transform_features(raw,state,cfg)
        self.assertEqual(before,json.dumps(state,sort_keys=True))
        np.testing.assert_array_equal(a['baseline_test'][0],b['baseline_test'][0])
        self.assertEqual(a['baseline_test'][0,0,0],0)

    def test_interval_features_known_rhythm(self):
        beats=np.arange(0,60,.8)
        bpm,sd,rmssd=interval_features(beats,0,60,'ECG')
        self.assertAlmostEqual(bpm,75)
        self.assertLess(sd,1e-8);self.assertLess(rmssd,1e-8)
        rate,variation=interval_features(np.arange(0,60,4.),0,60,'Resp')
        self.assertAlmostEqual(rate,15)
        self.assertAlmostEqual(variation,0)

    def test_cardiac_long_gap_not_invented(self):
        x=np.arange(1000,dtype=float)
        x[100:103]=np.nan;x[200:240]=np.nan
        clean,n=repair(x,250,'ECG')
        self.assertEqual(n,3)
        self.assertTrue(np.isnan(clean[200:240]).all())

    def test_calibration_separate_from_early_stop(self):
        rng=np.random.default_rng(9)
        data={k:rng.normal(size=(10,12,3)).astype(np.float32) for k in ('train','validation','calibration')}
        cfg={**self.cfg,'device':'cpu','seed':42}
        rows,scores,_,fitted=fit_model('pca',data,cfg)
        self.assertAlmostEqual(rows[0]['threshold'],float(np.quantile(scores['calibration'],.95)))
        data['validation']+=100
        second,_,_,fitted2=fit_model('pca',data,cfg)
        self.assertEqual(rows[0]['threshold'],second[0]['threshold'])
        np.testing.assert_array_equal(fitted.components_,fitted2.components_)

    def test_all_classical_models_score_new_samples(self):
        rng=np.random.default_rng(1)
        data={k:rng.normal(size=(20,12,3)).astype(np.float32) for k in ('train','validation','calibration')}
        cfg={**self.cfg,'device':'cpu','seed':42,'iforest_estimators':10}
        for model in ('lof','iforest','ocsvm'):
            rows,scores,_,_=fit_model(model,data,cfg)
            self.assertTrue(np.isfinite(scores['calibration']).all())
            self.assertAlmostEqual(rows[0]['threshold'],float(np.quantile(scores['calibration'],.95)))


if __name__=='__main__':unittest.main()

class ResamplingBoundaryTests(unittest.TestCase):
    def test_constant_temperature_preserves_edges(self):
        from src.multisensor import process_signal
        clean,_=process_signal(np.full((700*30,1),34.0),700,4,'Temp','chest')
        np.testing.assert_allclose(clean,34.0,atol=1e-8)

    def test_acceleration_units_and_edges(self):
        from src.multisensor import process_signal
        clean,_=process_signal(np.full((32*30,3),64.0),32,32,'ACC','wrist')
        np.testing.assert_allclose(clean,1.0,atol=1e-8)
