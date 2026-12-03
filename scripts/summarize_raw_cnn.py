"""완료된 원파형 실험의 동일 구간 비교와 경보 점수 분포를 보고서용으로 요약."""
import csv,json
from pathlib import Path
import numpy as np
from src.io import write_csv
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'results/raw_cnn_v1'
assert (p/'COMPLETE').exists(),'실험 완료 후 실행하세요.'
summary=list(csv.DictReader(open(p/'summary.csv',encoding='utf-8-sig')))
subjects=list(csv.DictReader(open(p/'subject_means.csv',encoding='utf-8-sig')))
rows={r['model']:r for r in summary if r['scenario']=='baseline_vs_stress'}
diagnostics=[]
for file in sorted(p.glob('fold_*/S*/seed_*/raw_cnn_scores.csv')):
    rs=list(csv.DictReader(open(file,encoding='utf-8-sig')))
    for split in ('baseline_test','stress','amusement'):
        selected=[r for r in rs if r['split']==split];values=np.array([float(r['score']) for r in selected]);threshold=float(selected[0]['threshold'])
        diagnostics.append({'fold':file.parts[-4],'subject':file.parts[-3],'seed':file.parts[-2],'split':split,'windows':len(values),
            'median':float(np.median(values)),'q95':float(np.quantile(values,.95)),'max':float(values.max()),'threshold':threshold,'alarm_rate':float(np.mean(values>threshold))})
write_csv(p/'score_diagnostics.csv',diagnostics)
checks=[json.loads(f.read_text()) for f in p.glob('fold_*/verification.json')]
assert len(checks)==5 and all(c['passed'] for c in checks)
lines=['# 원파형 CNN Autoencoder 후속 실험 결과','', '## 수행한 비교','',
'기존 특징 기반 7모델에 센서별 원파형 CNN Autoencoder 1개를 추가했다. 모든 비교는 같은 5개 피험자 분할, 같은 시험 시각의 60초 구간에서 수행했다. 9명 정상 학습, 3명 정상 검증·보정, 3명 시험을 반복하여 총 15명이 한 번씩 시험에 등장한다. 원파형 모델은 3개 seed씩 총 15번 새로 학습했고, 기존 모델은 저장된 점수로 동일 구간 지표를 재계산했다.', '',
f"시험 후보 {sum(c['test_reference_windows'] for c in checks)}개 중 {sum(c['test_accepted_windows'] for c in checks)}개를 공통 비교에 사용했다. 겹치는 시간창을 독립 피험자처럼 취급하지 않고, 사람별 seed 평균 후 15명 평균을 냈다.",'','## 정상 대비 스트레스 결과','']
for name,r in sorted(rows.items(),key=lambda item:-float(item[1]['f1_mean'])):
    lines.append(f"- {name}: AUROC {float(r['auroc_mean']):.3f}, 탐지율 {100*float(r['recall_mean']):.1f}%, 정상 오경보율 {100*float(r['baseline_false_alarm_rate_mean']):.1f}%, F1 {float(r['f1_mean']):.3f}.")
raw=rows['raw_cnn'];cnn=rows['cnn']
lines+=['','## 특징 CNN과의 직접 비교','',f"원파형 CNN − 특징 CNN의 평균 차이: AUROC {float(raw['auroc_mean'])-float(cnn['auroc_mean']):+.3f}, F1 {float(raw['f1_mean'])-float(cnn['f1_mean']):+.3f}. 이 값은 고정 설정의 관찰 결과이며 구조 전체의 통계적 우월성을 입증하지 않는다."]
a={r['subject']:r for r in subjects if r['model']=='raw_cnn' and r['scenario']=='baseline_vs_stress'}
b={r['subject']:r for r in subjects if r['model']=='cnn' and r['scenario']=='baseline_vs_stress'}
for metric in ('auroc','f1'):
    delta=np.array([float(a[s][metric])-float(b[s][metric]) for s in sorted(a)])
    lines.append(f"- 사람별 {metric}: 원파형 CNN이 높은 사람 {int((delta>1e-8).sum())}명, 낮은 사람 {int((delta< -1e-8).sum())}명, 동률 {int((abs(delta)<=1e-8).sum())}명.")
lines+=['','## 학습과 결과 해석의 범위','',
'원파형 모델은 센서별 Conv1d 인코더, 공통 32차원 잠재 표현, 센서별 ConvTranspose1d 디코더로 구성된다. 파라미터는 135,870개다. Adam 0.001, batch 32, 최대 30 epochs, patience 6으로 학습했다. 학습 손실은 센서별 유효 샘플 MSE의 평균이다. Validation 앞 절반으로 조기 종료하고 뒤 절반 정상 점수의 95% 분위수로 경보 기준을 고정했다.', '',
'학습 복원 그림에서 느린 신호 수준에 비해 ECG 박동 같은 세밀한 고주파 형태를 충분히 복원하지 못하는 사례가 관찰됐다. 긴 60초의 여러 신호를 작은 공통 벡터로 압축하는 구조의 한계 가능성이 있으며, 이 원인만으로 성능 차이를 확정할 수는 없다. 모든 원파형 CNN이 특징 기반 모델보다 좋거나 나쁘다는 일반 결론을 내릴 수 없다.', '',
'점수가 높고 낮음을 구분하는 AUROC와 실제 경보 기준을 적용한 탐지율/F1은 다르다. score_diagnostics.csv에 사람별 정상·스트레스·즐거움 점수의 중앙값/95% 분위수/최댓값과 임계값을 저장했다. 과도하게 높은 정상 calibration 임계값은 새로운 사람의 스트레스를 놓칠 수 있다. 이 분석 후 Test에 맞춰 임계값을 재조정하지 않았다.', '',
'특징 CNN과 원파형 CNN은 입력뿐 아니라 용량·잠재 차원·최대 epoch·결측 처리 방식도 다르므로 순수한 입력 표현만의 효과를 분리한 실험은 아니다. 기존 Test 결과를 확인한 뒤 설계한 탐색적 확장이며 독립 외부 검증이 아니다. 향후 변경 시 별도 사전 계획과 검증 절차가 필요하다.', '',
'첫 분할 평가에서 기존 CSV의 UTF-8 BOM 읽기 오류로 중단됐다가, 저장된 학습 모델·정상 보정 점수·임계값을 변경하지 않고 재개했다. 원래 코드와 재개 코드 snapshot, RESUME_NOTE.txt를 보존했다. fold_0 runtime.json의 total_seconds는 재개 시도에 걸린 시간이며 최초 학습 시간을 포함하지 않는다. 학습 시간은 seed별 training.json의 fit_seconds로 확인한다.', '',
'검증: 전체 18개 단위 검사 통과 및 다섯 분할의 사람 분리·보정 기준·모델 동결·동일 시험 개수 검사를 통과했다. 근거 파일은 results/raw_cnn_v1/summary.csv, subject_means.csv, score_diagnostics.csv, fold_*/verification.json이다.']
(ROOT/'docs/raw_cnn_results.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:20]))
