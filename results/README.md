# 최종 실험 결과 안내

- `subject_holdout_v2/`: 최초 고정 9/3/3 분할, 특징 기반 7모델 × 3개 seed.
- `subject_cv5_v2/`: 최초 분할을 포함한 5개 사람 분할. 15명의 특징 기반 모델 결과.
- `raw_cnn_v1/`: 원파형 CNN의 5개 분할 × 3개 seed 및 기존 7모델과의 동일 시간창 비교.
- `logs/`: 최종 실험 실행 로그. 중단·재개 과정도 포함합니다.

## 확인 순서

1. `summary.csv`: 사람별 seed 평균 후 피험자 평균 지표.
2. `comparison_baseline_vs_stress.png`: 탐지 성능과 오경보 비교.
3. `subject_means.csv`: 사람마다 성능이 달라지는지 확인.
4. `metrics.csv`: 사람·모델·seed별 상세 결과.
5. `verification.json` 또는 각 `fold_숫자/verification.json`: 데이터 분리 및 산출물 검사.

`raw_cnn_v1/score_diagnostics.csv`는 정상·스트레스·즐거움 점수와 경보 기준을 비교하는 자료입니다. `fold_숫자/seed_숫자/learning.png`는 학습 곡선, `training_reconstruction.png`는 학습용 원파형의 복원 예시입니다.

`config.json`, `scaler.json`, `plan.json`, 모델 파일과 `source/`는 실험 재현에 필요한 기록입니다. `TRAINING_FROZEN`은 해당 실행에서 모델·임계값 확정 이후 Test를 처리했다는 표시이고, `COMPLETE`는 실행 완료 표시입니다. 과거 Test를 본 적이 없다는 의미는 아닙니다.

기존 source snapshot과 설정 파일에 남은 절대 경로·옛 실행 명령은 실행 당시 기록이므로 보존합니다. 현재 실행 명령은 프로젝트 루트 README를 따릅니다. 새 컴퓨터에서 원파형 비교 시 기존 결과 경로가 없으면 현재 프로젝트의 `results/` 아래 같은 이름의 폴더를 찾습니다.

이 폴더에는 최종 보고서에 사용하는 실험을 보관합니다. 초기 시험과 수정 전 결과는 팀 공유 대상에서 제외합니다.
