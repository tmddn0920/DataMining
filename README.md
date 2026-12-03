# WESAD 생체신호 기반 스트레스 이상 탐지

여러 사람의 **평상시 생체신호만 학습**하여, 처음 보는 사람의 스트레스 구간을 이상 상태로 탐지할 수 있는지 비교하는 데이터마이닝 프로젝트입니다.

## 먼저 읽을 문서

1. [실험 방법](docs/methodology.md): 연구 질문, 데이터 분할, 전처리, 모델, 평가 및 한계
2. [특징 기반 모델 비교](docs/results.md): 전통 모델 4종과 Autoencoder 3종의 결과
3. [원파형 CNN 비교](docs/raw_cnn_results.md): 원파형 CNN 추가 실험과 기존 모델 비교
4. [결과 파일 안내](results/README.md): 그래프, 모델, 점수, 검증 기록 위치

## 프로젝트 구조

```text
configs/          실험 설정
src/              신호 전처리·특징 추출·모델·학습 공통 코드
scripts/          학습·교차검증·결과 검증 실행 명령
tests/           데이터 누수 방지 및 계산 검사
docs/            실험 방법과 결과 해석
data/            WESAD 원본 데이터 및 다운로드 기록
results/         최종 실험 결과와 실행 로그
requirements.txt  필요한 라이브러리
requirements-lock.txt  실행 환경의 설치 버전
```

## 실험 구성

- 데이터: WESAD 15명. 가슴·손목의 ECG, BVP, EDA, 호흡, EMG, 온도, 가속도 사용.
- 사람 단위 분리: **Train 9명 / Validation 3명 / Test 3명**. 시험 그룹을 회전하는 5개 분할 사용.
- 학습: Train의 baseline만 사용. 정상 선택에는 라벨을 사용하므로 완전 무라벨 학습은 아닙니다.
- 검증: Validation 정상 구간의 앞 절반으로 조기 종료, 뒤 절반으로 이상 점수의 95% 분위수 경보 기준 결정.
- 시험: Test의 baseline·stress·amusement 구간. Test 사람의 데이터로 학습 통계나 경보 기준을 보정하지 않습니다.
- 특징 기반: 60초를 5초씩 12칸으로 나누고 43개 후보 특징 추출. PCA, LOF, Isolation Forest, One-Class SVM, MLP/LSTM/CNN Autoencoder 비교.
- 원파형 기반: 센서별 CNN 인코더와 디코더를 사용하여 전처리된 60초 파형을 직접 압축·복원.
- 반복: seed 42·43·44. 먼저 사람별 seed 평균, 이후 15명을 같은 비중으로 평균.

현재 고정 설정에서는 원파형 CNN의 성능이 특징 기반 CNN보다 낮았습니다. 모델·입력·용량이 함께 다르므로 모든 원파형 CNN의 우열로 일반화하지 않습니다. 교차검증과 원파형 비교는 최초 시험 결과 확인 이후의 탐색적 실험입니다.

## 실행 환경

프로젝트 루트에서 실행합니다. 기존 컴퓨터에서는 `.venv/bin/python`을 사용할 수 있습니다. 새 환경에서는 Python 3.12 가상환경을 만들고 의존성을 설치하세요.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

실험 환경은 RTX 5080과 CUDA 13.0용 PyTorch 2.14.1입니다. GPU 실행에는 해당 GPU 및 드라이버와 호환되는 PyTorch 설치가 필요합니다. 실제 사용 버전은 `requirements-lock.txt`와 결과 폴더의 `environment.txt`에 기록되어 있습니다. `.venv`는 컴퓨터별 환경이므로 팀원에게 복사하지 말고 각자 구성합니다.

데이터는 공식 WESAD ZIP을 내려받아 `data/raw/`에 압축을 풀면 됩니다. 최종 경로가 `data/raw/WESAD/S2/S2.pkl` 형태인지 확인하세요. 압축 해제 후 ZIP은 삭제해도 됩니다. 자세한 내용은 [데이터 안내](data/README.md)를 참고하세요.

## 학습과 평가

기존 결과를 덮어쓰지 않도록 출력 폴더에는 **새 이름**을 지정합니다.

```bash
# 특징 기반: 최초 9/3/3 분할의 7모델 학습·평가
python -m scripts.run_multisensor --device cuda --output results/my_holdout

# 특징 기반: 최초 분할을 포함한 5개 사람 분할
python -m scripts.run_crossvalidation --initial results/my_holdout --output results/my_cv

# 원파형 CNN: configs/raw_cnn.json의 comparison_plan에 지정된 5개 분할
python -m scripts.run_raw_cnn --device cuda --output results/my_raw_cnn
```

원파형 실험의 기본 비교 대상은 보관된 `results/subject_cv5_v2/plan.json`입니다. 새 특징 실험과 비교하려면 `configs/raw_cnn.json`의 `comparison_plan`을 `results/my_cv/plan.json`으로 바꿉니다. 기존 모델 점수와 같은 시험 시간창에서 비교하므로 참조하는 특징 실험 결과가 필요합니다.

## 검증

```bash
python -m unittest discover -s tests -v
python -m scripts.verify_experiment results/subject_holdout_v2
python -m scripts.verify_raw_cnn results/raw_cnn_v1/fold_0
```

학습·검증의 사람 분리, 시간 구간 간격, 학습 데이터로만 계산한 통계, 정상 보정 임계값, 동일 시험 구간 등을 검사합니다. 전처리 필터가 미래 샘플도 사용하는 오프라인 분석이며, 실시간 스트레스 탐지 성능으로 해석하지 않습니다.

## 팀 공유

코드·문서와 결과를 공유할 때 `configs`, `src`, `scripts`, `tests`, `docs`, `results`, `README.md`, 의존성 파일을 포함합니다. `.venv`, `.cache`, `__pycache__`는 제외합니다. `archive/`는 개인 보관용이며 GitHub 및 팀 공유 대상에서 제외합니다. 원본 데이터는 크기가 크므로 별도 전달하고 데이터 이용 조건을 준수합니다. 최종 결과 안의 `source`와 `resume_source`는 실행 당시 코드를 보존한 재현성 기록입니다.

## 출처

- WESAD 데이터: https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection
- WESAD 원 논문: https://doi.org/10.1145/3242969.3242985
- 정상 학습 기반 스트레스 탐지 관련 연구: https://doi.org/10.1007/s12652-022-04365-z

관련 연구의 성능을 그대로 재현한 실험은 아닙니다. 데이터의 연구·비상업적 이용 조건을 준수하고 원저자를 인용합니다.

## GitHub에 포함한 결과

최종 비교 그래프는 `docs/figures/`, 요약 지표는 `docs/metrics/`에 있습니다. 원본 데이터, 학습 모델과 전체 실행 산출물, 가상환경, 개인 보관용 `archive/`는 포함하지 않습니다. 저장소를 새로 내려받은 경우 공식 데이터를 준비하고 위 학습 명령으로 실행 산출물을 생성합니다. 원파형 비교를 실행하기 전에 특징 기반 5분할 결과가 필요합니다.
