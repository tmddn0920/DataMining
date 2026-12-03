# WESAD 데이터 준비

1. [공식 WESAD 페이지](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection)에서 ZIP 파일을 다운로드합니다.
2. 프로젝트의 `data/raw/`에 압축을 풉니다.
3. 파일 경로가 `data/raw/WESAD/S2/S2.pkl` 형태인지 확인합니다. `WESAD/WESAD/`처럼 폴더가 중복되지 않도록 합니다.

프로젝트 루트에서 명령으로 압축을 풀 경우:

```bash
mkdir -p data/raw
unzip /다운로드한/경로/WESAD.zip -d data/raw
```

별도의 수작업 전처리는 필요하지 않습니다. 학습 실행 코드가 압축 해제된 데이터에서 필요한 구간을 읽어 전처리합니다. 실행에는 ZIP이 필요하지 않으므로 압축 해제 확인 후 ZIP을 삭제해도 됩니다.

대상은 S2~S17 중 S12를 제외한 15명입니다. 공식 설명과 사람별 메모를 포함해 압축 내용을 그대로 유지하세요. 압축 파일은 약 2.25GB, 압축 해제 데이터는 약 17.58GB입니다. `raw/download_manifest.json`은 기존 다운로드·검증 이력입니다.

데이터와 ZIP은 GitHub에 업로드하지 않습니다. 공식 데이터의 이용 조건을 준수하고 원저자를 인용하세요. Python pickle은 신뢰할 수 있는 공식 파일만 읽습니다.
