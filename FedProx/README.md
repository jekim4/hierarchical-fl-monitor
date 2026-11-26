# MNIST 연합학습 및 학습 로그

[FedProx 공개 저장소](https://github.com/litian96/FedProx)의 모델, FedAvg 집계 코드, FedProx 최적화기를 활용한 학습·집계 모듈입니다. MNIST를 6개 클라이언트에 분할하고, CPU에서 클라이언트를 순차 학습한 뒤 모델 파라미터를 집계합니다. 클라이언트별·라운드별 결과는 웹 시스템에서 읽을 수 있도록 JSON으로 저장합니다.

## 현재 구현 범위

- 클라이언트 6개에 대한 비독립·비동일 분포(Non-IID) 데이터 분할
- 분할 시드, 원본 인덱스, 클라이언트별 숫자 분포 저장
- 모든 클라이언트가 같은 글로벌 모델에서 시작하는 순차 로컬 학습
- 학습 표본 수를 가중치로 사용하는 단일 중앙 서버 집계
- 동일한 집계·평가 조건에서 FedAvg와 FedProx 로컬 학습 비교
- 공통 테스트 데이터에 대한 정확도·손실 및 글로벌 모델의 숫자별 정확도 평가
- 중복 정보를 줄인 클라이언트별·라운드별 JSON 로그 저장

이 폴더의 `run_pdf_fedavg.py`는 FedAvg와 FedProx를 하나의 프로세스 안에서 단일 중앙 서버로 실행합니다. 명세의 FedProx 비교(단일 중앙 집계 구조)와 계층형 결과 검증의 기준으로 사용합니다. 엣지 서버 2개를 거치는 계층형 집계와 Flask HTTP 통신은 저장소 최상위의 `run_experiment.py`와 `server/`가 담당합니다. 클라이언트 학습에는 이 폴더의 모델·클라이언트·최적화기·데이터 로더를 그대로 불러 쓰고, 가중 평균 집계는 엣지·중앙 서버(`server/common.py`)에서 수행합니다. 이 폴더의 실행 로그에서는 `edge_id`가 `null`이며, 실행 설정에는 `transport="in_process"`, `http_communication_measured=false`가 기록됩니다.

## 주요 파일

아래 경로는 이 README와 `run_pdf_fedavg.py`가 있는 폴더를 기준으로 합니다.

| 파일·폴더 | 역할 |
|---|---|
| `prepare_mnist_split.py` | MNIST 다운로드 및 클라이언트별 분할 |
| `pdf_mnist_loader.py` | NPZ 로드, 전처리, 분할 정보 검증 |
| `run_pdf_fedavg.py` | 프로젝트 학습 실행 진입점, `--optimizer` 및 `--mu` 옵션 처리 |
| `logged_fedavg.py` | 원본 FedAvg 학습 흐름에 평가·로그 기록 추가 |
| `training_logs.py` | 클라이언트별·라운드별 JSON 기록 |
| `flearn/` | 원본 모델, 클라이언트, 집계 및 학습 코드 |
| `utils/` | 원본 저장소의 보조 코드 |
| `requirements.txt` | CPU용 라이브러리 목록 |
| `data/mnist/` | MNIST 원본, 분할 데이터 및 분할 기록 |
| `runs/` | 실행마다 생성되는 로그·모델·설정 |
| `LOG_FORMAT.md` | JSON 로그 필드와 참조 방식의 상세 설명 |
| `LICENSE`, `UPSTREAM_FEDPROX_LICENSE.txt` | 원본 코드의 라이선스 |

`main.py`, `run_fedavg.sh`, `run_fedprox.sh`는 원본 저장소의 실행 진입점입니다. 이 프로젝트의 NPZ 데이터와 JSON 로그를 사용하는 실행은 `run_pdf_fedavg.py`를 이용합니다.

## 실행 환경 및 설치

기준 환경은 Windows, Python **3.6.13**, TensorFlow **1.10.0**, NumPy **1.14.5**, CPU입니다. 현재 코드는 TensorFlow 1.x API를 사용하므로 이 Python 환경에서 설치·실행합니다.

Anaconda Prompt 또는 Conda가 활성화된 터미널에서 환경을 만듭니다. 이미 `fedprox` 환경을 만들었다면 생성 명령은 생략하고 활성화합니다.

```bash
conda create -n fedprox python=3.6.13 -y
conda activate fedprox
```

이 README가 있는 폴더로 이동한 뒤 설치합니다.

```bash
python -m pip install --upgrade pip==21.3.1 wheel==0.37.1
python -m pip install -r requirements.txt
```

설치된 환경은 다음으로 확인할 수 있습니다.

```bash
python --version
python -c "import tensorflow as tf; import numpy as np; print('TensorFlow:', tf.__version__); print('NumPy:', np.__version__)"
```

VS Code에서도 같은 `fedprox` Conda 환경을 선택해서 실행합니다.

## 빠른 실행

다음 명령은 모두 `run_pdf_fedavg.py`가 있는 폴더에서 실행합니다.

```bash
conda activate fedprox
python prepare_mnist_split.py
python run_pdf_fedavg.py --check-data-only
python run_pdf_fedavg.py --rounds 2
```

첫 번째 Python 명령은 원본 MNIST가 없으면 다운로드하고, 기본 설정으로 분할 파일을 생성합니다. 처음 다운로드할 때 인터넷 연결이 필요합니다. 이미 올바른 분할 파일이 있다면 데이터 준비 명령은 생략할 수 있습니다.

데이터 검사가 통과하면 클라이언트마다 `x=(1200, 784)`, `y=(1200,)`, 공통 테스트 데이터는 `x=(10000, 784)`, `y=(10000,)`가 표시됩니다. 학습 종료 후 터미널의 `Results:`에 결과 폴더가 출력됩니다.

## 데이터 분할

기본 시드는 `42`, 클라이언트당 학습 표본 수는 `1,200`개입니다.

| 클라이언트 | 보유 숫자 | 숫자별 표본 수 | 클라이언트당 합계 |
|---|---|---|---|
| C1, C4 | 0, 1, 2 | 각 400개 | 1,200개 |
| C2, C5 | 3, 4, 5 | 각 400개 | 1,200개 |
| C3, C6 | 6, 7, 8, 9 | 각 300개 | 1,200개 |

공식 MNIST 학습 데이터 60,000개 중 총 7,200개를 사용하며, 클라이언트 사이에 같은 원본 학습 인덱스가 중복되지 않습니다. 나머지 52,800개는 이 기본 실험에서 사용하지 않습니다. 공식 테스트 데이터 10,000개는 분할하지 않고 모든 숫자를 포함하는 공통 평가용으로 사용합니다.

| 생성 경로 | 내용 |
|---|---|
| `data/mnist/raw/mnist.npz` | 다운로드한 원본 데이터 |
| `data/mnist/project_split_seed42_n1200/C1.npz` ~ `C6.npz` | 각 클라이언트의 학습 데이터 |
| `data/mnist/project_split_seed42_n1200/common_test.npz` | 공통 테스트 데이터 |
| `data/mnist/project_split_seed42_n1200/split_manifest.json` | 분할 시드, 원본 인덱스, 표본 수, 분포, 원본 해시 |
| `data/mnist/project_split_seed42_n1200/distribution.csv` | 클라이언트별 숫자 분포 |

이미지는 파일에 `uint8`의 `28×28` 형태로 저장합니다. 학습 시 `784`차원 `float32` 벡터로 펼치고 `255`로 나누며, 라벨은 `int64`로 변환합니다.

분할 설정을 명시하려면 다음처럼 실행합니다.

```bash
python prepare_mnist_split.py --seed 42 --samples-per-client 1200
```

같은 원본 데이터와 같은 분할 설정을 사용하면 같은 인덱스 분할을 생성합니다. 같은 출력 경로로 다시 실행하면 기존 분할 파일을 덮어씁니다.

## 학습 모델과 라운드

모델은 원본 저장소의 `flearn/models/mnist/mclr.py`에 있는 다중 클래스 로지스틱 회귀입니다. 입력 784개에서 숫자 10개를 분류하는 단일 선형 계층이며, 학습 파라미터 수는 가중치 7,840개와 편향 10개를 합한 **7,850개**입니다.

한 라운드는 다음 순서로 진행됩니다.

1. 라운드 시작 시점의 글로벌 파라미터를 각 클라이언트 모델에 적용합니다.
2. 클라이언트 6개를 순차적으로 로컬 학습하고 평가합니다.
3. 클라이언트별 학습 표본 수를 가중치로 파라미터를 평균 냅니다.
4. 집계된 글로벌 모델을 공통 테스트 데이터로 평가하고 결과를 저장합니다.

클라이언트의 학습 결과를 다음 클라이언트의 초기 모델로 이어서 사용하지 않습니다. 같은 라운드의 모든 클라이언트는 동일한 글로벌 모델에서 출발합니다. 현재는 모두 표본 수가 같아서 가중 평균이 단순 평균과 같습니다.

`epoch`는 클라이언트가 자신의 학습 데이터를 한 번 순회하는 단위이고, `round`는 로컬 학습과 글로벌 집계를 한 번 수행하는 단위입니다. 예를 들어 20라운드에서 로컬 epoch가 1이면 각 클라이언트는 총 20 epoch를 학습합니다.

```bash
python run_pdf_fedavg.py --rounds 20 --epochs 1 --batch-size 64 --learning-rate 0.01 --seed 42
```

| 옵션 | 기본값 | 의미 |
|---|---|---|
| `--optimizer` | `fedavg` | 로컬 학습 방식 선택 (`fedavg` 또는 `fedprox`) |
| `--mu` | `0.0` | FedProx 근접항의 강도. 0 이상의 유한값 |
| `--rounds` | `2` | 글로벌 집계 라운드 수 |
| `--epochs` | `1` | 라운드당 클라이언트의 로컬 epoch 수 |
| `--batch-size` | `64` | 로컬 미니배치 크기 |
| `--learning-rate` | `0.01` | 로컬 학습률 |
| `--seed` | `42` | 학습 시드 |
| `--data-dir` | `data/mnist/project_split_seed42_n1200` | 준비된 분할 데이터 폴더 |
| `--output` | `runs/pdf_fedavg_<실행 식별자>` | 실행 결과 폴더 |
| `--experiment-id` | 실행마다 자동 생성 | 로그에 기록할 실험 ID |
| `--check-data-only` | 지정하지 않음 | 데이터 검증만 수행 |

현재 실행에서는 매 라운드 클라이언트 6개가 모두 참여하고 탈락률은 0입니다. 클라이언트 실행 순서는 라운드에 따라 달라질 수 있습니다. 데이터 분할용 시드와 학습용 시드는 별개이므로, 학습 명령의 `--seed`를 바꿔도 기존 데이터 분할은 바뀌지 않습니다.

출력 폴더를 지정하려면 다음처럼 실행합니다. 지정 경로는 새 경로이거나 비어 있는 폴더여야 합니다.

```bash
python run_pdf_fedavg.py --rounds 2 --output runs/demo_01
```

### FedAvg와 FedProx 비교

두 방식은 같은 단일 중앙 서버에서 클라이언트를 순차 학습하고, 학습 표본 수로 가중 평균합니다. FedAvg는 기본 SGD를 사용합니다. FedProx는 라운드 시작 시점의 글로벌 모델을 기준으로 로컬 모델이 멀어질수록 커지는 근접항을 추가합니다.

아래 명령은 같은 데이터 분할, 학습 시드, 라운드 수, 로컬 epoch, 배치 크기, 학습률로 두 방식을 각각 실행합니다.

```bash
python run_pdf_fedavg.py --optimizer fedavg --rounds 2 --seed 42
python run_pdf_fedavg.py --optimizer fedprox --mu 0.01 --rounds 2 --seed 42
```

`--mu`는 FedProx 근접항의 강도입니다. 기본값 `0.0`에서는 근접항이 0이 되므로 같은 조건에서 FedAvg와 결과가 일치하는지 확인할 수 있습니다. 근접항의 효과를 비교할 때는 `0.01`과 같은 양수를 지정합니다.

FedProx 실행에서도 상속한 초기화 메시지 `Using Federated avg to Train`이 출력됩니다. 실제 실행 방식과 근접항 계수는 각 결과 폴더의 `run_config.json`에 기록된 `optimizer`와 `mu`에서 확인합니다. 두 방식의 라운드별 성능을 비교할 때는 `logs/rounds/`의 `global_model_metrics`를 사용합니다.

## 실행 결과와 웹 연동

기본 결과 폴더는 `runs/` 아래에 실행마다 새로 생성됩니다.

| 결과 폴더 내부 경로 | 내용 |
|---|---|
| `run_config.json` | 학습 방식(`optimizer`, `mu`), 학습 설정, 전처리, 데이터 분할 정보, 실행 방식 |
| `result.json` | 완료 라운드 수 및 최종 결과 파일의 경로 |
| `final_model.npz` | 집계된 최종 모델 파라미터 |
| `logs/index.json` | 실행 상태, 로그 파일 목록, 공통 평가 데이터 정보 |
| `logs/initial_model.json` | 학습 전 글로벌 모델 평가, 모델 버전 0 |
| `logs/clients/C1.json` ~ `C6.json` | 클라이언트별 고정 정보와 라운드별 `records` |
| `logs/rounds/round_0001.json` 등 | 집계 후 글로벌 성능, 시간, 클라이언트 기록 참조 |

로그는 UTF-8 JSON이며 스키마 버전은 `2`입니다. 정확도는 `0~1`, 소요 시간은 `ms`, 시각은 UTC의 ISO 8601 문자열로 저장합니다. 웹에서 백분율로 표시할 때는 정확도에 100을 곱합니다.

숫자 분포와 학습 표본 수는 클라이언트 파일의 고정 정보에 한 번 저장합니다. 학습 방식·근접항 계수·학습률·epoch·배치 크기는 `run_config.json`에 저장하고, 매 라운드 달라지는 손실·정확도·소요 시간은 각 클라이언트의 `records`에 추가합니다.

웹에서 읽는 순서는 다음과 같습니다.

1. 선택한 실행의 `logs/index.json`을 읽습니다.
2. 클라이언트를 선택하면 `client_logs`가 가리키는 파일의 `records`를 읽습니다.
3. 라운드를 선택하면 `round_logs`가 가리키는 파일을 읽습니다.
4. 해당 라운드의 `client_record_refs`에 있는 `client_id`, `record_index`로 클라이언트 기록을 연결합니다. `record_index`는 0부터 시작합니다.

`index.json`의 로그 경로와 라운드의 `input_metrics_ref`는 `logs/` 기준 상대 경로입니다. `result.json`의 경로는 해당 실행 결과 폴더 기준입니다. 최종 정확도·손실은 `result.json`의 `final_round_file`이 가리키는 파일에서 `global_model_metrics`를 읽습니다.

클라이언트의 `train_loss`는 로컬 학습 완료 후 해당 클라이언트의 전체 학습 데이터로 평가한 손실입니다. `local_training_ms`는 로컬 학습 구간만 측정하며, `model_load_ms`는 메모리에서 파라미터를 적용하는 시간입니다. 이 값들은 HTTP 통신 지연 시간이 아닙니다.

상세 필드 정의는 [LOG_FORMAT.md](LOG_FORMAT.md)를 참고합니다. 웹 담당자에게 공유할 대표 결과는 실행 폴더 하나를 `example_run/` 같은 별도 폴더에 복사해서 전달할 수 있습니다.

## 저장소에 포함할 파일

코드, 라이브러리 목록, 문서, 라이선스, `split_manifest.json`, `distribution.csv`를 함께 관리합니다. MNIST 이미지 파일과 반복 실행 결과인 `runs/`, Python 캐시는 `.gitignore`로 제외합니다.

`data/` 전체를 제외하면 데이터 분할 기록과 원본 데이터 생성 코드까지 빠질 수 있으므로 파일·하위 경로를 지정해 제외합니다. 기존 FedProx 폴더를 팀 저장소에 복사할 때는 기존 `.git` 폴더를 복사하지 않고, 팀 저장소의 Git 기록을 사용합니다.

## 공개 코드 활용 및 출처

- 원본 저장소: [litian96/FedProx](https://github.com/litian96/FedProx)
- 재사용한 구성: MNIST 모델, 클라이언트 로컬 학습, FedAvg 서버 기반 클래스, 표본 수 기반 집계, FedProx 최적화기
- 프로젝트에서 추가한 구성: MNIST 분할·검증, NPZ 연결, 실행 스크립트, 클라이언트별·라운드별 JSON 로그
- MNIST 원본 파일: [TensorFlow Keras MNIST 배포 파일](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)

원본 FedProx 코드는 MIT 라이선스이며 저작권 표시는 `Copyright (c) 2019. Tian Li.`입니다. 원본 코드를 공유할 때 `LICENSE`, `UPSTREAM_FEDPROX_LICENSE.txt`와 코드에 있는 원본 저작권·라이선스 표시를 유지합니다.
