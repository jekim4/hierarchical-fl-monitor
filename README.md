# hierarchical-fl-monitor

계층적 연합학습 환경을 구현하고, 학습·배정·통신 상태를 웹 화면에서 확인하는 팀 프로젝트입니다.
(Project 1: 계층적 연합학습 환경 구현 및 학습·통신 모니터링 시스템 개발)

## 프로젝트 소개

**연합학습**은 데이터를 한곳에 모으지 않고, 각 클라이언트가 자기 데이터로 학습한 모델만 서버에 보내 하나의 공동 모델로 합치는 방식입니다.
**계층적 연합학습**은 클라이언트와 중앙 서버 사이에 엣지 서버를 두어, 모델을 두 단계로 합칩니다.

```
              중앙 서버 (1개)
              /           \
        엣지 E1           엣지 E2
       /   |   \         /   |   \
    클라이언트 3개     클라이언트 3개
```

어떤 클라이언트가 어느 엣지에 속할지는 배정 기능으로 정합니다. 위 그림의 3개씩 묶음은 엣지별 수용 인원을 나타냅니다.

- **구성:** 한 PC에서 가상 클라이언트 6개, 엣지 서버 2개, 중앙 서버 1개를 실행합니다. GPU 없이 CPU로 진행합니다.
- **데이터:** MNIST 손글씨 숫자. 클라이언트마다 다른 숫자만 갖도록 나눕니다(non-IID). 이미지는 중복되지 않고, 클라이언트별 이미지 수는 같습니다.

| 클라이언트 | 보유 숫자 |
| --- | --- |
| C1, C4 | 0, 1, 2 |
| C2, C5 | 3, 4, 5 |
| C3, C6 | 6, 7, 8, 9 |

**한 라운드의 순서**

1. 중앙 서버 → 엣지 서버 → 클라이언트 순서로 공동 모델을 전달합니다.
2. 클라이언트가 순서대로 한 개씩 학습하고, 결과를 담당 엣지에 제출합니다.
3. 엣지 서버가 표본 수에 비례해 클라이언트 모델을 가중 평균합니다.
4. 중앙 서버가 엣지별 전체 표본 수에 비례해 엣지 모델을 가중 평균합니다.
5. 새 공동 모델을 평가하고 다음 라운드로 넘어갑니다.

**주요 기능**

- Flask REST API로 모델 전달과 제출
- 클라이언트 배정: 선호 순위 기반(`matching` 패키지의 HospitalResident)과 무작위 배정 비교
- FedAvg와 FedProx를 바꿔가며 비교
- 웹 모니터링 화면 6개: 학습 추세, 데이터 분포, 계층 트리, 선호 순위·배정 행렬, 통신 상태, 실험 비교

## 팀 역할

| 담당 | 이름 | 맡은 일 |
| --- | --- | --- |
| A | 최민서 | 학습·집계 |
| B | 김지언 | 서버·배정, 서버·배정 쪽 검증, API·로그 형식 설명서 |
| C | Utkirbek | 모니터링 화면 |

실험·검증과 문서는 세 명이 나누어 맡습니다.

## 폴더 구조

```
hierarchical-fl-monitor/
├── FedProx/           학습과 집계 (공개 FedProx 코드 + 데이터 분할·학습 로그) — A
├── fl/                (현재는 FedProx/ 폴더를 사용)
├── server/            중앙·엣지 Flask 서버, 통신 로그, 실행 결과 검사 — B
├── assign/            클라이언트 배정 (선호 기반, 무작위) — B
├── run_experiment.py  계층적 연합학습 실험 실행 (배정 → 서버 실행 → 라운드 반복)
├── tests/             집계 계산·서버 API 검사
├── experiments/       배정 방식·FedProx μ 비교 보고서 생성 — A·B
├── reports/           비교 보고서 (표·그래프)
├── web/               웹 모니터링 화면 — C
├── configs/           실험 설정, 선호 순위
├── logs/              제출용 실험 로그
└── docs/              설명서와 보고서
```

폴더마다 있는 README.md에 자세한 역할을 적어 두었습니다. API와 로그 형식은 [docs/api-log-format.md](docs/api-log-format.md)와 [FedProx/LOG_FORMAT.md](FedProx/LOG_FORMAT.md)를 참고하세요.

## 실행 방법

학습 코드가 TensorFlow 1.10을 쓰므로 **Python 3.6** 환경이 필요합니다. Anaconda Prompt에서 아래 명령을 실행합니다.

**1. 환경 만들기 (처음 한 번)**

```bash
conda create -n fedprox python=3.6.13 -y
conda activate fedprox
python -m pip install --upgrade pip==21.3.1 wheel==0.37.1
python -m pip install -r requirements.txt
```

**2. MNIST 내려받기와 분할 (처음 한 번)**

```bash
cd FedProx
python prepare_mnist_split.py
cd ..
```

**3. 실험 실행**

```bash
python run_experiment.py --rounds 20                          # 선호 기반 배정, FedAvg
python run_experiment.py --rounds 20 --assignment random      # 무작위 배정
python run_experiment.py --rounds 20 --algorithm fedprox      # FedProx
python run_experiment.py --rounds 20 --preferences configs/preferences_alt.yaml   # 다른 선호 순위
```

`--seed`, `--mu`, `--experiment-id`, `--output-root`로 설정 파일의 값을 덮어쓸 수 있습니다.

결과는 `runs/<실험 ID>/`에 저장됩니다. 실행 중에는 포트 5000~5002를 사용합니다 (다른 프로그램이 쓰고 있으면 아래 "문제 해결" 참고).

**4. 검사**

```bash
python -m server.verify_run runs/<실험 ID>     # 배정 제약·모델 버전·통신 기록 검사
python -m unittest discover -s tests -t .      # 집계 계산·서버 API 테스트
```

**5. 배정 방식 비교 보고서**

```bash
python -m experiments.compare_assignments      # 기본: logs/sample_pref_fedavg_20r vs logs/sample_rand_fedavg_20r
python -m experiments.compare_assignments --preference runs/<ID1> --random runs/<ID2> --out reports/<폴더>
```

결과: [reports/assignment_comparison/comparison.md](reports/assignment_comparison/comparison.md) (선호 충족도·엣지별 숫자 분포·학습 성능·실행 기록 표와 그래프)

**6. FedProx μ 비교 보고서**

`FedProx/run_pdf_fedavg.py`의 단일 중앙 구조에서 학습한 fedavg와 μ=0.01, 0.1, 1의 결과를 비교합니다. μ를 제외한 데이터 분할과 학습 설정은 동일하게 유지합니다.

실행 명령:

```bash
python -m experiments.compare_fedprox_mu --runs logs/sample_central_fedavg logs/sample_fedprox_mu001 logs/sample_fedprox_mu01 logs/sample_fedprox_mu1 # 샘플 로그
python -m experiments.compare_fedprox_mu --runs FedProx/runs/<ID1> FedProx/runs/<ID2> FedProx/runs/<ID3> FedProx/runs/<ID4>
```

결과: [reports/fedprox_mu_comparison/comparison.md](reports/fedprox_mu_comparison/comparison.md) (정확도·손실·숫자별 정확도 비교 표와 그래프)

**7. 웹 모니터링 화면**

저장소 최상위 폴더에서 로컬 웹 서버를 켜고, 브라우저에서 `http://127.0.0.1:8000/web/training-trend.html`을 엽니다.

```bash
python -m http.server 8000 --bind 127.0.0.1    # macOS/Linux는 python3
```

- 화면은 `logs/sample_pref_fedavg_20r`, `logs/sample_rand_fedavg_20r`의 로그를 읽어 표시합니다. 화면의 출처 표시가 **Project logs**이면 실제 로그 폴더를 읽은 것입니다.
- HTML 파일을 더블클릭해 바로 열면 로그 폴더를 읽지 못합니다. 이때는 파일 안에 넣어 둔 같은 실행의 샘플 스냅샷으로 표시되고, 출처 표시는 **Bundled real sample**이 됩니다.
- 화면 언어는 영어입니다. 화면 구성과 시연 순서는 [docs/dashboard-demo-guide.md](docs/dashboard-demo-guide.md)를 참고하세요.
- **사용 기술:** 외부 차트 라이브러리(Chart.js, D3 등) 없이 HTML·CSS·JavaScript와 SVG로 직접 그렸습니다. 인터넷 연결 없이 동작합니다.

## 문제 해결

**"central 서버가 30초 안에 준비되지 않았습니다"**

포트 5000~5002를 다른 프로그램(예: 다른 Flask 앱)이 쓰고 있으면 서버가 시작되지 않습니다. 포트만 5100~5102로 바꾼 설정 파일을 지정합니다. 다른 포트가 필요하면 이 파일의 `servers` 부분을 고칩니다.

```bash
python run_experiment.py --config configs/experiment_alt_ports.yaml --rounds 20
```

**git push·fetch가 인증 오류로 실패할 때**

다른 도구(예: gcloud)가 git 인증 도우미로 등록되어 있으면 GitHub 인증이 실패할 수 있습니다. 명령마다 인증 도우미를 지정해 실행합니다.

```bash
git -c credential.helper= -c credential.helper=manager push origin main
```
