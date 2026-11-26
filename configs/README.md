# configs/ — 설정 파일

실험 조건을 코드 밖의 파일로 관리합니다. 코드를 고치지 않고 조건을 바꾸고, 같은 조건으로 다시 실행하기 위해서입니다.

| 파일 | 내용 |
| --- | --- |
| `experiment.yaml` | 알고리즘(fedavg/fedprox), μ, 배정 방식, 시드, 라운드 수, 학습 설정, 서버 주소 |
| `preferences.yaml` | 엣지별 수용 인원, 클라이언트와 엣지의 선호 순위 (기본 실험에 사용) |
| `experiment_alt_ports.yaml` | `experiment.yaml`과 같고 서버 포트만 5100~5102 (포트 충돌 시 사용) |
| `preferences_alt.yaml` | 재현 검증용 대체 선호 순위 (`--preferences`로 지정). 두 엣지 모두 일부 숫자가 빠지는 배정이 나옴 (E1 = 0~5, E2 = 3~9) |

데이터 분할 목록과 분할 시드는 `FedProx/data/mnist/project_split_seed42_n1200/split_manifest.json`에 있습니다.

> **시드란?** 무작위 결과를 똑같이 재현하기 위한 시작 번호입니다. 배정 방식을 비교할 때는 데이터 분할, 초기 모델, 학습 설정을 동일하게 유지합니다.
