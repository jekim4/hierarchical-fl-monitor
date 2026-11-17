# API·로그 형식 설명서

> **상태:** 구현 완료 (`server/`, `assign/`, `run_experiment.py`). 학습 로그는 A의 형식([FedProx/LOG_FORMAT.md](../FedProx/LOG_FORMAT.md))을 그대로 쓰고, 이 문서는 **계층 구조에서 추가된 부분**(서버 API, 배정 로그, 통신 로그)을 설명합니다.
> 선호 순위 값([configs/preferences.yaml](../configs/preferences.yaml))은 아직 예시이며 팀 합의가 필요합니다.

## 1. 실행 구조

| 구성 | 주소 | 프로그램 |
| --- | --- | --- |
| 중앙 서버 | `http://127.0.0.1:5000` | `server/central.py` |
| 엣지 E1 | `http://127.0.0.1:5001` | `server/edge.py --edge-id E1` |
| 엣지 E2 | `http://127.0.0.1:5002` | `server/edge.py --edge-id E2` |
| 클라이언트 6개 | (서버 없음) | `run_experiment.py`가 순서대로 실행 |

`run_experiment.py` 하나가 배정 → 서버 3개 실행 → 라운드 반복 → 서버 종료까지 처리합니다. 주소는 `localhost` 대신 `127.0.0.1`을 씁니다. Windows에서 `localhost`를 쓰면 연결이 느려질 수 있기 때문입니다.

### 한 라운드의 요청 흐름

클라이언트를 C1부터 C6까지 차례로 처리합니다.

1. 클라이언트 → 담당 엣지 `GET /model`. 엣지에 이번 라운드 모델이 없으면 엣지가 중앙에 `GET /model`을 보내 받아 옵니다.
2. 클라이언트가 학습하고, 자기 학습 데이터와 공통 시험 데이터로 평가합니다.
3. 클라이언트 → 담당 엣지 `POST /submit`.
   - 담당 클라이언트가 모두 제출하면 엣지가 표본 수로 가중 평균하고, 중앙에 `POST /submit`을 보냅니다.
   - 두 엣지가 모두 제출하면 중앙이 엣지별 전체 표본 수로 가중 평균합니다.
4. 실행 프로그램(`evaluator`) → 중앙 `GET /model?version=R`로 새 공동 모델을 받아 평가합니다.

**정상 라운드의 통신 기록은 17줄**입니다. 클라이언트 GET 6, 클라이언트 POST 6, 엣지 GET 2, 엣지 POST 2, evaluator GET 1을 더한 값입니다.

### 모델 버전 규칙

초기 모델은 버전 0입니다. **라운드 R은 버전 R-1로 시작해 버전 R을 만듭니다.** 서버는 라운드 R의 제출이 `model_version = R-1`인지 검사해서, 다른 라운드의 모델이 섞이지 않게 합니다.

## 2. API

### `GET /model`: 모델 받기

| 쿼리 | 설명 |
| --- | --- |
| `requester_id` | 요청자 ID. 엣지에는 담당 클라이언트, 중앙에는 엣지만 학습용으로 요청할 수 있습니다 |
| `round` | 학습용. 현재 라운드여야 하며, 버전 `round-1` 모델을 돌려줍니다 |
| `version` | 평가용 (중앙만). 저장된 해당 버전의 모델을 돌려줍니다 |

성공(200) 시 본문은 가중치 바이트이고, 헤더 `X-Round`, `X-Model-Version`에 라운드와 버전이 담깁니다.

### `POST /submit`: 학습한 모델 제출

`multipart/form-data` 형식입니다.

| 항목 | 설명 |
| --- | --- |
| `sender_id` | 제출자 ID |
| `round` | 현재 라운드 |
| `model_version` | 학습을 시작할 때 받은 모델 버전 (= round - 1) |
| `num_samples` | 학습 표본 수. 배정 정보와 같아야 합니다. 엣지가 제출할 때는 담당 클라이언트 합계입니다 |
| `train_loss` | 학습 손실. 클라이언트만 보냅니다 |
| `weights` (파일) | 가중치 바이트 |

성공 응답 예시입니다. 집계를 일으킨 제출이면 `aggregated: true`와 집계 정보가 함께 옵니다.

```json
{"status": "accepted", "round": 3, "aggregated": false}
{"status": "accepted", "round": 3, "aggregated": true, "edge_id": "E2", "edge_aggregation_ms": 0.17, "edge_num_samples": 3600, "central": {"aggregated": true, "model_version": 3, "aggregation_ms": 0.12}}
```

### `GET /status`: 서버 상태

`server_id`, `experiment_id`, `current_round`, `submitted`, `expected`, `finished`를 돌려줍니다. 실행 프로그램이 서버가 켜졌는지 확인할 때 쓰며, 통신 로그에는 남기지 않습니다.

### 오류 응답

본문은 `{"error": "<오류 이름>", "message": "<설명>"}` 형식입니다.

| 상태 코드 | `error` | 상황 |
| --- | --- | --- |
| 400 | `bad_request` | 항목 누락, 형식 오류, 표본 수가 배정 정보와 다름, 파라미터 형태가 다름 |
| 403 | `not_assigned` | 이 서버의 담당이 아닌 요청자 |
| 404 | `not_found` | 없는 모델 버전 (평가용 요청) |
| 409 | `round_mismatch` | 현재 라운드가 아니거나 실험이 끝남 |
| 409 | `version_mismatch` | 모델 버전이 `round - 1`이 아님 |
| 409 | `duplicate_submit` | 같은 라운드에 이미 제출함 |
| 502 | `upstream_failed` | 엣지가 중앙과 통신하지 못함 |

### 가중치 전송 형식

A의 모델(TensorFlow 1.10 로지스틱 회귀)은 파라미터가 NumPy 배열 2개(784×10 가중치, 10 편향)입니다. 이 배열들을 **NumPy npz**(`p0`, `p1`, ...)로 묶어 보냅니다. 받을 때는 `allow_pickle=False`로 읽어, 파일 안에 담긴 코드가 실행되지 않게 합니다. 함수는 `server/common.py`의 `params_to_bytes`, `bytes_to_params`입니다.

## 3. 로그

### 파일 구조

```
runs/<실험 ID>/
├── run_config.json          실험 설정 (A의 항목 + 계층 구조 항목)
├── result.json, final_model.npz, initial_model.npz
├── server_logs/             서버 프로그램 출력 (디버깅용)
└── logs/
    ├── index.json           A의 형식 + assignment_file, comm_log_file
    ├── initial_model.json   A의 형식
    ├── clients/C1.json ~ C6.json   A의 형식 (edge_id 채워짐)
    ├── rounds/round_0001.json ...  A의 형식 (timing에 엣지 집계 시간 추가)
    ├── assignment.json      배정 기록 (이 문서)
    └── comm.jsonl           통신 기록 (이 문서)
```

`runs/`는 실행할 때마다 생기므로 저장소에 올리지 않습니다. 제출할 로그는 골라서 `logs/`에 복사합니다.

### A의 형식에서 달라진 점

| 위치 | 변경 |
| --- | --- |
| `clients/C*.json` 루트의 `edge_id` | `null` 대신 배정된 엣지 |
| `clients/C*.json`의 `records[].edge_id` | 추가 |
| `rounds/round_*.json`의 `timing` | `aggregation_ms`는 중앙 집계 시간. `edge_aggregation_ms: {"E1": ..., "E2": ...}` 추가 |
| `index.json` | `assignment_file`, `comm_log_file` 추가 |
| `run_config.json` | `transport: "http"`, `http_communication_measured: true`, `servers`, `assignment_method`, `log_common_fields` 등 추가 |

### `assignment.json`

학습 전에 한 번 기록합니다. 순위는 1부터 시작하며 1이 가장 선호하는 상대입니다. 무작위 배정도 같은 선호 순위 파일로 순위를 계산하므로, 두 방식의 선호 충족도를 비교할 수 있습니다.

| 항목 | 설명 |
| --- | --- |
| `method`, `seed`, `source` | 배정 방식, 시드, `"config"` |
| `capacities` | 엣지별 수용 인원 |
| `clients.C1.edge_id` | 배정된 엣지 |
| `clients.C1.preference` | 클라이언트가 매긴 엣지 순위 |
| `clients.C1.edge_rank_by_client` | 배정된 엣지가 클라이언트 순위에서 몇 위인지 |
| `clients.C1.client_rank_by_edge` | 배정된 엣지가 이 클라이언트를 몇 위로 매겼는지 |
| `clients.C1.digits`, `num_train_samples`, `digit_counts` | 보유 숫자, 표본 수, 숫자별 표본 수 |
| `edges.E1.preference` | 엣지가 매긴 클라이언트 순위 |
| `edges.E1.client_ids`, `num_clients`, `total_samples`, `digit_counts` | 담당 클라이언트와 엣지 전체 구성 |
| `checks` | `unassigned_count`, `duplicate_count`, `capacity_violation_count`, `passed` |
| `summary` | 1지망 배정 수, 평균 순위 (양측) |

### `comm.jsonl`

한 줄이 요청 하나입니다. **요청을 보낸 쪽이 응답을 받은 뒤** 기록합니다. 클라이언트와 evaluator의 요청은 실행 프로그램이, 엣지 → 중앙 요청은 엣지가 기록합니다.

```json
{"experiment_id": "smoke_pref_2r", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 1, "model_version": 0, "record_type": "request", "source": "measured", "timestamp": "2026-11-17T02:12:42.051Z", "src": "C1", "dst": "E1", "method": "GET", "endpoint": "/model", "latency_ms": 44.552, "success": true, "status_code": 200, "error": null}
```

| 항목 | 설명 |
| --- | --- |
| `experiment_id`, `algorithm`, `assignment`, `seed` | 실험 공통 정보 |
| `round` | 라운드 |
| `model_version` | 주고받은 모델의 버전. 학습 요청은 R-1, evaluator 요청은 R. 실패해서 알 수 없으면 `null` |
| `source` | `measured`(실제 측정) 또는 `injected`(일부러 넣은 시험 기록) |
| `src`, `dst` | `C1`~`C6`, `E1`, `E2`, `central`, `evaluator` |
| `method`, `endpoint` | 예: `GET` `/model` |
| `latency_ms` | 요청부터 응답까지 걸린 시간. 실패하면 실패까지 걸린 시간 |
| `success` | 제한 시간 안에 2xx 응답이면 `true` |
| `status_code`, `error` | HTTP 상태 코드와 오류 이름. 응답이 없으면 `status_code: null`, `error: "connection_error"` 또는 `"timeout"` |

**화면에서 해석할 때 주의할 점**
- **집계를 일으킨 제출:** 응답 전에 엣지 집계, 중앙 제출, 중앙 집계까지 처리되므로 다른 제출보다 지연이 큽니다.
- **라운드 첫 GET:** 엣지가 중앙에서 모델을 받아 오므로 조금 더 걸립니다.
- **기록 순서:** 엣지가 응답하기 전에 자기 요청을 먼저 기록하므로, 파일에서는 `E1 → central` 줄이 `C1 → E1` 줄보다 앞에 나옵니다.

## 4. 설정 파일

- **[configs/experiment.yaml](../configs/experiment.yaml):** 알고리즘(`fedavg`/`fedprox`), μ, 배정 방식(`preference`/`random`), 시드, 라운드 수, 학습 설정, 서버 주소. 명령줄 옵션(`--assignment`, `--algorithm`, `--mu`, `--rounds`, `--seed`, `--experiment-id`)으로 덮어쓸 수 있습니다.
- **[configs/preferences.yaml](../configs/preferences.yaml):** 엣지별 수용 인원과 양측 선호 순위. 동점 없이 모든 상대를 포함해야 하며, 어기면 실행 전에 오류가 납니다.

배정 방식을 비교할 때는 `--assignment`만 바꿉니다. 데이터 분할, 초기 모델(시드로 결정), 학습 설정은 같게 유지됩니다.

## 5. 검증

| 무엇을 | 명령 | 확인 내용 |
| --- | --- | --- |
| 집계 계산 | `python -m unittest tests.test_aggregation -v` | 수작업 계산 예제와 코드 결과 비교, 2단계 평균 = 전체 평균 |
| 서버 API | `python -m unittest tests.test_servers -v` | 오류 코드, 버전 검사, 중앙 연결 실패 시 502와 실패 기록 |
| 실행 결과 | `python -m server.verify_run runs/<실험 ID>` | 배정 제약, 모델 버전, 라운드당 17개 요청, 성공률과 지연 통계 |

**계층 집계와 A의 중앙 집계 비교 (2026-11-17, 2라운드, 시드 42)**

| 항목 | 결과 |
| --- | --- |
| 라운드별 공동 모델 정확도·손실 | 일치 |
| 숫자별 정답 수 | 일치 |
| 최종 파라미터 최대 차이 | 1.9×10⁻⁹ (계산 오차 수준) |
| 선호 기반과 무작위 배정의 최종 모델 차이 | 1.9×10⁻⁹ |

배정을 바꿔도 공동 모델이 같은 이유는 `tests/test_aggregation.py`의 예제를 참고하세요.
