# API·로그 형식 설명서 (초안)

> **상태: 팀 검토용 초안.** 아래 "회의에서 정할 것"을 합의하면 이 표시를 지웁니다.
> 이 문서를 기준으로 A는 클라이언트 실행 코드를, B는 서버를, C는 가짜 로그와 화면을 만듭니다.

## 회의에서 정할 것

| # | 안건 | 제안 |
| --- | --- | --- |
| 1 | 라운드 진행 방식 | 요청을 받은 서버가 다음 단계를 바로 처리 (아래 "한 라운드의 요청 흐름") |
| 2 | 모델 버전 규칙 | 라운드 R은 버전 R-1로 시작해 버전 R을 만듦 (초기 모델은 버전 0) |
| 3 | 서버 상태 확인 API | `GET /status` 추가 |
| 4 | 로그 위치 | 실험마다 폴더 분리: `logs/<실험 ID>/` |
| 5 | 통신 로그 작성자 | 요청을 보낸 쪽이 기록 |
| 6 | 통신 실패 시 동작 | 기본 구현은 재시도 없이 실험 중단 |
| 7 | 클라이언트 학습 시드 | 시드·라운드·클라이언트 ID로 정함 (아래 "설정 파일" 참고) |

## 1. 서버 구성

| 서버 | 주소 | 받는 요청 |
| --- | --- | --- |
| 중앙 | `http://127.0.0.1:5000` | 엣지의 요청 |
| 엣지 E1 | `http://127.0.0.1:5001` | 담당 클라이언트의 요청 |
| 엣지 E2 | `http://127.0.0.1:5002` | 담당 클라이언트의 요청 |

클라이언트 6개는 별도 서버 없이 실행 프로그램 하나에서 순서대로 동작합니다. 서버는 실험마다 새로 시작하며, 시작할 때 설정 파일과 배정 결과를 읽습니다.

## 2. 한 라운드의 요청 흐름

클라이언트 실행 프로그램이 C1부터 C6까지 차례로 아래를 반복합니다.

1. **모델 받기:** 클라이언트가 담당 엣지에 `GET /model`을 보냅니다. 엣지에 이번 라운드 모델이 없으면 엣지가 중앙에 `GET /model`을 보내 먼저 받아 옵니다.
2. **학습과 평가:** 클라이언트가 학습하고 공통 시험 데이터로 평가합니다.
3. **제출:** 클라이언트가 담당 엣지에 `POST /submit`을 보냅니다.

제출을 받은 서버는 다음을 처리합니다.

- **엣지:** 담당 클라이언트 3개가 모두 제출하면 가중 평균하고 중앙에 `POST /submit`을 보냅니다.
- **중앙:** 두 엣지가 모두 제출하면 가중 평균과 평가를 하고 다음 라운드로 넘어갑니다.

요청이 모두 끝나면 라운드도 끝난 상태이므로, 따로 기다리는 코드가 필요 없습니다.

**정상 라운드의 통신 기록은 16줄입니다.** 클라이언트 GET 6, 클라이언트 POST 6, 엣지 GET 2, 엣지 POST 2를 더한 값으로, 로그 검증에 사용합니다.

### 모델 버전 규칙

| 시점 | 라운드 | 모델 버전 |
| --- | --- | --- |
| 초기 모델 | 0 | 0 |
| 1라운드 시작 때 받는 모델 | 1 | 0 |
| 1라운드 집계로 만들어진 공동 모델 | 1 | 1 |
| 2라운드 시작 때 받는 모델 | 2 | 1 |

제출할 때의 `model_version`은 **학습을 시작할 때 받은 모델의 버전**입니다. 서버는 라운드 R의 제출에서 `model_version`이 R-1인지 검사합니다.

## 3. API

### `GET /model`: 모델 받기

| 쿼리 파라미터 | 예시 | 설명 |
| --- | --- | --- |
| `requester_id` | `C1` | 요청자 ID (클라이언트 또는 엣지) |
| `round` | `3` | 받으려는 라운드 |

성공(200) 시 본문은 가중치 바이트(`application/octet-stream`)이고, 정보는 응답 헤더에 담습니다.

| 응답 헤더 | 예시 | 설명 |
| --- | --- | --- |
| `X-Round` | `3` | 라운드 |
| `X-Model-Version` | `2` | 이 모델의 버전 |

### `POST /submit`: 학습한 모델 제출

`multipart/form-data` 형식으로 보냅니다. 파일 하나와 입력값 여러 개를 한 요청에 담는 방식입니다.

| 항목 | 종류 | 예시 | 설명 |
| --- | --- | --- | --- |
| `sender_id` | 입력값 | `C1` | 제출자 ID |
| `round` | 입력값 | `3` | 현재 라운드 |
| `model_version` | 입력값 | `2` | 학습을 시작할 때 받은 모델의 버전 |
| `num_samples` | 입력값 | `3000` | 학습 표본 수. 엣지가 제출할 때는 담당 클라이언트 표본 수의 합 |
| `train_loss` | 입력값 | `0.42` | 학습 손실. 클라이언트만 보냄 |
| `weights` | 파일 | | 가중치 바이트 |

입력값은 숫자도 서버에 문자열(`"3"`)로 도착하므로, 서버에서 `int()`, `float()`로 변환합니다.

성공(200) 응답 예시입니다. `aggregated`는 이 제출로 해당 서버의 집계가 끝났는지를 뜻합니다.

```json
{"status": "accepted", "round": 3, "aggregated": false}
```

### `GET /status`: 서버 상태 확인

실행 프로그램이 학습 전에 서버가 켜져 있는지 확인할 때 씁니다.

```json
{"server_id": "E1", "current_round": 3, "submitted": ["C1"], "expected": ["C1", "C2", "C3"]}
```

### 오류 응답

오류는 아래 상태 코드와 JSON 본문으로 돌려줍니다.

```json
{"error": "version_mismatch", "message": "라운드 3은 모델 버전 2여야 하는데 1이 제출됨"}
```

| 상태 코드 | `error` | 상황 |
| --- | --- | --- |
| 400 | `bad_request` | 항목 누락, 값 형식 오류, 표본 수가 배정 정보와 다름 |
| 403 | `not_assigned` | 이 서버의 담당이 아닌 요청자 |
| 409 | `round_mismatch` | 현재 라운드가 아니거나 실험이 이미 끝남 |
| 409 | `version_mismatch` | 모델 버전이 현재 라운드와 맞지 않음 |
| 409 | `duplicate_submit` | 같은 라운드에 이미 제출함 |
| 502 | `upstream_failed` | 엣지가 중앙과 통신하지 못함 |

### 가중치 주고받기

`torch.save`로 만든 바이트를 그대로 전송합니다. 받을 때는 **반드시 `weights_only=True`를 지정합니다.** 이 값이 없으면 파일 안에 담긴 임의의 코드가 실행될 수 있습니다.

```python
import io, requests, torch

# 보내기
buf = io.BytesIO()
torch.save(model.state_dict(), buf)
res = requests.post(
    "http://127.0.0.1:5001/submit",
    data={"sender_id": "C1", "round": 3, "model_version": 2,
          "num_samples": 3000, "train_loss": 0.42},
    files={"weights": ("model.pt", buf.getvalue(), "application/octet-stream")},
    timeout=60,
)

# 받기 (Flask 서버 안에서)
raw = request.files["weights"].read()
state_dict = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
```

## 4. 로그

### 파일 위치

실험 하나당 폴더 하나를 쓰고, 파일은 한 줄이 기록 하나인 JSON Lines 형식입니다.

```
logs/<실험 ID>/train.jsonl    학습·평가 기록
logs/<실험 ID>/assign.jsonl   배정 기록
logs/<실험 ID>/comm.jsonl     통신 기록
```

### 단위와 표기

- 정확도는 0~1, 시간은 ms로 저장합니다.
- 숫자별 값의 키는 문자열 `"0"`~`"9"`입니다. JSON의 키는 항상 문자열이기 때문입니다.
- 값이 없으면 `null`로 적습니다.

### 공통 항목

모든 기록에 들어갑니다.

| 항목 | 예시 | 설명 |
| --- | --- | --- |
| `experiment_id` | `"pref_fedavg_s42"` | 실험 ID |
| `algorithm` | `"fedavg"` | `fedavg` 또는 `fedprox` |
| `assignment` | `"preference"` | `preference`(선호 기반) 또는 `random`(무작위) |
| `seed` | `42` | 시드 |
| `round` | `3` | 라운드 |
| `model_version` | `2` | 모델 버전 (기록 종류별 의미는 아래 표) |
| `record_type` | `"client_train"` | 기록 종류 |
| `source` | `"measured"` | `config`(설정 정보), `measured`(실제 측정값), `injected`(일부러 주입한 시험 기록) |
| `timestamp` | `"2026-11-12T14:03:22.120+09:00"` | 기록 시각 |

### `train.jsonl`

| `record_type` | 언제, 누가 기록 | 라운드 R의 `model_version` |
| --- | --- | --- |
| `global_eval` | 중앙이 집계 후 평가하고 기록. 초기 모델은 라운드 0으로 한 번 기록 | R (만들어진 공동 모델) |
| `client_train` | 실행 프로그램이 클라이언트 학습·평가 후 기록 | R-1 (시작 모델) |
| `round_summary` | 실행 프로그램이 라운드 끝에 기록 | R (만들어진 공동 모델) |

```json
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 3, "model_version": 3, "record_type": "global_eval", "source": "measured", "timestamp": "2026-11-12T14:03:22.120+09:00", "eval_target": "global", "eval_dataset": "test", "accuracy": 0.8123, "loss": 0.6421, "per_digit_accuracy": {"0": 0.95, "1": 0.97, "2": 0.81, "3": 0.78, "4": 0.8, "5": 0.66, "6": 0.88, "7": 0.82, "8": 0.71, "9": 0.72}}
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 3, "model_version": 2, "record_type": "client_train", "source": "measured", "timestamp": "2026-11-12T14:02:41.310+09:00", "client_id": "C1", "edge_id": "E1", "participated": true, "num_samples": 3000, "train_loss": 0.42, "eval_target": "client", "eval_dataset": "test", "accuracy": 0.3011, "loss": 2.104, "per_digit_accuracy": {"0": 0.99, "1": 0.99, "2": 0.98, "3": 0.0, "4": 0.0, "5": 0.0, "6": 0.0, "7": 0.0, "8": 0.0, "9": 0.0}}
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 3, "model_version": 3, "record_type": "round_summary", "source": "measured", "timestamp": "2026-11-12T14:03:22.500+09:00", "duration_ms": 41250.5, "participants": ["C1", "C2", "C3", "C4", "C5", "C6"]}
```

### `assign.jsonl`

학습 시작 전에 한 번만 기록합니다. `round`와 `model_version`은 0이고 `source`는 `config`입니다. 무작위 배정에서도 같은 선호 순위 파일로 순위를 기록해 두 방식을 비교합니다.

| `record_type` | 줄 수 | 내용 |
| --- | --- | --- |
| `client_assignment` | 클라이언트마다 1줄 | 담당 엣지, 양측 순위, 표본 수, 숫자 분포 |
| `edge_assignment` | 엣지마다 1줄 | 담당 클라이언트, 전체 표본 수, 숫자 분포, 선호 순위 |
| `assignment_check` | 1줄 | 미배정, 중복 배정, 수용 인원 위반 수 |

```json
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 0, "model_version": 0, "record_type": "client_assignment", "source": "config", "timestamp": "2026-11-12T13:50:00.000+09:00", "client_id": "C1", "edge_id": "E1", "client_preference": ["E1", "E2"], "edge_rank_by_client": 1, "client_rank_by_edge": 2, "num_samples": 3000, "digit_distribution": {"0": 1000, "1": 1000, "2": 1000}}
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 0, "model_version": 0, "record_type": "edge_assignment", "source": "config", "timestamp": "2026-11-12T13:50:00.000+09:00", "edge_id": "E1", "capacity": 3, "client_ids": ["C1", "C2", "C5"], "edge_preference": ["C3", "C1", "C2", "C6", "C4", "C5"], "num_clients": 3, "total_samples": 9000, "digit_distribution": {"0": 1000, "1": 1000, "2": 1000, "3": 2000, "4": 2000, "5": 2000}}
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 0, "model_version": 0, "record_type": "assignment_check", "source": "config", "timestamp": "2026-11-12T13:50:00.000+09:00", "unassigned_count": 0, "duplicate_count": 0, "capacity_violation_count": 0}
```

### `comm.jsonl`

`record_type`은 항상 `request`입니다. **요청을 보낸 쪽**이 응답을 받은 뒤 기록합니다. 그래야 응답 시간을 잴 수 있고, 서버에 닿지 못한 실패도 남길 수 있습니다. `model_version`은 주고받은 모델의 버전이며, 실패해서 알 수 없으면 `null`입니다.

| 항목 | 설명 |
| --- | --- |
| `src`, `dst` | 보낸 쪽과 받는 쪽 ID |
| `method`, `endpoint` | 예: `GET`, `/model` |
| `latency_ms` | 요청을 보내고 응답을 받기까지 걸린 시간. 응답을 못 받았으면 시간 초과까지 걸린 시간 |
| `success` | 제한 시간 안에 2xx 응답을 받으면 `true` |
| `status_code` | HTTP 상태 코드. 응답을 못 받았으면 `null` |
| `error` | 오류 이름. 성공이면 `null` |

```json
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 3, "model_version": 2, "record_type": "request", "source": "measured", "timestamp": "2026-11-12T14:02:41.450+09:00", "src": "C1", "dst": "E1", "method": "POST", "endpoint": "/submit", "latency_ms": 18.4, "success": true, "status_code": 200, "error": null}
{"experiment_id": "pref_fedavg_s42", "algorithm": "fedavg", "assignment": "preference", "seed": 42, "round": 3, "model_version": 1, "record_type": "request", "source": "injected", "timestamp": "2026-11-12T14:02:42.010+09:00", "src": "C2", "dst": "E1", "method": "POST", "endpoint": "/submit", "latency_ms": 6.2, "success": false, "status_code": 409, "error": "version_mismatch"}
```

**화면에서 해석할 때 주의할 점**

- 집계를 일으킨 제출은 지연이 크게 나옵니다. 응답이 오기 전에 집계, 중앙 제출, 평가까지 처리되기 때문입니다.
- 라운드의 첫 `GET /model`도 엣지가 중앙에서 모델을 받아 오므로 조금 더 걸립니다.
- 로컬 실행에서는 실패가 거의 없을 수 있습니다. 실패 조회 화면을 보여 주려면 잘못된 버전 제출을 일부러 넣고 `source`를 `injected`로 기록합니다. 이 요청은 라운드당 16줄 검증에서 제외합니다.

## 5. 설정 파일

### `configs/<실험 ID>.yaml`

아래 값은 형식을 보여 주기 위한 예시입니다. 실제 값은 A와 함께 정합니다.

```yaml
experiment_id: pref_fedavg_s42
algorithm: fedavg        # fedavg 또는 fedprox
fedprox_mu: 0.01         # fedprox일 때만 사용
assignment: preference   # preference 또는 random
seed: 42

rounds: 20
local_epochs: 1
batch_size: 32
learning_rate: 0.01

split_file: configs/split_s42.json
preferences_file: configs/preferences.yaml
log_dir: logs/pref_fedavg_s42

servers:
  central: http://127.0.0.1:5000
  E1: http://127.0.0.1:5001
  E2: http://127.0.0.1:5002
request_timeout_s: 60
```

FedProx는 클라이언트의 학습 손실 계산만 바뀌므로 API와 로그 형식은 같습니다.

배정 방식을 비교할 때는 `experiment_id`, `assignment`, `log_dir`만 다르게 합니다. 초기 모델은 시드로 같게 만듭니다.

클라이언트 학습 시드는 `(seed, round, client_id)`로 정합니다. 앞 클라이언트의 학습에 이어서 같은 난수를 쓰면 클라이언트 실행 순서에 따라 결과가 달라져, 배정 방식 때문이 아닌 차이가 생길 수 있습니다.

### `configs/preferences.yaml`

순위가 앞설수록 더 선호합니다. 동점 없이 모든 상대를 포함합니다.

```yaml
capacities: {E1: 3, E2: 3}
clients:
  C1: [E1, E2]
  C2: [E1, E2]
  C3: [E2, E1]
  C4: [E2, E1]
  C5: [E1, E2]
  C6: [E2, E1]
edges:
  E1: [C3, C1, C2, C6, C4, C5]
  E2: [C4, C6, C5, C3, C2, C1]
```

위 순위도 예시입니다. 어떤 기준으로 순위를 정할지는 별도로 합의합니다.
