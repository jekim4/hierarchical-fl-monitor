# logs/ — 제출용 실험 로그

실험 결과는 실행할 때마다 `runs/<실험 ID>/`에 생기며, `runs/`는 저장소에 올리지 않습니다. 보고서와 화면 시연에 쓸 실행 결과만 골라 이 폴더에 복사해 올립니다.

실행 결과 하나의 구조:

| 경로 | 내용 | 형식 설명 |
| --- | --- | --- |
| `logs/index.json`, `initial_model.json`, `clients/`, `rounds/` | 학습 로그 | [FedProx/LOG_FORMAT.md](../FedProx/LOG_FORMAT.md) |
| `logs/assignment.json` | 배정 기록 | [docs/api-log-format.md](../docs/api-log-format.md) |
| `logs/comm.jsonl` | 통신 기록 | [docs/api-log-format.md](../docs/api-log-format.md) |
| `run_config.json`, `result.json` | 실험 설정과 최종 결과 | 위 두 문서 |

정확도는 0~1, 시간은 ms로 저장합니다.
