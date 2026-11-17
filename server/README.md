# server/ — 중앙·엣지 서버

Flask로 만든 서버와 통신 기록 코드입니다. **담당: B**

| 파일 | 역할 |
| --- | --- |
| `central.py` | 중앙 서버 (포트 5000). 두 엣지 모델을 엣지별 전체 표본 수로 가중 평균 |
| `edge.py` | 엣지 서버 (E1 5001, E2 5002). 담당 클라이언트 모델을 표본 수로 가중 평균해 중앙에 제출 |
| `common.py` | 가중치 전송(npz), 가중 평균, 통신 로그(`comm.jsonl`) 기록 |
| `http_utils.py` | 오류 응답 형식, 제출 요청 검사 |
| `verify_run.py` | 실행 결과 검사: 배정 제약, 모델 버전, 라운드당 통신 17개, 지연 통계 |

서버는 `run_experiment.py`가 자동으로 켜고 끕니다. 따로 띄울 일은 거의 없습니다.

```bash
python -m server.verify_run runs/<실험 ID>
```

API와 로그 형식은 [docs/api-log-format.md](../docs/api-log-format.md)에 정리했습니다.
