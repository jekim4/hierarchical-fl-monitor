# assign/ — 클라이언트 배정

어떤 클라이언트를 어느 엣지에 연결할지 정합니다. **담당: B**

- **선호 기반 (`preference`):** `matching` 패키지의 HospitalResident. 클라이언트를 지원자, 엣지를 병원으로 대응하고, 클라이언트에게 유리한 안정 매칭을 구합니다.
- **무작위 (`random`):** 시드로 클라이언트를 섞은 뒤 엣지별 수용 인원만큼 채웁니다.

공통 규칙
- 엣지별 수용 인원은 3명입니다.
- 선호 순위에는 동점 없이 모든 상대를 포함합니다. 어기면 실행 전에 오류가 납니다.
- 학습 시작 전에 한 번 배정하고, 학습 중에는 바꾸지 않습니다.
- 미배정, 중복 배정, 수용 인원 위반을 검사해 `assignment.json`에 기록합니다.

선호 순위 파일은 [configs/preferences.yaml](../configs/preferences.yaml)입니다. 배정 결과만 빠르게 보려면 다음을 실행합니다.

```bash
python -m assign.assignment --method preference
python -m assign.assignment --method random --seed 42
```

> 배정 방식에 따른 정확도 차이가 작거나 없어도 감점되지 않습니다. 실제로 이 구조에서는 배정을 바꿔도 공동 모델이 같습니다(`tests/test_aggregation.py` 참고). 대신 선호 충족도와 엣지별 숫자 분포의 차이를 비교합니다.
