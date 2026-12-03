# 대시보드 사용성 측정지

## 참가자용 문항

대시보드에서 각 기록을 찾아 답해 주세요. 실험 이름과 화면 항목은 대시보드에 표시되는 영어 이름을 사용합니다.

| 문항 | 찾아볼 기록 |
|---|---|
| 1 | **Preference · FedAvg**의 20라운드에서 전체 시험 정확도는 몇 %인가요? |
| 2 | **Preference · FedAvg**와 **Random · FedAvg**에서 클라이언트 C1은 각각 어느 엣지에 배정되었나요? |
| 3 | **Preference · FedAvg**의 1라운드에서 숫자 **5**의 시험 정확도는 몇 %인가요? |
| 4 | **Random · FedAvg**에서 블로킹 쌍(blocking pairs)은 몇 개인가요? |
| 5 | **Preference · FedAvg**의 1라운드에서 C1이 보낸 `POST /submit` 요청의 모델 버전은 무엇인가요? 그 요청은 성공했나요? |

<details>
<summary>같은 문항을 영어로 보기 · English questions</summary>

1. In **Preference · FedAvg**, what was the global test accuracy at round 20?
2. Which edge received C1 in **Preference · FedAvg**? Which edge received C1 in **Random · FedAvg**?
3. In **Preference · FedAvg**, what was the test accuracy for digit **5** at round 1?
4. How many blocking pairs were there in **Random · FedAvg**?
5. In round 1 of **Preference · FedAvg**, which model version did C1 send in its `POST /submit` request? Did the request succeed?

</details>

## 진행 방법

1. [시연 가이드](dashboard-demo-guide.md)에 따라 대시보드를 엽니다. 참가자가 바뀔 때마다 새로 고친 뒤 **Preference · FedAvg**, **Round 20**, **All nodes**, **Measured**에서 시작합니다. 데이터 출처에 **Project logs**가 표시되는지 확인합니다.
2. 팀원이 아닌 참가자 2명 또는 3명에게 위 문항을 같은 순서로 하나씩 제시합니다. 참가자에게는 문항만 보여 줍니다.
3. 각 문항을 다 읽은 순간부터 최종 답을 말하거나 포기한 순간까지 초 단위로 잽니다. 응답, 정답 여부(O/X), 시간을 한 줄에 기록합니다. 두 값을 묻는 문항은 둘 다 맞아야 O입니다. 포기한 경우에도 X와 그때까지의 시간을 기록합니다.

<details>
<summary>진행자용 정답표 펼치기</summary>

| 문항 | 정답 | 대시보드에서 확인할 곳 |
|---|---|---|
| 1 | 80.44% | 20라운드 상단의 **Global test accuracy** |
| 2 | 선호 기반 E1, 무작위 E2 | 두 실험의 **Hierarchy tree** 또는 **Preference & assignment matrix**에서 C1 확인 |
| 3 | 3.14% (28/892) | 1라운드의 **Training trend & outliers → Global test accuracy by digit** |
| 4 | 3개 | **Preference & assignment matrix → Table → Compare assignments**, 무작위 배정 행의 **Blocking pairs** |
| 5 | 모델 버전 0, 성공(HTTP 200) | 1라운드 **Communication by round → Inspect individual requests and model versions**에서 C1 → E1의 `POST /submit` 행 확인 |

</details>

## 측정 기록

P1, P2, P3은 참가자 식별자입니다. 실제로 참여한 사람의 행만 사용합니다.

| 참가자 | 문항 | 실제 응답 | 정답 여부(O/X) | 시간(초) |
|---|---:|---|---|---:|
| P1 | 1 | | | |
| P1 | 2 | | | |
| P1 | 3 | | | |
| P1 | 4 | | | |
| P1 | 5 | | | |
| P2 | 1 | | | |
| P2 | 2 | | | |
| P2 | 3 | | | |
| P2 | 4 | | | |
| P2 | 5 | | | |
| P3 | 1 | | | |
| P3 | 2 | | | |
| P3 | 3 | | | |
| P3 | 4 | | | |
| P3 | 5 | | | |

측정 후 [최종 보고서 6장](final-report.md#6-웹-모니터링-시스템)에 참가자 수, 정답 수와 전체 시도 수, 정답률, 정답을 찾는 데 걸린 시간의 중앙값(초)을 적습니다. 정답률은 정답 수를 실제 시도 수로 나눈 백분율입니다. 모두 오답이면 시간의 중앙값은 ‘해당 없음’으로 기록합니다.
