# 학습 로그 형식 (schema_version 2)

모든 파일은 UTF-8 JSON입니다. 정확도는 0~1, 시간은 ms이며,
시각은 Z가 붙은 UTC ISO 8601 문자열입니다.
로그의 측정값은 실제 실행 중 모델을 평가하고 시간을 측정하여 기록합니다.

고정 정보는 파일의 헤더 또는 실행 설정에 한 번만 저장합니다.
각 라운드 기록에는 변하는 지표와 시간, 상태, 모델 버전만 담습니다.

| 고정 정보 | 저장 위치 |
|---|---|
| 에포크 수, 배치 크기, 학습률, 시드, 실행 구조 | run_config.json |
| client_id, edge_id, num_train_samples, digit_counts | 각 클라이언트 JSON 파일의 루트 |
| 공통 시험 데이터 이름, 장수, 숫자별 분포 | logs/index.json의 evaluation |
| 정확도·시간 단위, 클라이언트 파일 경로 | logs/index.json |

## 파일별 역할

| 경로 | 내용 |
|---|---|
| logs/index.json | 실험 ID, 실행 상태, 완료 라운드 수, 로그 파일 위치 |
| logs/initial_model.json | 학습 전 공동 모델 평가, round=0, model_version=0 |
| logs/clients/C1.json ~ C6.json | 해당 클라이언트의 정적 데이터 정보와 records 배열 |
| logs/rounds/round_0001.json 등 | 클라이언트 기록 참조와 집계 후 공동 모델 평가 |

클라이언트 파일 하나의 records에 라운드별 기록이 추가됩니다.
2라운드를 실행하면 각 클라이언트 파일에 기록 2개씩, 합계 12개가 들어갑니다.
라운드 파일은 1번부터 실제 학습 라운드 수만큼 만들어집니다.
공동 모델의 초기 평가는 별도 initial_model.json에만 기록됩니다.

## 클라이언트 파일

루트에 experiment_id, client_id, edge_id, num_train_samples, digit_counts가 있고,
records 배열에 각 로컬 학습 결과가 들어갑니다.

| records의 필드 | 의미 |
|---|---|
| round | 이 로컬 학습이 속한 라운드. 실험·클라이언트 ID는 파일 루트에서 읽음 |
| input_model_version | 로컬 학습을 시작할 때 받은 공동 모델 버전 |
| target_global_model_version | 이 업데이트가 제출될 라운드의 집계 모델 버전 |
| status | completed/failed 상태. 기록이 있으면 해당 라운드에 실행을 시도했다는 뜻 |
| metrics.train_loss | 로컬 학습 완료 후 자신의 전체 학습 데이터에 대한 손실 |
| metrics.train_accuracy | 같은 학습 데이터에 대한 정확도 |
| metrics.common_test_accuracy, common_test_loss | 로컬 학습 완료 모델을 공통 시험 데이터로 평가한 결과 |
| metrics.train_correct_count, common_test_correct_count | 정확도 계산에 사용한 정답 수 |
| timing.model_load_ms | 메모리에서 공동 파라미터를 로컬 모델에 설정한 시간 |
| timing.local_training_ms | 원본 solve_inner()의 실행 시간 |
| timing.evaluation_ms | 로컬 모델의 학습·공통 시험 데이터 평가 시간 |
| timing.duration_ms | 해당 클라이언트의 모델 설정부터 평가 완료까지의 시간 |

train_loss는 마지막 배치 손실이나 에포크 손실의 평균이 아니라,
학습을 마친 모델로 해당 클라이언트의 전체 학습 데이터를 다시 평가한 손실입니다.
common_test 지표는 집계 전 로컬 모델의 지표입니다.
학습 표본 수는 같은 파일의 num_train_samples에서, 공통 시험 표본 수는
index.json의 evaluation.num_samples에서 읽습니다.
현재 에포크 수와 배치 크기는 실행 전체에서 같으므로 run_config.json에만 저장합니다.

## 라운드 파일

| 필드 | 의미 |
|---|---|
| experiment_id, round | 실험과 1부터 시작하는 라운드 번호 |
| input_model_version, output_model_version | 이번 라운드 전후의 공동 모델 버전 |
| client_record_refs | 실제 실행 순서대로 나열한 client_id, record_index 참조 |
| input_metrics_ref | 입력 공동 모델 성능이 저장된 파일. logs 폴더 기준 상대 경로 |
| global_model_metrics | 이번 라운드의 가중 평균이 끝난 공동 모델 평가 |
| global_model_metrics.accuracy, loss | 공통 시험 데이터에 대한 정확도와 손실 |
| global_model_metrics.per_digit.0 등 | 숫자별 정답 수와 정확도. 고정 표본 수는 index.json에서 읽음 |
| timing.aggregation_ms | 원본 aggregate()로 파라미터를 가중 평균한 시간 |
| timing.global_evaluation_ms | 집계 모델 설정과 공통·숫자별 시험 평가 시간 |
| timing.round_duration_ms | 클라이언트 선택 시작부터 집계 모델 평가 완료까지 시간 |

round_duration_ms는 클라이언트 로그 저장 시간을 포함하며,
라운드 종료 파일을 최종 저장하는 시간은 포함하지 않습니다.
공동 모델 버전은 처음 0이고 라운드마다 1씩 증가합니다.
예: round=1이면 input_model_version=0, output_model_version=1입니다.
입력 모델 성능은 첫 라운드이면 initial_model.json, 이후에는 직전 라운드 파일의
global_model_metrics를 읽습니다. 같은 성능을 다음 라운드에 다시 복사하지 않습니다.

## 웹 화면에서 읽는 방법

먼저 index.json을 읽고 client_logs와 round_logs에 적힌 경로를 사용하세요.
해당 경로들은 logs 폴더 기준 상대 경로입니다.
클라이언트를 선택하면 그 파일의 records를 순서대로 그래프로 만들 수 있습니다.
라운드를 선택하면 client_record_refs를 순회합니다. 예를 들어 참조가
{"client_id": "C1", "record_index": 0}이면 index.json의 client_logs.C1에 적힌
파일을 열고 records[0]을 읽으면 됩니다. record_index는 0부터 시작합니다.
이렇게 클라이언트 기록은 클라이언트 파일에만 저장하고 라운드 파일에서는 복제하지 않습니다.
실험·클라이언트 ID는 파일 루트, 라운드는 기록의 round를 이용해 교차 확인할 수 있습니다.

## 최종 결과 참조

result.json은 완료 라운드 수와 final_round_file, final_model_file, log_index를 담습니다.
최종 정확도·손실은 final_round_file이 가리키는 파일의 global_model_metrics에서 읽습니다.
이 경로는 실험 결과 폴더 기준 상대 경로입니다.
schema_version 1의 result.json에 있던 global_test_accuracy와 global_test_loss는 제거했습니다.
최종 수치를 라운드 로그와 중복 저장하지 않기 위한 변경입니다.

## 상태와 현재 실행 범위

status는 running, completed, failed입니다. 처리 중 실패하면 error에 오류 종류와 메시지가 기록되고,
실패한 라운드를 완료 라운드로 세지 않습니다. 아직 실행하지 않은 클라이언트 기록을 만들지 않습니다.
파일은 임시 파일을 완성한 뒤 교체하므로 일반적인 조회 중에 절반만 저장된 JSON을 읽는 일을 줄입니다.

현재는 중앙 FedAvg 한 단계의 프로세스 내부 실행입니다.
edge_id=null은 아직 엣지 배정이 연결되지 않았다는 뜻입니다.
model_load_ms와 local_training_ms는 HTTP 요청 지연이 아닙니다.
run_config.json의 transport=in_process, http_communication_measured=false로 범위를 표시합니다.
실제 Flask 통신의 지연·성공 여부는 서버/API 연결 후 별도 측정해야 합니다.
