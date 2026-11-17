"""실행 결과 폴더의 배정·모델 버전·통신 기록을 검사합니다 (Python 3.6 이상).

    python -m server.verify_run runs/<실험 ID>

검사 항목
- 배정: 미배정·중복·수용 인원 위반 0, 클라이언트 로그의 edge_id = 배정 결과
- 라운드: 완료 상태, 입력 모델 버전 R-1 / 출력 버전 R, 클라이언트 기록 6개가 모두 라운드 R·입력 버전 R-1
- 통신: 라운드마다 기대한 요청이 정확히 한 번씩 성공
  (클라이언트 GET·POST -> 담당 엣지, 엣지 GET·POST -> 중앙, evaluator GET -> 중앙 = 17개)
  각 요청의 model_version도 규칙대로인지 확인 (학습 요청 R-1, 평가 요청 R)
결과는 통과/실패 목록과 엔드포인트별 지연 통계로 출력합니다. 하나라도 실패하면 종료 코드 1.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def expected_requests(assignment):
    """라운드 하나에서 기대하는 (src, dst, method, endpoint) 목록과 버전 오프셋."""
    expected = {}
    for client_id, info in assignment["clients"].items():
        expected[(client_id, info["edge_id"], "GET", "/model")] = -1
        expected[(client_id, info["edge_id"], "POST", "/submit")] = -1
    for edge_id, info in assignment["edges"].items():
        if info["client_ids"]:
            expected[(edge_id, "central", "GET", "/model")] = -1
            expected[(edge_id, "central", "POST", "/submit")] = -1
    expected[("evaluator", "central", "GET", "/model")] = 0
    return expected


def verify(run_dir):
    run_dir = Path(run_dir)
    logs = run_dir / "logs"
    index = load(logs / "index.json")
    config = load(run_dir / "run_config.json")
    assignment = load(logs / "assignment.json")
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    # 배정
    checks = assignment["checks"]
    check("배정: 미배정 0", checks["unassigned_count"] == 0, checks.get("unassigned"))
    check("배정: 중복 배정 0", checks["duplicate_count"] == 0, checks.get("duplicated"))
    over = [e for e, v in assignment["edges"].items() if v["num_clients"] > v["capacity"]]
    check("배정: 수용 인원 위반 0", not over and checks["capacity_violation_count"] == 0, over)
    mismatch = []
    for client_id, path in index["client_logs"].items():
        doc = load(logs / path)
        if doc["edge_id"] != assignment["clients"][client_id]["edge_id"]:
            mismatch.append(client_id)
    check("배정: 클라이언트 로그의 edge_id가 배정 결과와 같음", not mismatch, mismatch)

    # 라운드·모델 버전
    rounds = int(config["num_rounds"])
    check("실행 상태 completed", index["status"] == "completed", index["status"])
    check("완료 라운드 수 = 설정 라운드 수", index["completed_rounds"] == rounds,
          "{} / {}".format(index["completed_rounds"], rounds))
    client_docs = dict((c, load(logs / p)) for c, p in index["client_logs"].items())
    version_problems = []
    for entry in index["round_logs"]:
        r = entry["round"]
        doc = load(logs / entry["file"])
        if doc["status"] != "completed" or doc["input_model_version"] != r - 1 or doc["output_model_version"] != r:
            version_problems.append("라운드 {} 파일: status={}, 버전 {}->{}".format(
                r, doc["status"], doc["input_model_version"], doc["output_model_version"]))
        refs = doc["client_record_refs"]
        if sorted(ref["client_id"] for ref in refs) != sorted(client_docs):
            version_problems.append("라운드 {}: 클라이언트 기록이 6개가 아님".format(r))
        for ref in refs:
            record = client_docs[ref["client_id"]]["records"][ref["record_index"]]
            if record["round"] != r or record["input_model_version"] != r - 1 or record["status"] != "completed":
                version_problems.append("라운드 {} {}: round={}, 입력 버전={}, status={}".format(
                    r, ref["client_id"], record["round"], record["input_model_version"], record["status"]))
    check("모델 버전: 라운드 R은 버전 R-1로 시작해 버전 R을 만듦", not version_problems, version_problems[:5])

    # 통신
    comm = []
    with (logs / "comm.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                comm.append(json.loads(line))
    measured = [c for c in comm if c.get("source") == "measured"]
    expected = expected_requests(assignment)
    comm_problems = []
    by_round = defaultdict(list)
    for record in measured:
        by_round[record["round"]].append(record)
    for r in range(1, rounds + 1):
        seen = Counter((c["src"], c["dst"], c["method"], c["endpoint"]) for c in by_round[r] if c["success"])
        for key, offset in expected.items():
            if seen[key] != 1:
                comm_problems.append("라운드 {} {}: 성공 {}회 (기대 1회)".format(r, key, seen[key]))
        for record in by_round[r]:
            key = (record["src"], record["dst"], record["method"], record["endpoint"])
            if key not in expected:
                comm_problems.append("라운드 {} 예상하지 못한 요청: {}".format(r, key))
            elif record["success"] and record["model_version"] != r + expected[key]:
                comm_problems.append("라운드 {} {}: model_version={} (기대 {})".format(
                    r, key, record["model_version"], r + expected[key]))
    check("통신: 라운드마다 기대한 요청 {}개가 한 번씩 성공하고 버전이 맞음".format(len(expected)),
          not comm_problems, comm_problems[:5])
    total = len(measured)
    success = sum(1 for c in measured if c["success"])
    check("통신: 측정 기록 수 = 라운드 수 x {}".format(len(expected)), total == rounds * len(expected),
          "{} 줄".format(total))

    # 출력
    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print("{} {}{}".format("PASS" if ok else "FAIL", name.ljust(width), "" if ok or not detail else "  -> {}".format(detail)))
    print()
    print("요청 성공률: {}/{} = {:.1%}".format(success, total, success / total if total else 0))
    latency = defaultdict(list)
    for record in measured:
        latency[(record["src"][0] if record["src"] != "evaluator" else "evaluator", record["dst"] if record["dst"] == "central" else "edge",
                 record["method"], record["endpoint"])].append(record["latency_ms"])
    print("{:<36} {:>5} {:>9} {:>9}".format("요청 (보낸 쪽 -> 받는 쪽)", "횟수", "평균 ms", "최대 ms"))
    names = {"C": "클라이언트", "E": "엣지", "evaluator": "evaluator"}
    for key in sorted(latency):
        values = latency[key]
        label = "{} -> {} {} {}".format(names.get(key[0], key[0]), "중앙" if key[1] == "central" else "엣지", key[2], key[3])
        print("{:<36} {:>5} {:>9.2f} {:>9.2f}".format(label, len(values), sum(values) / len(values), max(values)))
    return all(ok for _, ok, _ in results)


def main():
    if len(sys.argv) != 2:
        print("사용법: python -m server.verify_run runs/<실험 ID>")
        sys.exit(2)
    sys.exit(0 if verify(sys.argv[1]) else 1)


if __name__ == "__main__":
    main()
