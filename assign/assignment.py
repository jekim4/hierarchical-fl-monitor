"""클라이언트를 엣지 서버에 배정합니다 (Python 3.6 호환).

- preference: matching 패키지의 HospitalResident (클라이언트=지원자, 엣지=병원)
- random: 시드로 섞은 뒤 엣지별 수용 인원만큼 채움

단독 실행으로 결과를 확인할 수 있습니다.
    python -m assign.assignment --method preference
    python -m assign.assignment --method random --seed 42
"""

import argparse
import random
from pathlib import Path

import yaml

METHODS = ("preference", "random")


def load_preferences(path):
    """선호 순위 파일을 읽고 검사합니다. 반환: (clients, edges, capacities)."""
    with Path(path).open(encoding="utf-8") as source:
        data = yaml.safe_load(source)
    clients = {str(k): [str(e) for e in v] for k, v in data["clients"].items()}
    edges = {str(k): [str(c) for c in v] for k, v in data["edges"].items()}
    capacities = {str(k): int(v) for k, v in data["capacities"].items()}
    validate_preferences(clients, edges, capacities)
    return clients, edges, capacities


def validate_preferences(clients, edges, capacities):
    """동점(중복) 없이 모든 상대를 포함하는지, 수용 인원이 충분한지 검사합니다."""
    problems = []
    if set(capacities) != set(edges):
        problems.append("capacities와 edges의 엣지 목록이 다릅니다.")
    for client_id, ranking in clients.items():
        if sorted(ranking) != sorted(edges):
            problems.append("{}의 선호 순위는 모든 엣지를 한 번씩 포함해야 합니다: {}".format(client_id, ranking))
    for edge_id, ranking in edges.items():
        if sorted(ranking) != sorted(clients):
            problems.append("{}의 선호 순위는 모든 클라이언트를 한 번씩 포함해야 합니다: {}".format(edge_id, ranking))
    if any(c < 0 for c in capacities.values()):
        problems.append("수용 인원은 0 이상이어야 합니다.")
    if sum(capacities.values()) < len(clients):
        problems.append("전체 수용 인원({})이 클라이언트 수({})보다 적습니다.".format(
            sum(capacities.values()), len(clients)))
    if problems:
        raise ValueError("선호 순위 파일 오류:\n- " + "\n- ".join(problems))


def preference_assignment(clients, edges, capacities):
    """안정 매칭(클라이언트 최적)으로 배정합니다. 반환: {edge_id: [client_id, ...]}."""
    from matching.games import HospitalResident
    game = HospitalResident.create_from_dictionaries(clients, edges, capacities)
    result = game.solve(optimal="resident")
    if not (game.check_validity() and game.check_stability()):
        raise RuntimeError("matching 결과가 유효하지 않거나 안정적이지 않습니다.")
    by_edge = dict((edge_id, []) for edge_id in edges)
    for edge, members in result.items():
        by_edge[str(edge)] = sorted(str(m) for m in members)
    return by_edge


def random_assignment(clients, capacities, seed):
    """클라이언트를 시드로 섞고 엣지 이름 순서대로 수용 인원만큼 채웁니다."""
    order = sorted(clients)
    random.Random(seed).shuffle(order)
    by_edge = {}
    start = 0
    for edge_id in sorted(capacities):
        by_edge[edge_id] = sorted(order[start:start + capacities[edge_id]])
        start += capacities[edge_id]
    return by_edge


def assign(method, clients, edges, capacities, seed):
    if method == "preference":
        return preference_assignment(clients, edges, capacities)
    if method == "random":
        return random_assignment(clients, capacities, seed)
    raise ValueError("method는 {} 중 하나여야 합니다: {}".format(METHODS, method))


def check_assignment(by_edge, clients, capacities):
    """미배정·중복 배정·수용 인원 위반 수를 셉니다."""
    seen = {}
    for edge_id, members in by_edge.items():
        for client_id in members:
            seen[client_id] = seen.get(client_id, 0) + 1
    unassigned = [c for c in sorted(clients) if seen.get(c, 0) == 0]
    duplicated = [c for c in sorted(seen) if seen[c] > 1]
    over = [e for e in sorted(by_edge) if len(by_edge[e]) > capacities.get(e, 0)]
    unknown = [c for c in sorted(seen) if c not in clients]
    return {
        "unassigned_count": len(unassigned),
        "duplicate_count": len(duplicated),
        "capacity_violation_count": len(over),
        "unknown_client_count": len(unknown),
        "unassigned": unassigned,
        "duplicated": duplicated,
        "capacity_violations": over,
        "passed": not (unassigned or duplicated or over or unknown),
    }


def build_assignment_document(method, seed, clients, edges, capacities, by_edge, manifest,
                              experiment_id=None, preferences_file=None):
    """assignment.json 내용을 만듭니다. 순위는 1부터 시작합니다(1 = 가장 선호)."""
    from server.common import utc_now
    client_to_edge = {}
    for edge_id, members in by_edge.items():
        for client_id in members:
            client_to_edge[client_id] = edge_id
    client_docs = {}
    for client_id in sorted(clients):
        edge_id = client_to_edge.get(client_id)
        info = manifest["clients"][client_id]
        client_docs[client_id] = {
            "edge_id": edge_id,
            "preference": clients[client_id],
            "edge_rank_by_client": clients[client_id].index(edge_id) + 1 if edge_id else None,
            "client_rank_by_edge": edges[edge_id].index(client_id) + 1 if edge_id else None,
            "digits": info["digits"],
            "num_train_samples": info["num_samples"],
            "digit_counts": info["digit_counts"],
        }
    edge_docs = {}
    for edge_id in sorted(edges):
        members = by_edge.get(edge_id, [])
        digit_counts = dict((str(d), 0) for d in range(10))
        for client_id in members:
            for digit, count in manifest["clients"][client_id]["digit_counts"].items():
                digit_counts[digit] += count
        edge_docs[edge_id] = {
            "capacity": capacities[edge_id],
            "preference": edges[edge_id],
            "client_ids": members,
            "num_clients": len(members),
            "total_samples": sum(manifest["clients"][c]["num_samples"] for c in members),
            "digit_counts": digit_counts,
        }
    assigned = [d for d in client_docs.values() if d["edge_id"]]
    return {
        "schema_version": 2,
        "experiment_id": experiment_id,
        "method": method,
        "seed": seed,
        "source": "config",
        "created_at_utc": utc_now(),
        "preferences_file": preferences_file,
        "capacities": capacities,
        "clients": client_docs,
        "edges": edge_docs,
        "checks": check_assignment(by_edge, clients, capacities),
        "summary": {
            "clients_with_first_choice": sum(1 for d in assigned if d["edge_rank_by_client"] == 1),
            "mean_edge_rank_by_client": round(sum(d["edge_rank_by_client"] for d in assigned) / len(assigned), 4),
            "mean_client_rank_by_edge": round(sum(d["client_rank_by_edge"] for d in assigned) / len(assigned), 4),
        },
    }


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="클라이언트-엣지 배정 결과를 출력합니다.")
    parser.add_argument("--preferences", type=Path, default=root / "configs" / "preferences.yaml")
    parser.add_argument("--method", choices=METHODS, default="preference")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    clients, edges, capacities = load_preferences(args.preferences)
    by_edge = assign(args.method, clients, edges, capacities, args.seed)
    checks = check_assignment(by_edge, clients, capacities)
    for edge_id in sorted(by_edge):
        print("{} (수용 {}): {}".format(edge_id, capacities[edge_id], ", ".join(by_edge[edge_id])))
    for edge_id in sorted(by_edge):
        for client_id in by_edge[edge_id]:
            print("  {} -> {}  클라이언트가 매긴 순위 {}, 엣지가 매긴 순위 {}".format(
                client_id, edge_id, clients[client_id].index(edge_id) + 1, edges[edge_id].index(client_id) + 1))
    print("검사: 미배정 {unassigned_count}, 중복 {duplicate_count}, 수용 인원 위반 {capacity_violation_count}".format(**checks))


if __name__ == "__main__":
    main()
