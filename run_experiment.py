"""계층적 연합학습 실험을 처음부터 끝까지 실행합니다 (Python 3.6 / TensorFlow 1.10, fedprox 환경).

    python run_experiment.py --config configs/experiment.yaml
    python run_experiment.py --config configs/experiment.yaml --assignment random --rounds 5

순서
1. 데이터 분할 검사(A의 pdf_mnist_loader), 선호 순위 읽기, 클라이언트 배정
2. 초기 모델 생성·평가, run_config.json / assignment.json 저장
3. 중앙(5000)·엣지(5001, 5002) Flask 서버를 별도 프로세스로 실행
4. 라운드마다 클라이언트 6개를 순서대로: 엣지에서 모델 받기 -> 학습·평가 -> 엣지에 제출
   (엣지는 담당 클라이언트가 모두 제출하면 집계해 중앙에 제출, 중앙은 두 엣지가 모이면 집계)
5. 중앙에서 새 공동 모델을 받아 평가하고 라운드 로그 저장
6. 서버 종료, result.json / final_model.npz 저장
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import requests
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "FedProx"))  # A의 학습 코드 (flearn, pdf_mnist_loader, training_logs)
sys.path.insert(0, str(ROOT))

from assign.assignment import METHODS, assign, build_assignment_document, load_preferences  # noqa: E402
from pdf_mnist_loader import load_pdf_mnist  # noqa: E402
from server.common import (CommError, CommLogger, bytes_to_params, params_to_bytes,  # noqa: E402
                           timed_request)
from training_logs import TrainingLogWriter, utc_now, write_json  # noqa: E402

ALGORITHMS = ("fedavg", "fedprox")
EVALUATOR_ID = "evaluator"


def measured_ms(start):
    return (perf_counter() - start) * 1000.0


def load_config(args):
    with args.config.open(encoding="utf-8") as source:
        cfg = yaml.safe_load(source)
    for key in ("assignment", "algorithm", "rounds", "seed", "experiment_id", "output_root", "preferences_file"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if args.mu is not None:
        cfg["fedprox_mu"] = args.mu
    if cfg["algorithm"] not in ALGORITHMS:
        raise ValueError("algorithm은 {} 중 하나여야 합니다.".format(ALGORITHMS))
    if cfg["assignment"] not in METHODS:
        raise ValueError("assignment는 {} 중 하나여야 합니다.".format(METHODS))
    if min(int(cfg["rounds"]), int(cfg["local_epochs"]), int(cfg["batch_size"])) < 1 or float(cfg["learning_rate"]) <= 0:
        raise ValueError("rounds, local_epochs, batch_size, learning_rate는 양수여야 합니다.")
    if not cfg.get("experiment_id"):
        cfg["experiment_id"] = "{}_{}_s{}_{}".format(
            cfg["assignment"], cfg["algorithm"], cfg["seed"], datetime.now().strftime("%Y%m%d-%H%M%S"))
    return cfg


class HierarchicalLogWriter(TrainingLogWriter):
    """A의 로그 형식에 엣지 배정과 배정·통신 로그 위치를 추가합니다."""

    def __init__(self, output_dir, experiment_id, manifest, num_rounds, assignment_doc):
        super().__init__(output_dir, experiment_id, manifest, num_rounds)
        for client_id, document in self.clients.items():
            document["edge_id"] = assignment_doc["clients"][client_id]["edge_id"]
            write_json(self.root / self.index["client_logs"][client_id], document)
        self.index["assignment_file"] = "assignment.json"
        self.index["comm_log_file"] = "comm.jsonl"
        self._save_index()


def server_url(cfg, server_id):
    address = cfg["servers"][server_id]
    return "http://{}:{}".format(address["host"], address["port"])


def start_servers(cfg, run_dir, edge_ids):
    log_dir = run_dir / "server_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    specs = [("central", ["-m", "server.central", "--run-dir", str(run_dir)])]
    specs += [(e, ["-m", "server.edge", "--run-dir", str(run_dir), "--edge-id", e]) for e in edge_ids]
    servers = []
    for name, arguments in specs:
        output = (log_dir / (name + ".log")).open("w", encoding="utf-8")
        process = subprocess.Popen([sys.executable] + arguments, cwd=str(ROOT), env=env,
                                   stdout=output, stderr=subprocess.STDOUT)
        servers.append((name, process, output))
    try:
        for name, process, _ in servers:
            wait_ready(cfg, name, process, run_dir)
    except Exception:
        stop_servers(servers)
        raise
    return servers


def wait_ready(cfg, name, process, run_dir, limit_s=30.0):
    """GET /status로 서버가 이 실험의 설정으로 켜졌는지 확인합니다 (통신 로그에는 남기지 않음)."""
    deadline = time.time() + limit_s
    while time.time() < deadline:
        if process.poll() is not None:
            log = (run_dir / "server_logs" / (name + ".log")).read_text(encoding="utf-8")
            raise RuntimeError("{} 서버가 시작 중 종료됨:\n{}".format(name, log[-2000:]))
        try:
            status = requests.get(server_url(cfg, name) + "/status", timeout=1).json()
        except (requests.ConnectionError, requests.Timeout, ValueError):
            time.sleep(0.2)
            continue
        if status.get("server_id") != name or status.get("experiment_id") != cfg["experiment_id"]:
            raise RuntimeError("{}의 포트를 다른 서버가 쓰고 있습니다: {}".format(name, status))
        return
    raise RuntimeError("{} 서버가 {}초 안에 준비되지 않았습니다.".format(name, limit_s))


def stop_servers(servers):
    for _, process, output in servers:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        output.close()


def check_model_headers(response, round_number, version):
    got = (int(response.headers.get("X-Round", -1)), int(response.headers.get("X-Model-Version", -1)))
    if got != (round_number, version):
        raise RuntimeError("모델 라운드/버전 불일치: 기대 {}, 받음 {}".format((round_number, version), got))


def main():
    parser = argparse.ArgumentParser(description="계층적 연합학습 실험 실행")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--assignment", choices=METHODS)
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    parser.add_argument("--mu", type=float, help="FedProx 근접항 계수")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--experiment-id")
    parser.add_argument("--output-root")
    parser.add_argument("--preferences", dest="preferences_file", help="선호 순위 파일 (기본: 설정 파일의 preferences_file)")
    args = parser.parse_args()
    cfg = load_config(args)
    experiment_id, seed, rounds = cfg["experiment_id"], int(cfg["seed"]), int(cfg["rounds"])
    algorithm = cfg["algorithm"]
    mu = float(cfg["fedprox_mu"]) if algorithm == "fedprox" else 0.0

    # 1. 데이터와 배정
    data_dir = ROOT / cfg["data_dir"]
    dataset, common_test, manifest = load_pdf_mnist(data_dir)
    preferences_file = ROOT / cfg["preferences_file"]
    pref_clients, pref_edges, capacities = load_preferences(preferences_file)
    if sorted(pref_clients) != sorted(manifest["clients"]):
        raise ValueError("선호 순위 파일의 클라이언트가 데이터 분할과 다릅니다.")
    by_edge = assign(cfg["assignment"], pref_clients, pref_edges, capacities, seed)
    assignment_doc = build_assignment_document(
        cfg["assignment"], seed, pref_clients, pref_edges, capacities, by_edge, manifest,
        experiment_id, cfg["preferences_file"])
    if not assignment_doc["checks"]["passed"]:
        raise RuntimeError("배정 검사 실패: {}".format(assignment_doc["checks"]))
    client_edge = dict((c, d["edge_id"]) for c, d in assignment_doc["clients"].items())
    for edge_id in sorted(by_edge):
        print("{}: {}".format(edge_id, ", ".join(by_edge[edge_id])))

    run_dir = ROOT / cfg["output_root"] / experiment_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError("결과 폴더가 이미 있습니다. 다른 실험 ID를 쓰세요: {}".format(run_dir))
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    # 2. 모델 (A의 run_pdf_fedavg.py와 같은 시드 순서 -> 같은 초기 모델)
    import tensorflow as tf
    from flearn.models.client import Client
    from flearn.models.mnist.mclr import Model
    from flearn.optimizer.pgd import PerturbedGradientDescent
    from logged_fedavg import LoggedFedAvgServer

    tf.logging.set_verbosity(tf.logging.ERROR)
    random.seed(1 + seed)
    np.random.seed(12 + seed)
    tf.set_random_seed(123 + seed)
    if algorithm == "fedprox":
        inner_opt = PerturbedGradientDescent(float(cfg["learning_rate"]), mu)
    else:
        inner_opt = tf.train.GradientDescentOptimizer(float(cfg["learning_rate"]))
    tf.reset_default_graph()
    model = Model(10, inner_opt, seed)
    users = sorted(manifest["clients"])
    clients = dict((u, Client(u, None, dataset[2][u], dataset[3][u], model)) for u in users)
    initial_params = model.get_params()
    (run_dir / "initial_model.npz").write_bytes(params_to_bytes(initial_params))

    servers_cfg = cfg["servers"]
    log_common = {"experiment_id": experiment_id, "algorithm": algorithm,
                  "assignment": cfg["assignment"], "seed": seed}
    run_config = {
        "schema_version": 2,
        "experiment_id": experiment_id,
        "dataset": "mnist", "model": "mclr", "optimizer": algorithm, "algorithm": algorithm, "mu": mu,
        "seed": seed, "num_rounds": rounds, "num_epochs": int(cfg["local_epochs"]),
        "batch_size": int(cfg["batch_size"]), "learning_rate": float(cfg["learning_rate"]),
        "clients_per_round": len(users), "drop_percent": 0.0,
        "data_dir": str(data_dir.resolve()),
        "data_split_seed": manifest["seed"],
        "source_mnist_sha256": manifest["source_sha256"],
        "split_manifest_sha256": hashlib.sha256((data_dir / "split_manifest.json").read_bytes()).hexdigest(),
        "preprocessing": "uint8 [N,28,28] -> float32 [N,784], divide by 255",
        "total_training_samples": int(sum(len(v["y"]) for v in dataset[2].values())),
        "architecture": "hierarchical FedAvg: clients -> edges -> central (sample-weighted averaging at both levels)",
        "transport": "http",
        "http_communication_measured": True,
        "weights_format": "npz arrays p0, p1, ...",
        "client_order": "client_id ascending",
        "assignment_method": cfg["assignment"],
        "preferences_file": cfg["preferences_file"],
        "servers": servers_cfg,
        "request_timeout_s": float(cfg["request_timeout_s"]),
        "log_common_fields": log_common,
        "log_index": "logs/index.json",
        "assignment_file": "logs/assignment.json",
        "comm_log_file": "logs/comm.jsonl",
    }
    write_json(run_dir / "run_config.json", run_config)
    write_json(run_dir / "logs" / "assignment.json", assignment_doc)

    writer = HierarchicalLogWriter(run_dir, experiment_id, manifest, rounds, assignment_doc)
    digit_data = dict((d, {"x": common_test["x"][common_test["y"] == d], "y": common_test["y"][common_test["y"] == d]})
                      for d in range(10))
    evaluator = SimpleNamespace(client_model=model, common_test=common_test, digit_test_data=digit_data)

    def evaluate_global(params):
        # A의 LoggedFedAvgServer.evaluate_global을 그대로 호출해 같은 방식으로 평가합니다.
        model.set_params(params)
        return LoggedFedAvgServer.evaluate_global(evaluator)

    initial_metrics = evaluate_global(initial_params)
    writer.record_initial_model(initial_metrics)
    print("Initial common-test accuracy: {:.2%}".format(initial_metrics["accuracy"]))

    # 3. 서버 실행
    comm = CommLogger(run_dir / "logs" / "comm.jsonl", log_common)
    session = requests.Session()
    timeout = float(cfg["request_timeout_s"])
    servers = start_servers(cfg, run_dir, sorted(assignment_doc["edges"]))
    round_start = None
    final_params, final_metrics = initial_params, initial_metrics
    try:
        # 4~5. 라운드 반복
        for round_number in range(1, rounds + 1):
            round_start = perf_counter()
            input_version = round_number - 1
            writer.begin_round(round_number, input_version)
            edge_results = {}
            for client_id in users:
                edge_id = client_edge[client_id]
                edge_url = server_url(cfg, edge_id)
                client = clients[client_id]
                client_start = perf_counter()
                record = {
                    "round": round_number, "status": "running", "edge_id": edge_id,
                    "input_model_version": input_version, "target_global_model_version": round_number,
                    "started_at_utc": utc_now(), "finished_at_utc": None, "metrics": None, "timing": None,
                }
                try:
                    response = timed_request(
                        session, comm, "GET", edge_url + "/model", client_id, edge_id, "/model",
                        round_number, None, timeout, params={"requester_id": client_id, "round": round_number})
                    check_model_headers(response, round_number, input_version)
                    received = bytes_to_params(response.content)

                    phase = perf_counter()
                    client.set_params(received)
                    if algorithm == "fedprox":
                        inner_opt.set_params(received, model)  # 근접항 기준점 = 받은 공동 모델
                    model_load_ms = measured_ms(phase)
                    phase = perf_counter()
                    (num_samples, solution), _ = client.solve_inner(
                        num_epochs=int(cfg["local_epochs"]), batch_size=int(cfg["batch_size"]))
                    local_training_ms = measured_ms(phase)
                    phase = perf_counter()
                    train_correct, train_loss, train_count = client.train_error_and_loss()
                    test_correct, test_loss = model.test(common_test)
                    evaluation_ms = measured_ms(phase)
                    record["metrics"] = {
                        "train_correct_count": int(train_correct),
                        "train_accuracy": float(train_correct) / train_count,
                        "train_loss": float(train_loss),
                        "common_test_correct_count": int(test_correct),
                        "common_test_accuracy": float(test_correct) / len(common_test["y"]),
                        "common_test_loss": float(test_loss),
                    }

                    response = timed_request(
                        session, comm, "POST", edge_url + "/submit", client_id, edge_id, "/submit",
                        round_number, input_version, timeout,
                        data={"sender_id": client_id, "round": round_number, "model_version": input_version,
                              "num_samples": num_samples, "train_loss": float(train_loss)},
                        files={"weights": ("model.npz", params_to_bytes(solution), "application/octet-stream")})
                    body = response.json()
                    if body.get("aggregated"):
                        edge_results[edge_id] = body
                    record["timing"] = {
                        "model_load_ms": model_load_ms, "local_training_ms": local_training_ms,
                        "evaluation_ms": evaluation_ms, "duration_ms": measured_ms(client_start),
                    }
                    record.update({"status": "completed", "finished_at_utc": utc_now()})
                except Exception as exc:
                    record.update({
                        "status": "failed", "finished_at_utc": utc_now(),
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                        "timing": {"duration_ms": measured_ms(client_start)},
                    })
                    writer.record_client(client_id, record)
                    raise
                writer.record_client(client_id, record)
                print("Round {} {} ({}): train_loss={:.6f}, common_test_accuracy={:.2%}".format(
                    round_number, client_id, edge_id, record["metrics"]["train_loss"],
                    record["metrics"]["common_test_accuracy"]))

            central_results = [r["central"] for r in edge_results.values() if r["central"].get("aggregated")]
            if len(central_results) != 1 or central_results[0].get("model_version") != round_number:
                raise RuntimeError("라운드 {}의 중앙 집계가 끝나지 않았습니다: {}".format(round_number, edge_results))

            response = timed_request(
                session, comm, "GET", server_url(cfg, "central") + "/model", EVALUATOR_ID, "central", "/model",
                round_number, round_number, timeout, params={"requester_id": EVALUATOR_ID, "version": round_number})
            check_model_headers(response, round_number, round_number)
            final_params = bytes_to_params(response.content)
            phase = perf_counter()
            final_metrics = evaluate_global(final_params)
            global_evaluation_ms = measured_ms(phase)
            writer.finish_round(round_number, final_metrics, {
                "aggregation_ms": central_results[0]["aggregation_ms"],
                "edge_aggregation_ms": dict((e, r["edge_aggregation_ms"]) for e, r in sorted(edge_results.items())),
                "global_evaluation_ms": global_evaluation_ms,
                "round_duration_ms": measured_ms(round_start),
            })
            round_start = None
            print("Round {}/{} global: accuracy={:.2%}, loss={:.6f}".format(
                round_number, rounds, final_metrics["accuracy"], final_metrics["loss"]))
        writer.finish()
    except Exception as exc:
        writer.fail(exc, measured_ms(round_start) if round_start is not None else None)
        raise
    finally:
        stop_servers(servers)

    # 6. 최종 결과
    np.savez_compressed(str(run_dir / "final_model.npz"),
                        **dict(("p{}".format(i), v) for i, v in enumerate(final_params)))
    write_json(run_dir / "result.json", {
        "schema_version": 2, "experiment_id": experiment_id, "completed_rounds": rounds,
        "final_round_file": "logs/rounds/round_{:04d}.json".format(rounds),
        "final_model_file": "final_model.npz", "log_index": "logs/index.json",
    })
    print("Final common-test accuracy: {:.2%}".format(final_metrics["accuracy"]))
    print("Results: " + str(run_dir))


if __name__ == "__main__":
    main()
