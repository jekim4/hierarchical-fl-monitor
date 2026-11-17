"""엣지 서버: 담당 클라이언트 모델을 표본 수로 가중 평균해 중앙에 제출합니다 (1차 집계).

실행 (프로젝트 루트에서, run_experiment.py가 자동으로 실행함):
    python -m server.edge --run-dir runs/<실험 ID> --edge-id E1

- GET /model: 이번 라운드 모델이 없으면 중앙에서 먼저 받아 와 저장한 뒤 그대로 전달합니다.
- POST /submit: 담당 클라이언트가 모두 제출하면 집계해 중앙에 POST /submit을 보냅니다.
엣지가 중앙에 보낸 요청은 엣지가 comm.jsonl에 기록합니다.
"""

import argparse
import threading
from pathlib import Path
from time import perf_counter

import requests
from flask import Flask, Response, jsonify, request

from server.common import (CommError, CommLogger, load_json, model_response_headers, params_to_bytes,
                           timed_request, weighted_average)
from server.http_utils import error, parse_submit_form


class EdgeState(object):
    def __init__(self, edge_id, config, assignment):
        self.edge_id = edge_id
        self.experiment_id = config["experiment_id"]
        self.num_rounds = int(config["num_rounds"])
        self.clients = list(assignment["edges"][edge_id]["client_ids"])
        self.client_samples = dict((c, assignment["clients"][c]["num_train_samples"]) for c in self.clients)
        self.total_samples = sum(self.client_samples.values())
        self.current_round = 1
        self.models = {}  # 라운드 -> (모델 버전, npz 바이트)
        self.submissions = {}  # client_id -> (표본 수, 학습 손실, 파라미터)
        self.lock = threading.Lock()

    @property
    def finished(self):
        return self.current_round > self.num_rounds


def create_app(run_dir, edge_id):
    run_dir = Path(run_dir)
    config = load_json(run_dir / "run_config.json")
    assignment = load_json(run_dir / "logs" / "assignment.json")
    if edge_id not in assignment["edges"]:
        raise ValueError("배정 결과에 없는 엣지입니다: " + edge_id)
    state = EdgeState(edge_id, config, assignment)
    central = config["servers"]["central"]
    central_url = "http://{}:{}".format(central["host"], central["port"])
    timeout = float(config["request_timeout_s"])
    logger = CommLogger(run_dir / "logs" / "comm.jsonl", config["log_common_fields"])
    session = requests.Session()
    app = Flask(__name__)
    app.config["STATE"] = state

    @app.get("/status")
    def status():
        with state.lock:
            return jsonify(
                server_id=edge_id, experiment_id=state.experiment_id, current_round=state.current_round,
                submitted=sorted(state.submissions), expected=sorted(state.clients), finished=state.finished)

    @app.get("/model")
    def get_model():
        requester = request.args.get("requester_id", "")
        try:
            round_number = int(request.args.get("round", ""))
        except ValueError:
            return error(400, "bad_request", "round는 정수여야 합니다.")
        with state.lock:
            if requester not in state.clients:
                return error(403, "not_assigned", "{}는 {}의 담당 클라이언트가 아닙니다.".format(requester, edge_id))
            if state.finished or round_number != state.current_round:
                return error(409, "round_mismatch", "현재 라운드는 {}인데 {}를 요청함".format(state.current_round, round_number))
            if round_number not in state.models:
                try:
                    response = timed_request(
                        session, logger, "GET", central_url + "/model", edge_id, "central", "/model",
                        round_number, None, timeout,
                        params={"requester_id": edge_id, "round": round_number})
                except CommError as exc:
                    return error(502, "upstream_failed", "중앙 서버에서 모델을 받지 못함: {}".format(exc))
                got_round = int(response.headers.get("X-Round", -1))
                got_version = int(response.headers.get("X-Model-Version", -1))
                if got_round != round_number or got_version != round_number - 1:
                    return error(502, "upstream_failed", "중앙 서버가 다른 라운드/버전의 모델을 보냄: {}/{}".format(
                        got_round, got_version))
                state.models = {round_number: (got_version, response.content)}
            version, raw = state.models[round_number]
            return Response(raw, mimetype="application/octet-stream",
                            headers=model_response_headers(round_number, version))

    @app.post("/submit")
    def submit():
        form, problem = parse_submit_form(request, need_loss=True)
        if problem:
            return problem
        sender, round_number = form["sender_id"], form["round"]
        with state.lock:
            if sender not in state.clients:
                return error(403, "not_assigned", "{}는 {}의 담당 클라이언트가 아닙니다.".format(sender, edge_id))
            if state.finished or round_number != state.current_round:
                return error(409, "round_mismatch", "현재 라운드는 {}인데 {}가 제출됨".format(state.current_round, round_number))
            if form["model_version"] != round_number - 1:
                return error(409, "version_mismatch", "라운드 {}는 모델 버전 {}여야 하는데 {}가 제출됨".format(
                    round_number, round_number - 1, form["model_version"]))
            if sender in state.submissions:
                return error(409, "duplicate_submit", "{}는 라운드 {}에 이미 제출함".format(sender, round_number))
            if form["num_samples"] != state.client_samples[sender]:
                return error(400, "bad_request", "{}의 표본 수는 {}여야 하는데 {}가 제출됨".format(
                    sender, state.client_samples[sender], form["num_samples"]))
            state.submissions[sender] = (form["num_samples"], form["train_loss"], form["params"])
            if len(state.submissions) < len(state.clients):
                return jsonify(status="accepted", round=round_number, aggregated=False)

            start = perf_counter()
            ordered = [state.submissions[c] for c in sorted(state.submissions)]
            edge_params = weighted_average([(n, p) for n, _, p in ordered])
            edge_aggregation_ms = (perf_counter() - start) * 1000.0
            try:
                response = timed_request(
                    session, logger, "POST", central_url + "/submit", edge_id, "central", "/submit",
                    round_number, round_number - 1, timeout,
                    data={"sender_id": edge_id, "round": round_number,
                          "model_version": round_number - 1, "num_samples": state.total_samples},
                    files={"weights": ("model.npz", params_to_bytes(edge_params), "application/octet-stream")})
            except CommError as exc:
                # 제출 기록은 남겨 둡니다. 기본 구현은 재시도 없이 실험을 중단합니다.
                return error(502, "upstream_failed", "중앙 서버 제출 실패: {}".format(exc))
            state.submissions = {}
            state.current_round += 1
            return jsonify(status="accepted", round=round_number, aggregated=True,
                           edge_id=edge_id, edge_aggregation_ms=edge_aggregation_ms,
                           edge_num_samples=state.total_samples, central=response.json())

    return app


def main():
    parser = argparse.ArgumentParser(description="계층적 연합학습 엣지 서버")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--edge-id", required=True)
    args = parser.parse_args()
    config = load_json(args.run_dir / "run_config.json")
    address = config["servers"][args.edge_id]
    create_app(args.run_dir, args.edge_id).run(
        host=address["host"], port=address["port"], threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
