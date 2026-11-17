"""중앙 서버: 두 엣지의 모델을 엣지별 전체 표본 수로 가중 평균합니다 (2차 집계).

실행 (프로젝트 루트에서, run_experiment.py가 자동으로 실행함):
    python -m server.central --run-dir runs/<실험 ID>

run_dir의 run_config.json, logs/assignment.json, initial_model.npz를 읽습니다.
"""

import argparse
import threading
from pathlib import Path
from time import perf_counter

from flask import Flask, Response, jsonify, request

from server.common import (bytes_to_params, load_json, model_response_headers, params_to_bytes,
                           same_shapes, weighted_average)
from server.http_utils import error, parse_submit_form

SERVER_ID = "central"


class CentralState(object):
    def __init__(self, config, assignment, initial_params):
        self.experiment_id = config["experiment_id"]
        self.num_rounds = int(config["num_rounds"])
        # 클라이언트가 1명 이상 배정된 엣지만 제출 대상입니다.
        self.edge_samples = dict(
            (edge_id, info["total_samples"]) for edge_id, info in assignment["edges"].items()
            if info["client_ids"])
        self.current_round = 1
        self.versions = {0: initial_params}  # 모델 버전 -> 파라미터
        self.submissions = {}  # edge_id -> (표본 수, 파라미터)
        self.lock = threading.Lock()

    @property
    def finished(self):
        return self.current_round > self.num_rounds


def create_app(run_dir):
    run_dir = Path(run_dir)
    config = load_json(run_dir / "run_config.json")
    assignment = load_json(run_dir / "logs" / "assignment.json")
    initial = bytes_to_params((run_dir / "initial_model.npz").read_bytes())
    state = CentralState(config, assignment, initial)
    app = Flask(__name__)
    app.config["STATE"] = state

    @app.get("/status")
    def status():
        with state.lock:
            return jsonify(
                server_id=SERVER_ID, experiment_id=state.experiment_id,
                current_round=state.current_round, latest_model_version=max(state.versions),
                submitted=sorted(state.submissions), expected=sorted(state.edge_samples),
                finished=state.finished)

    @app.get("/model")
    def get_model():
        requester = request.args.get("requester_id", "")
        if not requester:
            return error(400, "bad_request", "requester_id가 필요합니다.")
        with state.lock:
            # 평가용: 저장된 특정 버전을 그대로 받습니다.
            if "version" in request.args:
                try:
                    version = int(request.args["version"])
                except ValueError:
                    return error(400, "bad_request", "version은 정수여야 합니다.")
                if version not in state.versions:
                    return error(404, "not_found", "모델 버전 {}가 없습니다.".format(version))
                return Response(params_to_bytes(state.versions[version]), mimetype="application/octet-stream",
                                headers=model_response_headers(version, version))
            # 학습용: 현재 라운드의 시작 모델(버전 = 라운드 - 1)을 엣지에 줍니다.
            if requester not in state.edge_samples:
                return error(403, "not_assigned", "{}는 중앙 서버에 모델을 요청할 수 있는 엣지가 아닙니다.".format(requester))
            try:
                round_number = int(request.args.get("round", ""))
            except ValueError:
                return error(400, "bad_request", "round는 정수여야 합니다.")
            if state.finished or round_number != state.current_round:
                return error(409, "round_mismatch", "현재 라운드는 {}인데 {}를 요청함{}".format(
                    state.current_round, round_number, " (실험 종료)" if state.finished else ""))
            version = round_number - 1
            return Response(params_to_bytes(state.versions[version]), mimetype="application/octet-stream",
                            headers=model_response_headers(round_number, version))

    @app.post("/submit")
    def submit():
        form, problem = parse_submit_form(request, need_loss=False)
        if problem:
            return problem
        sender, round_number = form["sender_id"], form["round"]
        with state.lock:
            if sender not in state.edge_samples:
                return error(403, "not_assigned", "{}는 제출 대상 엣지가 아닙니다.".format(sender))
            if state.finished or round_number != state.current_round:
                return error(409, "round_mismatch", "현재 라운드는 {}인데 {}가 제출됨".format(state.current_round, round_number))
            if form["model_version"] != round_number - 1:
                return error(409, "version_mismatch", "라운드 {}는 모델 버전 {}여야 하는데 {}가 제출됨".format(
                    round_number, round_number - 1, form["model_version"]))
            if sender in state.submissions:
                return error(409, "duplicate_submit", "{}는 라운드 {}에 이미 제출함".format(sender, round_number))
            if form["num_samples"] != state.edge_samples[sender]:
                return error(400, "bad_request", "{}의 표본 수는 {}여야 하는데 {}가 제출됨".format(
                    sender, state.edge_samples[sender], form["num_samples"]))
            if not same_shapes(form["params"], state.versions[0]):
                return error(400, "bad_request", "모델 파라미터 형태가 다릅니다.")
            state.submissions[sender] = (form["num_samples"], form["params"])
            if len(state.submissions) < len(state.edge_samples):
                return jsonify(status="accepted", round=round_number, aggregated=False)
            start = perf_counter()
            entries = [state.submissions[e] for e in sorted(state.submissions)]
            state.versions[round_number] = weighted_average(entries)
            aggregation_ms = (perf_counter() - start) * 1000.0
            state.submissions = {}
            state.current_round += 1
            return jsonify(status="accepted", round=round_number, aggregated=True,
                           model_version=round_number, aggregation_ms=aggregation_ms,
                           edge_samples=dict(state.edge_samples))

    return app


def main():
    parser = argparse.ArgumentParser(description="계층적 연합학습 중앙 서버")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_json(args.run_dir / "run_config.json")
    address = config["servers"][SERVER_ID]
    create_app(args.run_dir).run(host=address["host"], port=address["port"], threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
