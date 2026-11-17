"""중앙·엣지 서버 API 검사 (서버를 띄우지 않고 Flask 테스트 클라이언트 사용).

    python -m unittest tests.test_servers -v
"""

import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server import central, edge
from server.common import bytes_to_params, params_to_bytes


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_run_dir():
    """C1·C2 -> E1, C3 -> E2인 작은 실험 폴더를 만듭니다."""
    run_dir = Path(tempfile.mkdtemp())
    write_json(run_dir / "run_config.json", {
        "experiment_id": "test", "num_rounds": 2, "request_timeout_s": 5,
        "servers": {"central": {"host": "127.0.0.1", "port": 5999},
                    "E1": {"host": "127.0.0.1", "port": 5998}, "E2": {"host": "127.0.0.1", "port": 5997}},
        "log_common_fields": {"experiment_id": "test", "algorithm": "fedavg", "assignment": "preference", "seed": 0},
    })
    write_json(run_dir / "logs" / "assignment.json", {
        "clients": {"C1": {"edge_id": "E1", "num_train_samples": 100},
                    "C2": {"edge_id": "E1", "num_train_samples": 300},
                    "C3": {"edge_id": "E2", "num_train_samples": 200}},
        "edges": {"E1": {"client_ids": ["C1", "C2"], "total_samples": 400},
                  "E2": {"client_ids": ["C3"], "total_samples": 200}},
    })
    (run_dir / "initial_model.npz").write_bytes(params_to_bytes([np.zeros(2, dtype=np.float32)]))
    return run_dir


def submit(client, sender, round_number, version, num_samples, values, train_loss=None):
    data = {"sender_id": sender, "round": str(round_number), "model_version": str(version),
            "num_samples": str(num_samples),
            "weights": (io.BytesIO(params_to_bytes([np.array(values, dtype=np.float32)])), "model.npz")}
    if train_loss is not None:
        data["train_loss"] = str(train_loss)
    return client.post("/submit", data=data, content_type="multipart/form-data")


class CentralServerTest(unittest.TestCase):
    def setUp(self):
        self.run_dir = make_run_dir()
        self.client = central.create_app(self.run_dir).test_client()

    def tearDown(self):
        shutil.rmtree(str(self.run_dir), ignore_errors=True)

    def test_two_level_aggregation_matches_hand_calculation(self):
        self.assertFalse(submit(self.client, "E1", 1, 0, 400, [2.5, 5.0]).get_json()["aggregated"])
        body = submit(self.client, "E2", 1, 0, 200, [5.0, 0.0]).get_json()
        self.assertTrue(body["aggregated"])
        self.assertEqual(body["model_version"], 1)
        response = self.client.get("/model?requester_id=evaluator&version=1")
        self.assertEqual(response.headers["X-Model-Version"], "1")
        np.testing.assert_allclose(bytes_to_params(response.data)[0], [2000.0 / 600, 2000.0 / 600])

    def test_model_download_headers(self):
        response = self.client.get("/model?requester_id=E1&round=1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual((response.headers["X-Round"], response.headers["X-Model-Version"]), ("1", "0"))

    def test_errors(self):
        cases = [
            (submit(self.client, "E1", 1, 1, 400, [0, 0]), 409, "version_mismatch"),
            (submit(self.client, "E1", 2, 1, 400, [0, 0]), 409, "round_mismatch"),
            (submit(self.client, "E9", 1, 0, 400, [0, 0]), 403, "not_assigned"),
            (submit(self.client, "E1", 1, 0, 999, [0, 0]), 400, "bad_request"),
            (submit(self.client, "E1", 1, 0, 400, [0, 0, 0]), 400, "bad_request"),
            (self.client.get("/model?requester_id=C1&round=1"), 403, "not_assigned"),
            (self.client.get("/model?requester_id=E1&round=2"), 409, "round_mismatch"),
            (self.client.get("/model?requester_id=evaluator&version=5"), 404, "not_found"),
        ]
        for response, status, code in cases:
            self.assertEqual((response.status_code, response.get_json()["error"]), (status, code))
        self.assertEqual(submit(self.client, "E1", 1, 0, 400, [0, 0]).status_code, 200)
        duplicate = submit(self.client, "E1", 1, 0, 400, [0, 0])
        self.assertEqual((duplicate.status_code, duplicate.get_json()["error"]), (409, "duplicate_submit"))

    def test_finishes_after_last_round(self):
        for round_number in (1, 2):
            submit(self.client, "E1", round_number, round_number - 1, 400, [1, 1])
            submit(self.client, "E2", round_number, round_number - 1, 200, [1, 1])
        response = self.client.get("/model?requester_id=E1&round=3")
        self.assertEqual((response.status_code, response.get_json()["error"]), (409, "round_mismatch"))
        self.assertTrue(self.client.get("/status").get_json()["finished"])


class EdgeServerTest(unittest.TestCase):
    """중앙 서버와 통신하지 않는 검사만 합니다 (통신 경로는 run_experiment.py 실행으로 검증)."""

    def setUp(self):
        self.run_dir = make_run_dir()
        self.client = edge.create_app(self.run_dir, "E1").test_client()

    def tearDown(self):
        shutil.rmtree(str(self.run_dir), ignore_errors=True)

    def test_errors(self):
        cases = [
            (submit(self.client, "C3", 1, 0, 200, [0, 0], 0.5), 403, "not_assigned"),
            (submit(self.client, "C1", 1, 1, 100, [0, 0], 0.5), 409, "version_mismatch"),
            (submit(self.client, "C1", 2, 1, 100, [0, 0], 0.5), 409, "round_mismatch"),
            (submit(self.client, "C1", 1, 0, 300, [0, 0], 0.5), 400, "bad_request"),
            (submit(self.client, "C1", 1, 0, 100, [0, 0]), 400, "bad_request"),
            (self.client.get("/model?requester_id=C3&round=1"), 403, "not_assigned"),
            (self.client.get("/model?requester_id=C1&round=2"), 409, "round_mismatch"),
        ]
        for response, status, code in cases:
            self.assertEqual((response.status_code, response.get_json()["error"]), (status, code))

    def test_central_unreachable_returns_502_and_logs_failure(self):
        submit(self.client, "C1", 1, 0, 100, [1, 2], 0.5)
        response = submit(self.client, "C2", 1, 0, 300, [3, 6], 0.5)
        self.assertEqual((response.status_code, response.get_json()["error"]), (502, "upstream_failed"))
        lines = (self.run_dir / "logs" / "comm.jsonl").read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[-1])
        self.assertEqual((record["src"], record["dst"], record["success"], record["error"]),
                         ("E1", "central", False, "connection_error"))


if __name__ == "__main__":
    unittest.main()
