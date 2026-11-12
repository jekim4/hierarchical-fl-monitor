"""Write experiment, per-client and per-round JSON logs (Python 3.6)."""

from datetime import datetime
import json
from pathlib import Path


def utc_now():
    return datetime.utcnow().isoformat(timespec="milliseconds") + "Z"


def write_json(path, value):
    """Readers see either the previous complete file or the next complete file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as destination:
        json.dump(value, destination, ensure_ascii=False, indent=2, allow_nan=False)
        destination.write("\n")
    temporary.replace(path)


class TrainingLogWriter(object):
    def __init__(self, output_dir, experiment_id, manifest, num_rounds):
        self.root = Path(output_dir) / "logs"
        self.experiment_id = experiment_id
        self.current_round = None
        created_at = utc_now()
        self.clients = {}
        client_files = {}
        for client_id in sorted(manifest["clients"]):
            info = manifest["clients"][client_id]
            client_files[client_id] = "clients/" + client_id + ".json"
            document = {
                "schema_version": 2,
                "experiment_id": experiment_id,
                "client_id": client_id,
                "edge_id": None,
                "num_train_samples": info["num_samples"],
                "digit_counts": info["digit_counts"],
                "records": [],
            }
            self.clients[client_id] = document
            write_json(self.root / client_files[client_id], document)
        self.index = {
            "schema_version": 2,
            "experiment_id": experiment_id,
            "status": "running",
            "created_at_utc": created_at,
            "updated_at_utc": created_at,
            "completed_rounds": 0,
            "latest_completed_round": None,
            "run_config_file": "../run_config.json",
            "initial_model_file": None,
            "client_logs": client_files,
            "round_logs": [],
            "units": {"accuracy": "fraction_0_to_1", "duration": "ms"},
            "evaluation": {
                "dataset": "common_test",
                "num_samples": manifest["common_test"]["num_samples"],
                "digit_counts": manifest["common_test"]["digit_counts"],
            },
        }
        self._save_index()

    def _save_index(self):
        self.index["updated_at_utc"] = utc_now()
        write_json(self.root / "index.json", self.index)

    def _save_round(self):
        filename = "rounds/round_{:04d}.json".format(self.current_round["round"])
        write_json(self.root / filename, self.current_round)
        return filename

    def record_initial_model(self, metrics):
        document = {
            "schema_version": 2,
            "experiment_id": self.experiment_id,
            "round": 0,
            "model_version": 0,
            "evaluated_at_utc": utc_now(),
            "global_model_metrics": metrics,
        }
        write_json(self.root / "initial_model.json", document)
        self.index["initial_model_file"] = "initial_model.json"
        self._save_index()

    def begin_round(self, round_number, model_version):
        self.current_round = {
            "schema_version": 2,
            "experiment_id": self.experiment_id,
            "round": round_number,
            "status": "running",
            "started_at_utc": utc_now(),
            "finished_at_utc": None,
            "input_model_version": model_version,
            "output_model_version": None,
            "client_record_refs": [],
            "input_metrics_ref": "initial_model.json" if round_number == 1 else "rounds/round_{:04d}.json".format(round_number - 1),
            "global_model_metrics": None,
            "timing": None,
        }
        filename = self._save_round()
        self.index["round_logs"].append({"round": round_number, "status": "running", "file": filename})
        self._save_index()

    def record_client(self, client_id, record):
        if record["round"] != self.current_round["round"]:
            raise ValueError("Client record belongs to a different round.")
        record_index = len(self.clients[client_id]["records"])
        self.clients[client_id]["records"].append(record)
        write_json(self.root / self.index["client_logs"][client_id], self.clients[client_id])
        self.current_round["client_record_refs"].append({"client_id": client_id, "record_index": record_index})
        self._save_round()

    def finish_round(self, model_version, metrics, timing):
        self.current_round.update({
            "status": "completed",
            "finished_at_utc": utc_now(),
            "output_model_version": model_version,
            "global_model_metrics": metrics,
            "timing": timing,
        })
        self._save_round()
        self.index["round_logs"][-1]["status"] = "completed"
        self.index["round_logs"][-1]["model_version"] = model_version
        self.index["completed_rounds"] += 1
        self.index["latest_completed_round"] = self.current_round["round"]
        self._save_index()

    def fail(self, error, duration_ms=None):
        details = {"type": type(error).__name__, "message": str(error)}
        if self.current_round is not None and self.current_round["status"] == "running":
            self.current_round.update({
                "status": "failed", "finished_at_utc": utc_now(), "error": details,
                "timing": {"round_duration_ms": duration_ms},
            })
            self._save_round()
            self.index["round_logs"][-1]["status"] = "failed"
        self.index.update({"status": "failed", "finished_at_utc": utc_now(), "error": details})
        self._save_index()

    def finish(self):
        self.index.update({"status": "completed", "finished_at_utc": utc_now()})
        self._save_index()
