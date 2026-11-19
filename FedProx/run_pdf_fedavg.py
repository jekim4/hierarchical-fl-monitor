"""NPZ 분할 데이터로 공개 FedAvg를 실행합니다 (Python 3.6 / TF 1.10).

이 파일과 pdf_mnist_loader.py를 FedProx의 main.py 옆에 놓으세요.
    python run_pdf_fedavg.py --rounds 2
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import uuid

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from pdf_mnist_loader import load_pdf_mnist

OPTIMIZERS = ['fedavg', 'fedprox']

def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Connect Project 1 MNIST NPZ data to upstream FedAvg.")
    parser.add_argument("--data-dir", type=Path, default=project_dir / "data" / "mnist" / "project_split_seed42_n1200")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--experiment-id", type=str, default=None)
    parser.add_argument("--check-data-only", action="store_true")
    parser.add_argument("--optimizer", type=str, choices=OPTIMIZERS, default="fedavg")
    parser.add_argument("--mu", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.rounds, args.epochs, args.batch_size) < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("rounds/epochs/batch-size and learning-rate must be positive.")
    if not 0 <= args.seed <= 2 ** 32 - 124:
        parser.error("seed must be in [0, 2**32 - 124].")
    if not np.isfinite(args.mu) or args.mu < 0:
        parser.error("mu must be finite and non-negative.")

    dataset, common_test, manifest = load_pdf_mnist(args.data_dir)
    if args.check_data_only:
        print("PASS: shapes, labels, source indices, equal client sizes and common test data.")
        return

    # 학습과 집계는 공개 저장소의 기존 구현을 그대로 불러옵니다.
    import tensorflow as tf
    from flearn.models.mnist.mclr import Model
    from logged_fedavg import LoggedFedAvgServer

    if tf.__version__.split(".")[:2] != ["1", "10"]:
        raise RuntimeError("Use the fedprox environment with TensorFlow 1.10.x.")
    tf.logging.set_verbosity(tf.logging.ERROR)
    random.seed(1 + args.seed)
    np.random.seed(12 + args.seed)
    tf.set_random_seed(123 + args.seed)
    params = {
        "dataset": "mnist", "model": "mclr", "optimizer": args.optimizer,
        "model_params": (10,), "seed": args.seed,
        "num_rounds": args.rounds, "eval_every": 1,
        "clients_per_round": 6, "drop_percent": 0.0,
        "num_epochs": args.epochs, "num_iters": 1,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "mu": args.mu if args.optimizer == "fedprox" else 0.0,
    }
    run_tag = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    experiment_id = args.experiment_id or "pdf_fedavg_" + run_tag
    output = args.output or project_dir / "runs" / ("pdf_fedavg_" + run_tag)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; choose a new --output path.")
    output.mkdir(parents=True, exist_ok=True)
    config = dict(params)
    config.update({
        "schema_version": 2,
        "experiment_id": experiment_id,
        "data_dir": str(args.data_dir.resolve()),
        "data_split_seed": manifest["seed"],
        "source_mnist_sha256": manifest["source_sha256"],
        "split_manifest_sha256": hashlib.sha256((args.data_dir / "split_manifest.json").read_bytes()).hexdigest(),
        "preprocessing": "uint8 [N,28,28] -> float32 [N,784], divide by 255",
        "total_training_samples": int(sum(len(v["y"]) for v in dataset[2].values())),
        "architecture": "single central aggregation with per-client and per-round logs",
        "transport": "in_process",
        "http_communication_measured": False,
        "log_index": "logs/index.json",
    })
    with (output / "run_config.json").open("w", encoding="utf-8") as destination:
        json.dump(config, destination, ensure_ascii=False, indent=2)

    server_class = LoggedFedAvgServer

    if args.optimizer == "fedprox":
        from flearn.optimizer.pgd import PerturbedGradientDescent

        class LoggedFedProxServer(LoggedFedAvgServer):
            def __init__(self, params, learner, dataset, common_test, manifest,
                         output_dir, experiment_id):
                def build_model(num_classes, _optimizer, seed):
                    self.inner_opt = PerturbedGradientDescent(
                        params["learning_rate"], params["mu"]
                    )
                    return learner(num_classes, self.inner_opt, seed)

                super().__init__(
                    params, build_model, dataset, common_test, manifest,
                    output_dir, experiment_id
                )

            def select_clients(self, round_index, num_clients=20):
                self.inner_opt.set_params(self.latest_model, self.client_model)
                return super().select_clients(round_index, num_clients=num_clients)

        server_class = LoggedFedProxServer

    server = server_class(params, Model, dataset, common_test, manifest, output, experiment_id)
    server.train()
    # Final metrics have already been measured and stored in the last round file.
    final_metrics = server.final_global_metrics
    result = {
        "schema_version": 2,
        "experiment_id": experiment_id,
        "completed_rounds": args.rounds,
        "final_round_file": "logs/rounds/round_{:04d}.json".format(args.rounds),
        "final_model_file": "final_model.npz",
        "log_index": "logs/index.json",
    }
    np.savez_compressed(str(output / "final_model.npz"), **dict(
        ("p{}".format(i), values) for i, values in enumerate(server.latest_model)))
    with (output / "result.json").open("w", encoding="utf-8") as destination:
        json.dump(result, destination, ensure_ascii=False, indent=2)
    print("Final common-test accuracy: {:.2%}".format(final_metrics["accuracy"]))
    print("Final common-test loss: {:.6f}".format(final_metrics["loss"]))
    print("Results: " + str(output.resolve()))
    print("Client logs: " + str((output / "logs" / "clients").resolve()))
    print("Round logs: " + str((output / "logs" / "rounds").resolve()))


if __name__ == "__main__":
    main()
