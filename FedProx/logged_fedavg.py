"""Add measured learning logs to the upstream FedAvg training loop.

Training-loop structure is adapted from litian96/FedProx (MIT License).
Copyright (c) 2019. Tian Li. See UPSTREAM_FEDPROX_LICENSE.txt.
The upstream Model, Client, select_clients and aggregate implementations are reused.
"""

from time import perf_counter

import numpy as np
from flearn.trainers.fedavg import Server as UpstreamFedAvgServer
from training_logs import TrainingLogWriter, utc_now


def measured_ms(start):
    return (perf_counter() - start) * 1000.0


def finite_float(value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("A model metric is not finite.")
    return value


class LoggedFedAvgServer(UpstreamFedAvgServer):
    def __init__(self, params, learner, dataset, common_test, manifest, output_dir, experiment_id):
        super(LoggedFedAvgServer, self).__init__(params, learner, dataset)
        self.common_test = common_test
        self.manifest = manifest
        self.experiment_id = experiment_id
        self.log_writer = TrainingLogWriter(output_dir, experiment_id, manifest, self.num_rounds)
        self.digit_test_data = {}
        for digit in range(10):
            mask = common_test["y"] == digit
            self.digit_test_data[digit] = {"x": common_test["x"][mask], "y": common_test["y"][mask]}

    def evaluate_global(self):
        correct, loss = self.client_model.test(self.common_test)
        count = len(self.common_test["y"])
        per_digit = {}
        for digit, data in sorted(self.digit_test_data.items()):
            digit_count = len(data["y"])
            if digit_count:
                digit_correct, _ = self.client_model.test(data)
                per_digit[str(digit)] = {
                    "correct_count": int(digit_correct),
                    "accuracy": finite_float(float(digit_correct) / digit_count),
                }
            else:
                per_digit[str(digit)] = {"correct_count": 0, "accuracy": None}
        return {
            "correct_count": int(correct),
            "accuracy": finite_float(float(correct) / count),
            "loss": finite_float(loss),
            "per_digit": per_digit,
        }

    def train(self):
        writer = self.log_writer
        round_start = None
        try:
            self.client_model.set_params(self.latest_model)
            metrics_before = self.evaluate_global()
            writer.record_initial_model(metrics_before)
            print("Initial common-test accuracy: {:.2%}".format(metrics_before["accuracy"]))
            for index in range(self.num_rounds):
                round_number = index + 1
                round_start = perf_counter()
                # Keep the same selection and RNG calls as the upstream loop.
                _, selected = self.select_clients(index, num_clients=self.clients_per_round)
                np.random.seed(index)
                active = np.random.choice(selected, round(self.clients_per_round * (1 - self.drop_percent)), replace=False)
                writer.begin_round(round_number, index)
                solutions = []
                for client in active.tolist():
                    client_start = perf_counter()
                    record = {
                        "round": round_number,
                        "status": "running",
                        "input_model_version": index,
                        "target_global_model_version": round_number,
                        "started_at_utc": utc_now(),
                        "finished_at_utc": None,
                        "metrics": None,
                        "timing": None,
                    }
                    try:
                        phase = perf_counter()
                        client.set_params(self.latest_model)
                        model_load_ms = measured_ms(phase)
                        phase = perf_counter()
                        solution, stats = client.solve_inner(num_epochs=self.num_epochs, batch_size=self.batch_size)
                        local_training_ms = measured_ms(phase)
                        phase = perf_counter()
                        train_correct, train_loss, train_count = client.train_error_and_loss()
                        test_correct, test_loss = self.client_model.test(self.common_test)
                        evaluation_ms = measured_ms(phase)
                        record["metrics"] = {
                            "train_correct_count": int(train_correct),
                            "train_accuracy": finite_float(float(train_correct) / train_count),
                            "train_loss": finite_float(train_loss),
                            "common_test_correct_count": int(test_correct),
                            "common_test_accuracy": finite_float(float(test_correct) / len(self.common_test["y"])),
                            "common_test_loss": finite_float(test_loss),
                        }
                        record["timing"] = {
                            "model_load_ms": model_load_ms,
                            "local_training_ms": local_training_ms,
                            "evaluation_ms": evaluation_ms,
                            "duration_ms": measured_ms(client_start),
                        }
                        record.update({"status": "completed", "finished_at_utc": utc_now()})
                        solutions.append(solution)
                        self.metrics.update(rnd=index, cid=client.id, stats=stats)
                    except Exception as error:
                        record.update({
                            "status": "failed", "finished_at_utc": utc_now(),
                            "error": {"type": type(error).__name__, "message": str(error)},
                            "timing": {"duration_ms": measured_ms(client_start)},
                        })
                        writer.record_client(client.id, record)
                        raise
                    writer.record_client(client.id, record)
                    print("Round {} {}: train_loss={:.6f}, common_test_accuracy={:.2%}".format(
                        round_number, client.id, record["metrics"]["train_loss"], record["metrics"]["common_test_accuracy"]))

                phase = perf_counter()
                self.latest_model = self.aggregate(solutions)
                aggregation_ms = measured_ms(phase)
                phase = perf_counter()
                self.client_model.set_params(self.latest_model)
                global_metrics = self.evaluate_global()
                global_evaluation_ms = measured_ms(phase)
                writer.finish_round(round_number, global_metrics, {
                    "aggregation_ms": aggregation_ms,
                    "global_evaluation_ms": global_evaluation_ms,
                    "round_duration_ms": measured_ms(round_start),
                })
                metrics_before = global_metrics
                self.final_global_metrics = global_metrics
                print("Round {}/{} global: accuracy={:.2%}, loss={:.6f}".format(
                    round_number, self.num_rounds, global_metrics["accuracy"], global_metrics["loss"]))
                round_start = None

            # Preserve the final legacy Metrics structure for upstream callers.
            self.metrics.accuracies.append(self.test())
            self.metrics.train_accuracies.append(self.train_error_and_loss())
            writer.finish()
        except Exception as error:
            writer.fail(error, measured_ms(round_start) if round_start is not None else None)
            raise
