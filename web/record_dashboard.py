"""Record extra dashboard measurements using the team's Python 3.6 / TF 1.10 environment.

From the repository root: python web/record_dashboard.py
Select the printed output folder with "Open run folder" on the dashboard.
The normal server, assignment, optimizer, data loader and training writer are reused.
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "run_experiment.py").is_file() and (Path.cwd() / "run_experiment.py").is_file():
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "FedProx"))
sys.path.insert(0, str(ROOT))
SCRIPT = str(Path(__file__).resolve())


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    os.replace(str(tmp), str(path))


def peak_rss_mib():
    if os.name == "posix":
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1024.0 ** 2 if sys.platform == "darwin" else 1024.0)
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)]
            _fields_ += [(name, ctypes.c_size_t) for name in
                         ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                          "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                          "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        mem = Counters()
        mem.cb = ctypes.sizeof(mem)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if fn(kernel.GetCurrentProcess(), ctypes.byref(mem), mem.cb):
            return mem.PeakWorkingSetSize / 1024.0 ** 2
    return None


def measure_model(params, test):
    """Common-test confusion matrix, accuracy, digit recall and macro F1 for MCLR."""
    import numpy as np
    w, b = [np.asarray(p, dtype=np.float32) for p in params]
    pred = np.argmax(np.matmul(np.asarray(test["x"], dtype=np.float32), w) + b, axis=1)
    y = np.asarray(test["y"], dtype=np.int64)
    matrix = np.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    tp = np.diag(matrix).astype(float)
    target = matrix.sum(axis=1)
    denom = target + matrix.sum(axis=0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(10), where=denom != 0)
    return {"accuracy": float(tp.sum() / len(y)), "macro_f1": float(f1.mean()),
            "per_digit": {str(i): {"accuracy": float(tp[i] / target[i]) if target[i] else None}
                          for i in range(10)}}


def update_cosines(deltas):
    import numpy as np
    lengths = {k: float(np.linalg.norm(v)) for k, v in deltas.items()}
    matrix = {}
    for a, x in deltas.items():
        row = {}
        for b, y in deltas.items():
            denom = lengths[a] * lengths[b]
            row[b] = float(np.clip(np.dot(x, y) / denom, -1, 1)) if denom else None
        matrix[a] = row
    return matrix


def body_size(body):
    if body is None:
        return 0
    if isinstance(body, str):
        return len(body.encode("utf-8"))
    if isinstance(body, (bytes, bytearray, memoryview)):
        return len(body)
    return None


def capture_requests(original, run_dir, model_hook=None):
    """Measure successful HTTP body lengths. Each process has a separate append log."""
    lock = threading.Lock()
    path = Path(run_dir) / "logs" / ("dashboard-transfer-%d.jsonl" % os.getpid())

    def measured(session, logger, method, url, src, dst, endpoint, round_number,
                 model_version, timeout, **kwargs):
        response = original(session, logger, method, url, src, dst, endpoint,
                            round_number, model_version, timeout, **kwargs)
        item = {"round": int(round_number), "src": src, "dst": dst, "method": method,
                "endpoint": endpoint, "request_bytes": body_size(response.request.body),
                "response_bytes": len(response.content)}
        with lock, path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, separators=(",", ":")) + "\n")
        if model_hook is not None:
            model_hook(src, dst, method, endpoint, round_number, kwargs, response)
        return response
    return measured


def serve_recorded(run_dir, module, arguments):
    if module not in ("server.edge", "server.central"):
        raise ValueError("Unknown experiment server")
    import server.common as common
    common.timed_request = capture_requests(common.timed_request, run_dir)
    sys.argv = [module] + arguments
    runpy.run_module(module, run_name="__main__", alter_sys=True)


class ServerLauncher(object):
    """Apply instrumentation only to the child Flask processes launched by this run."""
    def __init__(self, run_dir):
        self.run_dir = run_dir

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def Popen(self, argv, **kwargs):
        if len(argv) >= 3 and argv[1] == "-m" and argv[2] in ("server.edge", "server.central"):
            argv = [argv[0], SCRIPT, "_server", str(self.run_dir), argv[2]] + argv[3:]
        return subprocess.Popen(argv, **kwargs)


def run_instrumented(run_dir, arguments):
    import numpy as np
    import run_experiment as runner
    from server.common import bytes_to_params
    from types import SimpleNamespace

    ctx = SimpleNamespace(test=None, received={}, deltas={}, global_params=None,
                          measurements={}, wall=0., cpu=0.)
    load = runner.load_pdf_mnist

    def load_data(*args, **kwargs):
        dataset, common_test, manifest = load(*args, **kwargs)
        ctx.test = common_test
        return dataset, common_test, manifest

    def observe(src, dst, method, endpoint, n, kw, response):
        if method == "GET" and endpoint == "/model":
            p = bytes_to_params(response.content)
            if src == runner.EVALUATOR_ID:
                ctx.global_params = p
            else:
                ctx.received[src] = p
        elif method == "POST" and endpoint == "/submit" and src in ctx.received:
            after = bytes_to_params(kw["files"]["weights"][1])
            before = ctx.received.pop(src)
            ctx.deltas[src] = np.concatenate([(a.astype(np.float64) - b).ravel()
                                              for a, b in zip(after, before)])

    class Writer(runner.HierarchicalLogWriter):
        def begin_round(self, n, version):
            ctx.deltas.clear()
            ctx.received.clear()
            ctx.global_params = None
            result = super(Writer, self).begin_round(n, version)
            ctx.wall, ctx.cpu = time.perf_counter(), time.process_time()
            return result

        def finish_round(self, n, metrics, timing):
            elapsed = time.perf_counter() - ctx.wall
            cpu = time.process_time() - ctx.cpu
            result = super(Writer, self).finish_round(n, metrics, timing)
            details = {"cpu_pct": 100 * cpu / elapsed if elapsed else None,
                       "peak_rss_mib": peak_rss_mib(), "update_cosine": update_cosines(ctx.deltas)}
            if ctx.global_params is not None:
                evaluation = measure_model(ctx.global_params, ctx.test)
                if abs(evaluation["accuracy"] - metrics["accuracy"]) > 1.0 / len(ctx.test["y"]):
                    raise ValueError("Dashboard evaluation disagrees with the common-test training log")
                details["macro_f1"] = evaluation["macro_f1"]
            ctx.measurements[str(n)] = details
            return result

    runner.load_pdf_mnist = load_data
    runner.HierarchicalLogWriter = Writer
    runner.timed_request = capture_requests(runner.timed_request, run_dir, observe)
    runner.subprocess = ServerLauncher(run_dir)
    sys.argv = ["run_experiment.py"] + arguments
    runner.main()

    initial = bytes_to_params((run_dir / "initial_model.npz").read_bytes())
    ctx.measurements["0"] = {"macro_f1": measure_model(initial, ctx.test)["macro_f1"]}
    transfers = []
    for path in sorted((run_dir / "logs").glob("dashboard-transfer-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            transfers.extend(json.loads(line) for line in stream if line.strip())
    index_path = run_dir / "logs" / "index.json"
    index = read_json(index_path)
    sidecar = {"schema_version": 1, "experiment_id": index["experiment_id"],
               "scope": "trainer process CPU and peak RSS; successful HTTP bodies exclude headers",
               "rounds": ctx.measurements, "transfers": transfers}
    write_json(run_dir / "logs" / "dashboard-extra.json", sidecar)
    index["dashboard_file"] = "dashboard-extra.json"
    write_json(index_path, index)
    for path in sorted((run_dir / "logs").glob("dashboard-transfer-*.jsonl")):
        path.unlink()


def q_aggregate(base, client_solutions, lr, q):
    """q-FedAvg, Li et al., ICLR 2020, Algorithm 1. All six project clients participate."""
    import numpy as np
    l_const = 1.0 / lr
    total_h = 0.
    deltas = [np.zeros_like(v, dtype=np.float64) for v in base]
    for count, local, before_loss in client_solutions:
        loss = max(float(before_loss), 1.e-10)
        grad = [(a.astype(np.float64) - b) * l_const for a, b in zip(base, local)]
        norm_sq = sum(float(np.dot(g.ravel(), g.ravel())) for g in grad)
        power = loss ** q
        total_h += count * (q * loss ** (q - 1) * norm_sq + l_const * power)
        for acc, g in zip(deltas, grad):
            acc += count * power * g
    if not math.isfinite(total_h) or total_h <= 0:
        raise ValueError("q-FedAvg denominator must be finite and positive")
    return [(w.astype(np.float64) - d / total_h).astype(w.dtype) for w, d in zip(base, deltas)]


def independent_comparison(run_dir, mode, q=1.0):
    """Use the project optimizer, batches, test set and saved initial parameters in a separate execution."""
    import numpy as np
    import tensorflow as tf
    import random
    from flearn.models.mnist.mclr import Model
    from flearn.optimizer.pgd import PerturbedGradientDescent
    from pdf_mnist_loader import load_pdf_mnist
    from server.common import bytes_to_params, weighted_average
    cfg = read_json(run_dir / "run_config.json")
    assignment = read_json(run_dir / cfg["assignment_file"])
    dataset, common_test, _ = load_pdf_mnist(Path(cfg["data_dir"]))
    train = dataset[2]
    ids = sorted(train)
    initial = bytes_to_params((run_dir / "initial_model.npz").read_bytes())
    edges = sorted(assignment["edges"])
    groups = {e: sorted(assignment["edges"][e]["client_ids"]) for e in edges}
    if mode == "qfedavg":
        groups = {"qfedavg": ids}
    proximal = mode == "regional" and cfg["algorithm"] == "fedprox"
    lr = cfg["learning_rate"]
    random.seed(1 + cfg["seed"])
    np.random.seed(12 + cfg["seed"])
    tf.set_random_seed(123 + cfg["seed"])
    opt = PerturbedGradientDescent(lr, cfg["mu"]) if proximal else tf.train.GradientDescentOptimizer(lr)
    tf.reset_default_graph()
    model = Model(10, opt, cfg["seed"])
    states = {group: [v.copy() for v in initial] for group in groups}
    results = {group: [dict(measure_model(initial, common_test), round=0)] for group in groups}
    try:
        for n in range(1, cfg["num_rounds"] + 1):
            for group, members in sorted(groups.items()):
                start = time.perf_counter()
                base = states[group]
                solutions, local_test = [], []
                for cid in members:
                    data = train[cid]
                    model.set_params(base)
                    if proximal:
                        opt.set_params(base, model)
                    before_loss = model.test(data)[1] if mode == "qfedavg" else None
                    solution, _ = model.solve_inner(data, num_epochs=cfg["num_epochs"], batch_size=cfg["batch_size"])
                    solutions.append((len(data["y"]), solution, before_loss))
                    if mode == "qfedavg":
                        correct, _ = model.test(common_test)
                        local_test.append(float(correct) / len(common_test["y"]))
                if mode == "qfedavg":
                    updated = q_aggregate(base, solutions, lr, q)
                else:
                    updated = weighted_average([(count, sol) for count, sol, _ in solutions])
                states[group] = updated
                stats = measure_model(updated, common_test)
                stats.update({"round": n, "duration_ms": (time.perf_counter() - start) * 1000})
                if local_test:
                    stats["low"] = float(np.percentile(local_test, 10))
                results[group].append(stats)
    finally:
        model.close()
    return results


def add_baselines(run_dir):
    side_path = run_dir / "logs" / "dashboard-extra.json"
    extra = read_json(side_path)
    regional = independent_comparison(run_dir, "regional")
    extra["regional"] = [{"edge": edge, "rounds": values} for edge, values in sorted(regional.items())]
    write_json(side_path, extra)
    if read_json(run_dir / "run_config.json")["algorithm"] == "fedavg":
        q = independent_comparison(run_dir, "qfedavg", q=1.)
        extra["comparators"] = [{"id": "qfedavg", "kind": "algorithm", "q": 1,
                                 "label": "q-FedAvg · q=1 · in-process",
                                 "rounds": q["qfedavg"]}]
        write_json(side_path, extra)


def run_suite():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--assignment", choices=("preference", "random"), default="preference")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not (ROOT / "run_experiment.py").is_file():
        parser.error("Save this file inside the repository's web folder")
    import yaml
    from pdf_mnist_loader import load_pdf_mnist
    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    data_dir = ROOT / cfg["data_dir"]
    needs_split = not (data_dir / "split_manifest.json").is_file() or not any(data_dir.rglob("*.npz"))
    if not needs_split:
        try:
            load_pdf_mnist(data_dir)
        except FileNotFoundError:
            needs_split = True
    if needs_split:
        prep = ROOT / "FedProx" / "prepare_mnist_split.py"
        subprocess.check_call([sys.executable, str(prep)], cwd=str(prep.parent))
        load_pdf_mnist(data_dir)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = ROOT / "runs" / ("dashboard-" + stamp)
    output.mkdir(parents=True)
    for alg in ("fedavg", "fedprox"):
        name = "dashboard_{}_{}_s{}_{}".format(args.assignment, alg, args.seed, stamp)
        directory = output / name
        cmd = [sys.executable, SCRIPT, "_capture", str(directory),
               "--config", str(args.config.resolve()), "--output-root", str(output),
               "--experiment-id", name, "--algorithm", alg, "--assignment", args.assignment,
               "--rounds", str(args.rounds), "--seed", str(args.seed)]
        subprocess.check_call(cmd, cwd=str(ROOT))
        subprocess.check_call([sys.executable, "-m", "server.verify_run", str(directory)], cwd=str(ROOT))
        subprocess.check_call([sys.executable, SCRIPT, "_baselines", str(directory)], cwd=str(ROOT))
    print("Open this folder in the dashboard: {}".format(output))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_server":
        serve_recorded(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    elif len(sys.argv) > 1 and sys.argv[1] == "_capture":
        run_instrumented(Path(sys.argv[2]), sys.argv[3:])
    elif len(sys.argv) > 1 and sys.argv[1] == "_baselines":
        add_baselines(Path(sys.argv[2]))
    else:
        run_suite()
