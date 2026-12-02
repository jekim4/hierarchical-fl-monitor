"""단일 중앙 구조의 FedAvg와 FedProx μ=0.01, 0.1, 1을 비교합니다.

예시 실행 명령 (저장소 최상위 폴더 기준):

    python -m experiments.compare_fedprox_mu --runs logs/sample_central_fedavg logs/sample_fedprox_mu001 logs/sample_fedprox_mu01 logs/sample_fedprox_mu1

--runs에는 학습을 완료한 네 실험 결과 폴더를 지정합니다.
예시 경로는 실제 로그 폴더 경로로 바꿔야 합니다.
알고리즘과 μ는 run_config.json에서 읽으므로 입력 순서는 상관없습니다.
기본 출력 폴더는 reports/fedprox_mu_comparison이며 한글 MD, JSON, 영어 PNG를 생성합니다.
필요 라이브러리는 matplotlib입니다 (Python 3.6에서는 matplotlib==3.3.4).
--strict는 비교 조건이 다르거나 확인할 수 없을 때 생성을 중단합니다.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "experiments" else HERE
DIGITS = [str(d) for d in range(10)]
EXPECTED_RUNS = (("fedavg", 0.0), ("fedprox", 0.01),
                 ("fedprox", 0.1), ("fedprox", 1.0))
COLORS = ("#475569", "#2a6f97", "#d99b25", "#d1495b")
CENTRAL_ARCHITECTURE = "single central aggregation with per-client and per-round logs"
CENTRAL_ARCHITECTURES = (
    CENTRAL_ARCHITECTURE,
    "single central FedAvg with per-client and per-round logs",
)
# 실행 코드의 버전에 따른 설정 키 이름 차이를 처리합니다.
CONDITIONS = [
    ("dataset", ("dataset",)), ("model", ("model",)),
    ("seed", ("seed",)), ("num_rounds", ("num_rounds", "rounds")),
    ("num_epochs", ("num_epochs", "epochs")),
    ("batch_size", ("batch_size",)), ("learning_rate", ("learning_rate",)),
    ("data_split_seed", ("data_split_seed", "split_seed")),
    ("split_manifest_sha256", ("split_manifest_sha256",)),
    ("total_training_samples", ("total_training_samples",)),
    ("architecture", ("architecture",)),
    ("transport", ("transport",)),
    ("http_communication_measured", ("http_communication_measured",)),
    ("clients_per_round", ("clients_per_round",)),
    ("drop_percent", ("drop_percent",)),
    ("source_mnist_sha256", ("source_mnist_sha256",)),
    ("preprocessing", ("preprocessing",)),
]
OPTIONAL_CONDITIONS = [
    ("model_params", ("model_params",)),
    ("num_iters", ("num_iters",)),
    ("eval_every", ("eval_every",)),
    ("assignment", ("assignment", "assignment_method")),
]


def load(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        return json.load(source)


def get_setting(config, names):
    return next((config[k] for k in names if config.get(k) is not None), None)


def finite_number(value, field, minimum=None, maximum=None):
    if isinstance(value, bool):
        raise ValueError("{} must be a number, not a boolean".format(field))
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError("{} must be a finite number".format(field))
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(field))
    if minimum is not None and result < minimum:
        raise ValueError("{} must be >= {}".format(field, minimum))
    if maximum is not None and result > maximum:
        raise ValueError("{} must be <= {} (use fractions, not percentages)".format(field, maximum))
    return result


def training_curve(documents):
    """라운드별 전역 모델의 정확도·손실·숫자별 정확도를 추출합니다."""
    rows = []
    for doc in documents:
        if doc.get("status", "completed") != "completed":
            raise ValueError("A round is not completed; finish training before comparison")
        raw_round = finite_number(doc["round"], "round", 0)
        if raw_round != int(raw_round):
            raise ValueError("Round IDs must be integers")
        metrics = doc["global_model_metrics"]
        per_digit = metrics.get("per_digit") or {}
        digits = []
        for digit in DIGITS:
            info = per_digit.get(digit) if isinstance(per_digit, dict) else per_digit[int(digit)]
            value = info.get("accuracy") if isinstance(info, dict) else info
            digits.append(None if value is None else finite_number(value, "per_digit accuracy", 0, 1))
        duration = (doc.get("timing") or {}).get("round_duration_ms")
        rows.append({
            "round": int(raw_round),
            "accuracy": finite_number(metrics["accuracy"], "accuracy", 0, 1),
            "loss": finite_number(metrics["loss"], "loss", 0),
            "per_digit": digits,
            "round_duration_ms": None if duration is None else finite_number(duration, "round_duration_ms", 0),
        })
    rows.sort(key=lambda row: row["round"])
    if len({row["round"] for row in rows}) != len(rows):
        raise ValueError("Duplicate round IDs in the index")
    if not any(row["round"] > 0 for row in rows):
        raise ValueError("No completed training rounds in the index")
    return rows


def load_run(run_dir):
    run_dir = Path(run_dir).resolve()
    config = load(run_dir / "run_config.json")
    raw_algorithm = get_setting(config, ("optimizer", "algorithm"))
    algorithm = str(raw_algorithm).lower().replace("_", "").replace("-", "")
    if algorithm not in ("fedavg", "fedprox"):
        raise ValueError("{}: optimizer/algorithm must be FedAvg or FedProx, found {!r}".format(
            run_dir, raw_algorithm))
    if config.get("architecture") not in CENTRAL_ARCHITECTURES or config.get("transport") != "in_process":
        raise ValueError("{}: expected a single central in-process run; "
                         "use FedProx/run_pdf_fedavg.py".format(run_dir))
    mu = finite_number(config.get("mu"), "mu", 0)
    if algorithm == "fedavg" and mu != 0:
        raise ValueError("{}: the FedAvg baseline must have mu=0".format(run_dir))
    logs = run_dir / "logs"
    index = load(logs / "index.json")
    if index.get("status", "completed") != "completed":
        raise ValueError("{}: run status is {!r}, not completed".format(run_dir, index.get("status")))
    references = ([index["initial_model_file"]] if index.get("initial_model_file") else [])
    references += [entry["file"] if isinstance(entry, dict) else entry for entry in index["round_logs"]]
    documents = [load(logs / ref) for ref in references]
    try:
        curve = training_curve(documents)
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise ValueError("{}: invalid round log: {}".format(run_dir, error))
    trained = [row for row in curve if row["round"] > 0]
    durations = [row["round_duration_ms"] for row in trained if row["round_duration_ms"] is not None]
    best = max(trained, key=lambda row: row["accuracy"])
    label = "FedAvg" if algorithm == "fedavg" else "FedProx (mu={:g})".format(mu)
    return {"dir": str(run_dir), "config": config, "algorithm": algorithm, "mu": mu,
            "evaluation": index.get("evaluation"),
            "index_completed_rounds": index.get("completed_rounds"),
            "label": label, "curve": curve,
            "summary": {"algorithm": algorithm, "mu": mu, "final_round": trained[-1]["round"],
                        "completed_rounds": len(trained), "final_accuracy": trained[-1]["accuracy"],
                        "final_loss": trained[-1]["loss"], "best_accuracy": best["accuracy"],
                        "best_round": best["round"], "timed_rounds": len(durations),
                        "mean_round_ms": sum(durations) / len(durations) if durations else None}}


def order_runs(runs):
    """FedAvg 기준과 지정한 세 μ를 검사하고 표·그래프의 순서를 맞춥니다."""
    ordered = []
    for algorithm, mu in EXPECTED_RUNS:
        matches = [run for run in runs if run["algorithm"] == algorithm
                   and math.isclose(run["mu"], mu, rel_tol=1e-9, abs_tol=1e-12)]
        if len(matches) != 1:
            raise ValueError("Expected one FedAvg run (mu=0) and one FedProx run each "
                             "for mu=0.01, 0.1 and 1; found {}".format(
                                 [(run["algorithm"], run["mu"]) for run in runs]))
        ordered.append(matches[0])
    if len(runs) != len(EXPECTED_RUNS):
        raise ValueError("Exactly four completed runs are required")
    return ordered


def compare_conditions(runs):
    conditions, warnings = [], []
    for key, aliases in CONDITIONS + OPTIONAL_CONDITIONS:
        values = [get_setting(run["config"], aliases) for run in runs]
        if key == "architecture":
            values = [CENTRAL_ARCHITECTURE if value in CENTRAL_ARCHITECTURES else value
                      for value in values]
        if key in {item[0] for item in OPTIONAL_CONDITIONS} and all(v is None for v in values):
            continue
        status = "Unknown" if any(v is None for v in values) else ("Same" if all(v == values[0] for v in values) else "Different")
        conditions.append({"field": key, "values": values, "status": status})
        if status != "Same":
            warnings.append("{}: {} across the runs.".format(key, status.lower()))

    evaluations = [run["evaluation"] for run in runs]
    evaluation_status = "Unknown" if any(value is None for value in evaluations) else ("Same" if all(value == evaluations[0] for value in evaluations) else "Different")
    conditions.append({"field": "common_test_evaluation", "values": evaluations, "status": evaluation_status})
    if evaluation_status != "Same":
        warnings.append("Common-test evaluation metadata: {} across the runs.".format(evaluation_status.lower()))

    round_sets = [[row["round"] for row in run["curve"] if row["round"] > 0] for run in runs]
    if any(rounds != round_sets[0] for rounds in round_sets[1:]):
        warnings.append("Completed round IDs differ; final results may refer to different rounds.")
    for run, rounds in zip(runs, round_sets):
        planned = get_setting(run["config"], ("num_rounds", "rounds"))
        if rounds != list(range(1, rounds[-1] + 1)):
            warnings.append("{}: completed rounds contain gaps.".format(run["label"]))
        if planned is not None and planned != len(rounds):
            warnings.append("{}: {} completed rounds, configured {}.".format(run["label"], len(rounds), planned))
        if run["index_completed_rounds"] is not None and run["index_completed_rounds"] != len(rounds):
            warnings.append("{}: index completed_rounds disagrees with the round log count.".format(run["label"]))
        if run["config"].get("http_communication_measured") is True:
            warnings.append("{}: HTTP communication was measured; check that this is the intended central run.".format(run["label"]))
        if str(run["config"].get("transport", "")).lower() in ("http", "flask"):
            warnings.append("{}: transport is HTTP/Flask; check the aggregation structure.".format(run["label"]))

    initial = [next((row for row in run["curve"] if row["round"] == 0), None) for run in runs]
    if any(row is None for row in initial):
        initial_status = "Unknown (round 0 missing)"
        warnings.append("Round-0 metrics are missing in at least one run.")
    else:
        signatures = [(row["accuracy"], row["loss"], row["per_digit"]) for row in initial]
        initial_status = "Same" if all(value == signatures[0] for value in signatures) else "Different"
        if initial_status == "Different":
            warnings.append("Round-0 evaluation metrics differ; check initialization and evaluation data.")
    return conditions, warnings, initial_status


def cell(value):
    if value is None:
        return "N/A"
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=True, sort_keys=True)
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(header, rows):
    """Markdown 표를 만듭니다."""
    return "\n".join(["| " + " | ".join(cell(x) for x in header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(cell(x) for x in row) + " |" for row in rows])


def formatted(value, digits=4):
    return "N/A" if value is None else ("{:." + str(digits) + "f}").format(value)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    return pyplot


def draw_figures(out, runs, plt):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    baseline = {row["round"]: row for row in runs[0]["curve"]}
    for i, run in enumerate(runs):
        curve = run["curve"]
        xs = [row["round"] for row in curve]
        axes[0].plot(xs, [100 * row["accuracy"] for row in curve], color=COLORS[i], label=run["label"])
        axes[1].plot(xs, [row["loss"] for row in curve], color=COLORS[i], label=run["label"])
        if i:
            shared = [row for row in curve if row["round"] in baseline]
            axes[2].plot([row["round"] for row in shared],
                         [100 * (row["accuracy"] - baseline[row["round"]]["accuracy"]) for row in shared],
                         color=COLORS[i], label=run["label"])
    axes[2].axhline(0, color="#999999", linewidth=1, linestyle="--")
    titles = ("Global test accuracy", "Global test loss", "Accuracy difference vs FedAvg")
    for ax, title, ylabel in zip(axes, titles, ("Accuracy (%)", "Loss", "Difference (percentage points)")):
        ax.set_title(title)
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.25)
        ax.legend()
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(str(out / "fig_training.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, factor, title in zip(axes, ("final_accuracy", "final_loss"), (100, 1),
                                    ("Final global test accuracy (%)", "Final global test loss")):
        values = [run["summary"][key] * factor for run in runs]
        bars = ax.bar(range(len(runs)), values, color=COLORS)
        for bar, value in zip(bars, values):
            ax.annotate("{:.4f}".format(value), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([run["label"].replace(" (", "\n(") for run in runs], fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, max(max(values) * 1.18, 0.01))
        ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(str(out / "fig_final_metrics.png"), dpi=160)
    plt.close(fig)

    if not any(value is not None for run in runs for value in run["curve"][-1]["per_digit"]):
        return False
    fig, ax = plt.subplots(figsize=(11, 4.5))
    width = .8 / len(runs)
    for i, run in enumerate(runs):
        values = [float("nan") if value is None else 100 * value for value in run["curve"][-1]["per_digit"]]
        ax.bar([d + (i - (len(runs) - 1) / 2) * width for d in range(10)], values, width, color=COLORS[i], label=run["label"])
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-digit test accuracy at each run's final round")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(str(out / "fig_per_digit.png"), dpi=160)
    plt.close(fig)
    return True


REPORT_FIELDS_KO = {
    "dataset": "데이터셋", "model": "모델", "seed": "학습 시드",
    "num_rounds": "학습 라운드 수", "num_epochs": "로컬 에포크 수",
    "batch_size": "배치 크기", "learning_rate": "학습률",
    "data_split_seed": "데이터 분할 시드", "split_manifest_sha256": "데이터 분할 기록 해시",
    "total_training_samples": "전체 학습 표본 수", "architecture": "집계 구조",
    "transport": "실행·통신 방식", "http_communication_measured": "HTTP 통신 측정 여부",
    "clients_per_round": "라운드당 참여 클라이언트 수", "drop_percent": "클라이언트 탈락 비율",
    "source_mnist_sha256": "원본 MNIST 해시", "preprocessing": "데이터 전처리",
    "model_params": "모델 설정", "num_iters": "로컬 반복 횟수",
    "eval_every": "평가 주기", "assignment": "배정 방식",
    "common_test_evaluation": "공통 시험 데이터 정보",
}
REPORT_STATUS_KO = {"Same": "동일", "Different": "다름", "Unknown": "확인 불가",
                    "Unknown (round 0 missing)": "확인 불가 (라운드 0 기록 없음)"}


def report_warning_ko(message):
    """JSON 필드와 콘솔 메시지를 유지하고 보고서에 표시할 경고만 한글로 바꿉니다."""
    for status, translated in (("unknown", "확인 불가"), ("different", "다름")):
        ending = ": {} across the runs.".format(status)
        if message.endswith(ending):
            field = message[:-len(ending)]
            name = "공통 시험 데이터 정보" if field == "Common-test evaluation metadata" else REPORT_FIELDS_KO.get(field, field)
            return "{}: 실험 간 비교 결과가 '{}'입니다.".format(name, translated)
    fixed = {
        "Completed round IDs differ; final results may refer to different rounds.":
            "완료된 라운드 번호가 실험마다 다릅니다. 최종 결과가 서로 다른 라운드의 값일 수 있습니다.",
        "Round-0 metrics are missing in at least one run.":
            "일부 실험에 학습 전 평가값(라운드 0)이 없습니다.",
        "Round-0 evaluation metrics differ; check initialization and evaluation data.":
            "학습 전 평가값(라운드 0)이 다릅니다. 모델 초기화와 평가 데이터를 확인하세요.",
    }
    if message in fixed:
        return fixed[message]
    label, separator, detail = message.partition(": ")
    details = {
        "completed rounds contain gaps.": "완료된 라운드 번호 중 누락된 번호가 있습니다.",
        "index completed_rounds disagrees with the round log count.":
            "index.json의 완료 라운드 수가 실제 라운드 로그 수와 다릅니다.",
        "HTTP communication was measured; check that this is the intended central run.":
            "HTTP 통신이 측정되었습니다. 비교 대상이 의도한 단일 중앙 실행인지 확인하세요.",
        "transport is HTTP/Flask; check the aggregation structure.":
            "통신 방식이 HTTP/Flask입니다. 집계 구조를 확인하세요.",
    }
    if separator and detail in details:
        return "{}: {}".format(label.replace("mu=", "μ="), details[detail])
    match = re.match(r"^(.+): (\d+) completed rounds, configured (.+)\.$", message)
    if match:
        return "{}: 실제 완료 라운드는 {}개이며, 설정값은 {}개입니다.".format(
            match.group(1).replace("mu=", "μ="), match.group(2), match.group(3))
    return message


def report_condition_value_ko(field, value):
    if isinstance(value, bool):
        return "예" if value else "아니요"
    if field == "architecture" and value in CENTRAL_ARCHITECTURES:
        return "단일 중앙 집계 (클라이언트별·라운드별 로그 기록)"
    if field == "transport" and value == "in_process":
        return "프로세스 내부 실행"
    if field == "preprocessing" and value == "uint8 [N,28,28] -> float32 [N,784], divide by 255":
        return "uint8 [N,28,28] → float32 [N,784] 변환 후 255로 나눔"
    return value


def write_markdown(out, runs, conditions, warnings, initial_status, per_digit_figure):
    labels = [run["label"].replace("mu=", "μ=") for run in runs]
    summaries = [run["summary"] for run in runs]
    lines = ["# FedAvg·FedProx 비교 보고서", "",
             "동일한 단일 중앙 집계 구조에서 FedAvg와 FedProx μ=0.01, 0.1, 1의 학습 결과를 비교합니다.", "",
             "수치는 지정한 실험 폴더의 로그에서 읽었습니다. 정확도는 백분율(%), 정확도 차이는 퍼센트포인트(%p)로 표시합니다.", "",
             "## 1. 실험과 비교 조건", "",
             table(["실험", "원본 결과 폴더"], [[label, run["dir"]] for label, run in zip(labels, runs)]), "",
             "FedAvg(μ=0)를 기준으로 세 FedProx 실험을 비교합니다. 데이터 분할, 모델 초기화, 학습 시드와 나머지 학습 조건을 동일하게 유지해야 합니다.", "",
             "FedProx는 로컬 목적함수에 (μ/2) × ||w − w_global||²를 추가합니다. μ=0이면 근접항이 사라져 FedAvg와 같은 업데이트 식이 됩니다.", "",
             table(["비교 항목"] + labels + ["확인 결과"],
                   [[REPORT_FIELDS_KO.get(item["field"], item["field"])] +
                    [report_condition_value_ko(item["field"], value) for value in item["values"]] +
                    [REPORT_STATUS_KO.get(item["status"], item["status"])] for item in conditions]), "",
             "학습 전 평가값(라운드 0): **{}**. 평가값이 같다는 사실만으로 초기 모델 파라미터가 완전히 같음을 보장하지는 않습니다. 학습 시드와 초기화 절차도 동일하게 유지해야 합니다.".format(REPORT_STATUS_KO.get(initial_status, initial_status)), "",
             "실행 설정의 집계 구조와 통신 방식으로 A 코드의 단일 중앙 실행인지 확인했습니다. 이 스크립트는 집계 구현 자체를 실행하거나 다시 검증하지 않습니다.", ""]
    if warnings:
        lines += ["### 비교 시 확인할 사항", ""] + ["- " + report_warning_ko(warning) for warning in warnings] + ["",
                  "현재 수치는 실행 결과를 정리한 것입니다. 성능 차이를 μ의 영향으로 해석하기 전에 서로 다른 조건과 누락된 설정 정보를 확인해야 합니다.", ""]
    same_final_round = len({s["final_round"] for s in summaries}) == 1
    baseline = summaries[0]
    rows = []
    for s in summaries:
        accuracy_delta = 100 * (s["final_accuracy"] - baseline["final_accuracy"])
        loss_delta = s["final_loss"] - baseline["final_loss"]
        rows.append([
            "FedAvg" if s["algorithm"] == "fedavg" else "FedProx",
            s["mu"], s["final_round"], formatted(100 * s["final_accuracy"], 2),
            formatted(s["final_loss"]),
            formatted(accuracy_delta) if same_final_round else None,
            formatted(loss_delta) if same_final_round else None,
            formatted(100 * s["best_accuracy"], 2), s["best_round"],
        ])
    lines += ["## 2. 학습 성능", "",
              table(["알고리즘", "μ", "최종 라운드", "최종 정확도 (%)", "최종 손실",
                     "FedAvg 대비 정확도 (%p)", "FedAvg 대비 손실",
                     "최고 정확도 (%)", "최고 정확도 최초 도달 라운드"], rows), "",
              "기준 대비 차이는 각 실험 값에서 FedAvg 값을 뺀 값입니다. 최종 라운드가 다르면 최종 차이를 N/A로 표시합니다.", "",
              "최고 정확도는 학습 전인 라운드 0을 제외하고 관측된 최댓값입니다. 별도의 검증 데이터로 측정한 점수는 아닙니다.", "",
              "![라운드별 정확도·손실 및 기준 대비 정확도 차이](fig_training.png)", "", "![최종 정확도와 손실 비교](fig_final_metrics.png)", "",
              "정확도 차이 그래프는 같은 라운드 번호끼리 비교하며, FedAvg를 기준으로 합니다. 그래프 내부의 제목·축·범례는 영어로 표시합니다.", "",
              "## 3. 최종 라운드의 숫자별 정확도", "",
              table(["숫자"] + [label + " (%)" for label in labels],
                    [[d] + [formatted(None if run["curve"][-1]["per_digit"][int(d)] is None else
                                      100 * run["curve"][-1]["per_digit"][int(d)], 2) for run in runs] for d in DIGITS]), ""]
    if per_digit_figure:
        lines += ["![최종 라운드의 숫자별 정확도](fig_per_digit.png)", ""]
    lines += ["## 4. 라운드 소요 시간", "",
              table(["실험", "시간 측정 라운드 수 / 완료 라운드 수", "측정된 평균 라운드 소요 시간 (ms)"],
                    [[label, "{} / {}".format(s["timed_rounds"], s["completed_rounds"]), formatted(s["mean_round_ms"], 1)]
                     for label, s in zip(labels, summaries)]), "",
              "라운드 0은 제외합니다. 미기록 값은 N/A로 표시합니다. 이 시간은 라운드 실행 시간이며 HTTP 지연 시간이 아닙니다. 실행 당시 컴퓨터의 부하에 따라 달라질 수 있습니다.", "",
              "## 5. 결과 해석", ""]
    if same_final_round:
        maximum = max(s["final_accuracy"] for s in summaries)
        leaders = [label for label, run in zip(labels, runs) if math.isclose(run["summary"]["final_accuracy"], maximum, abs_tol=1e-12, rel_tol=0)]
        lines += ["- 최종 정확도가 가장 높은 실험: {} ({:.2f}%).".format(", ".join(leaders), 100 * maximum)]
        for run in runs[1:]:
            delta = 100 * (run["summary"]["final_accuracy"] - summaries[0]["final_accuracy"])
            loss_delta = run["summary"]["final_loss"] - baseline["final_loss"]
            lines.append("- {}의 FedAvg 대비 최종 정확도 차이는 {:+.4f}%p, 손실 차이는 {:+.6f}입니다 (라운드 {}).".format(
                run["label"].replace("mu=", "μ="), delta, loss_delta,
                run["summary"]["final_round"]))
    else:
        lines.append("- 최종 라운드 번호가 서로 달라, 최종 정확도를 동일 라운드 기준으로 순위 비교하지 않았습니다.")
    lines += ["- μ가 커질수록 로컬 모델이 전역 모델에서 멀어지는 것을 억제하는 근접항의 영향이 강해집니다. 정확도가 반드시 높아지는 것은 아닙니다.",
              "- 각 설정에서 한 번씩 실행한 결과이므로, 학습 시드에 따른 성능 변동은 추정하지 않았습니다.",
              "- 손실은 로그에 기록된 전역 모델의 평가 손실입니다. 로컬 학습의 근접항을 포함한 목적함수를 별도로 계산한 값은 아닙니다.", ""]
    if all(get_setting(run["config"], ("num_epochs", "epochs")) == 1 for run in runs):
        lines += ["- 이번 비교는 로컬 에포크가 1입니다. 라운드마다 글로벌 모델에서 시작해 짧게 학습하므로 로컬 모델의 이탈과 근접항의 영향이 제한될 수 있습니다. 관측된 성능 차이가 작다면 이 설정이 한 가지 원인일 수 있습니다.", ""]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def write_data(out, runs, conditions, warnings, initial_status):
    data = {"schema_version": 2, "comparison": "central_fedavg_fedprox_mu",
            "baseline": {"algorithm": "fedavg", "mu": 0.0}, "conditions": conditions,
            "warnings": warnings, "round_zero_metrics": initial_status, "runs": runs}
    (out / "comparison.json").write_text(json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare single-central FedAvg and FedProx mu=0.01, 0.1 and 1.")
    parser.add_argument("--runs", nargs=4, required=True, type=Path, metavar="RUN_DIR",
                        help="four completed runs: FedAvg and FedProx mu=0.01, 0.1, 1 (any order)")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "fedprox_mu_comparison")
    parser.add_argument("--strict", action="store_true", help="stop before writing when conditions differ or cannot be verified")
    args = parser.parse_args(argv)
    try:
        runs = order_runs([load_run(path) for path in args.runs])
        conditions, warnings, initial_status = compare_conditions(runs)
        for warning in warnings:
            print("WARNING: " + warning, file=sys.stderr)
        if args.strict and warnings:
            print("Strict comparison stopped; no output was written.", file=sys.stderr)
            return 2
        out = args.out.resolve()
        for run in runs:
            source = Path(run["dir"])
            if out == source or source in out.parents or out in source.parents:
                raise ValueError("Output must be separate from all input run directories")
        try:
            plt = setup_matplotlib()
        except ImportError:
            raise ValueError("Matplotlib is required: python -m pip install matplotlib (Python 3.6: matplotlib==3.3.4)")
        out.mkdir(parents=True, exist_ok=True)
        per_digit_figure = draw_figures(out, runs, plt)
        if not per_digit_figure and (out / "fig_per_digit.png").is_file():
            (out / "fig_per_digit.png").unlink()
        write_data(out, runs, conditions, warnings, initial_status)
        write_markdown(out, runs, conditions, warnings, initial_status, per_digit_figure)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 2
    for run in runs:
        s = run["summary"]
        print("{}: final accuracy={:.4f}, loss={:.4f}, round={}".format(run["label"], s["final_accuracy"], s["final_loss"], s["final_round"]))
    print("Report: {}".format(out / "comparison.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
