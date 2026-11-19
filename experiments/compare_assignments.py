"""선호 기반 배정과 무작위 배정 비교 보고서를 만듭니다 (Python 3.6 이상, TensorFlow 불필요).

    python -m experiments.compare_assignments
    python -m experiments.compare_assignments --preference runs/<ID1> --random runs/<ID2> --out reports/<폴더>

명세의 비교 항목 4가지를 두 실행 결과 폴더에서 읽어 정리합니다.
  1) 선호 충족도: 1지망 배정 수, 평균 순위, 안정성(서로 바꾸고 싶은 쌍 = blocking pair 수)
  2) 엣지별 숫자 분포: 담당 클라이언트, 표본 수, 숫자별 표본 수, 숫자 종류 수, 엔트로피
  3) 학습 성능: 라운드별 공동 모델 정확도·손실, 숫자별 정확도, 두 실행의 차이
  4) 실행 기록: 라운드 소요 시간, 요청 성공률, 요청 지연
추가로 무작위 배정을 여러 시드로 반복해, 무작위 배정 한 번의 결과가 우연인지 확인합니다.

결과: <out>/comparison.md (표와 해석), comparison.json (수치), fig_*.png (그래프)
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from assign.assignment import load_preferences, random_assignment

ROOT = Path(__file__).resolve().parent.parent
DIGITS = [str(d) for d in range(10)]
SAME_CONDITION_KEYS = ["dataset", "model", "algorithm", "mu", "seed", "num_rounds", "num_epochs", "batch_size",
                       "learning_rate", "data_split_seed", "split_manifest_sha256", "total_training_samples"]
LABELS = {"preference": "선호 기반", "random": "무작위"}


def load(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def load_run(run_dir):
    run_dir = Path(run_dir)
    logs = run_dir / "logs"
    index = load(logs / "index.json")
    rounds = [load(logs / index["initial_model_file"])] if index.get("initial_model_file") else []
    rounds += [load(logs / entry["file"]) for entry in index["round_logs"]]
    comm = []
    with (logs / "comm.jsonl").open(encoding="utf-8") as source:
        comm = [json.loads(line) for line in source if line.strip()]
    return {"dir": run_dir, "config": load(run_dir / "run_config.json"), "assignment": load(logs / "assignment.json"),
            "rounds": rounds, "comm": [c for c in comm if c.get("source") == "measured"]}


# ----- 1) 선호 충족도 -----

def blocking_pairs(by_edge, clients, edges):
    """배정되지 않은 (클라이언트, 엣지) 쌍 중 양쪽 모두 지금보다 서로를 더 원하는 쌍.

    수용 인원이 꽉 찬 엣지는 현재 담당 중 가장 덜 원하는 클라이언트보다 그 클라이언트를 더 원할 때만 해당합니다.
    0개면 안정 매칭입니다. 이 프로젝트는 수용 인원 합(6) = 클라이언트 수(6)라 엣지에 빈자리가 없습니다.
    """
    edge_of = dict((c, e) for e, members in by_edge.items() for c in members)
    pairs = []
    for client, ranking in clients.items():
        for edge in ranking[:ranking.index(edge_of[client])]:  # 지금 엣지보다 더 원하는 엣지
            order = edges[edge]
            worst = max(by_edge[edge], key=order.index)
            if order.index(client) < order.index(worst):
                pairs.append((client, edge))
    return pairs


def satisfaction(by_edge, clients, edges):
    edge_of = dict((c, e) for e, members in by_edge.items() for c in members)
    client_ranks = [clients[c].index(edge_of[c]) + 1 for c in sorted(clients)]
    edge_ranks = [edges[edge_of[c]].index(c) + 1 for c in sorted(clients)]
    return {"first_choice": sum(1 for r in client_ranks if r == 1),
            "mean_rank_by_client": sum(client_ranks) / len(client_ranks),
            "mean_rank_by_edge": sum(edge_ranks) / len(edge_ranks),
            "blocking_pairs": blocking_pairs(by_edge, clients, edges)}


# ----- 2) 엣지별 숫자 분포 -----

def entropy(counts):
    total = float(sum(counts))
    return -sum(c / total * math.log2(c / total) for c in counts if c) if total else 0.0


def edge_composition(assignment):
    result = {}
    for edge_id, info in sorted(assignment["edges"].items()):
        counts = [int(info["digit_counts"][d]) for d in DIGITS]
        result[edge_id] = {"clients": list(info["client_ids"]), "total_samples": info["total_samples"],
                           "digit_counts": counts, "digit_kinds": sum(1 for c in counts if c),
                           "missing_digits": [d for d, c in zip(DIGITS, counts) if not c],
                           "entropy_bits": entropy(counts)}
    return result


def covers_all_digits(by_edge, digits_of):
    return all(len(set(d for c in members for d in digits_of[c])) == 10 for members in by_edge.values())


# ----- 3) 학습 성능 / 4) 실행 기록 -----

def training_curve(run):
    rows = []
    for doc in run["rounds"]:
        metrics = doc["global_model_metrics"]
        rows.append({"round": doc["round"], "accuracy": metrics["accuracy"], "loss": metrics["loss"],
                     "per_digit": [metrics["per_digit"][d]["accuracy"] for d in DIGITS]})
    return rows


def execution_stats(run):
    durations = [d["timing"]["round_duration_ms"] for d in run["rounds"] if "timing" in d]
    edge_ms = [v for d in run["rounds"] if "timing" in d for v in d["timing"].get("edge_aggregation_ms", {}).values()]
    latency = defaultdict(list)
    for c in run["comm"]:
        hop = "클라이언트 → 엣지" if c["src"].startswith("C") else ("엣지 → 중앙" if c["src"].startswith("E") else "평가 → 중앙")
        latency[hop].append(c["latency_ms"])
    success = sum(1 for c in run["comm"] if c["success"])
    return {"mean_round_ms": sum(durations) / len(durations), "mean_edge_aggregation_ms": sum(edge_ms) / len(edge_ms),
            "requests": len(run["comm"]), "succeeded": success,
            "latency_ms": dict((k, {"mean": sum(v) / len(v), "max": max(v), "count": len(v)}) for k, v in latency.items())}


# ----- 보고서 -----

def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot
    available = set(f.name for f in font_manager.fontManager.ttflist)
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if name in available:
            pyplot.rcParams["font.family"] = name
            break
    pyplot.rcParams["axes.unicode_minus"] = False
    return pyplot


def draw_figures(out, runs, curves, compositions, sats, seed_stats):
    plt = setup_matplotlib()
    colors = {"preference": "#2a6f97", "random": "#d1495b"}

    # 학습 성능
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method in ("preference", "random"):
        rounds = [r["round"] for r in curves[method]]
        style = "-" if method == "preference" else "--"
        axes[0].plot(rounds, [r["accuracy"] for r in curves[method]], style, color=colors[method], label=LABELS[method])
        axes[1].plot(rounds, [r["loss"] for r in curves[method]], style, color=colors[method], label=LABELS[method])
    diff = [abs(a["accuracy"] - b["accuracy"]) for a, b in zip(curves["preference"], curves["random"])]
    axes[2].plot([r["round"] for r in curves["preference"]], diff, "o-", color="#6c757d", markersize=4)
    axes[2].set_ylim(-0.0005, max(0.01, max(diff) * 1.2))
    if max(diff) == 0:
        axes[2].text(0.5, 0.5, "모든 라운드에서 차이 0", transform=axes[2].transAxes, ha="center", fontsize=12)
    for ax, title in zip(axes, ("공동 모델 시험 정확도", "공동 모델 시험 손실", "정확도 차이 |선호 기반 - 무작위|")):
        ax.set_title(title)
        ax.set_xlabel("라운드")
        ax.set_xticks(range(0, len(curves["preference"]), 2))
        ax.grid(alpha=.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(str(out / "fig_training.png"), dpi=130)
    plt.close(fig)

    # 엣지별 숫자 분포
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, method in zip(axes, ("preference", "random")):
        width = .38
        for i, (edge_id, info) in enumerate(sorted(compositions[method].items())):
            xs = [d + (i - .5) * width for d in range(10)]
            ax.bar(xs, info["digit_counts"], width, label="{} ({})".format(edge_id, ", ".join(info["clients"])),
                   color=("#3d5a80", "#ee964b")[i])
        ax.set_title("{} 배정 · 엣지별 숫자 표본 수".format(LABELS[method]))
        ax.set_xticks(range(10))
        ax.set_xlabel("숫자")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("표본 수")
    fig.tight_layout()
    fig.savefig(str(out / "fig_edge_digits.png"), dpi=130)
    plt.close(fig)

    # 선호 충족도
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    names = ["1지망 배정 수", "클라이언트 기준\n평균 순위", "엣지 기준\n평균 순위", "blocking pair 수"]
    width = .38
    for i, method in enumerate(("preference", "random")):
        s = sats[method]
        values = [s["first_choice"], s["mean_rank_by_client"], s["mean_rank_by_edge"], len(s["blocking_pairs"])]
        bars = axes[0].bar([x + (i - .5) * width for x in range(4)], values, width, color=colors[method], label=LABELS[method])
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), "{:g}".format(round(value, 2)),
                         ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(names)
    axes[0].set_title("선호 충족도 (순위는 낮을수록 좋음)")
    axes[0].legend()
    counts = seed_stats["first_choice_histogram"]
    keys = sorted(int(k) for k in counts)
    axes[1].bar(keys, [counts[str(k)] for k in keys], color="#adb5bd", label="무작위 배정 시드 {}개".format(seed_stats["seeds"]))
    axes[1].axvline(sats["preference"]["first_choice"], color=colors["preference"], linewidth=2, label="선호 기반")
    axes[1].set_xlabel("1지망 배정 수")
    axes[1].set_ylabel("시드 수")
    axes[1].set_title("무작위 배정 반복 시 1지망 배정 수 분포")
    axes[1].set_xticks(range(0, 7))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(str(out / "fig_satisfaction.png"), dpi=130)
    plt.close(fig)


def build_report(runs, prefs_path, num_seeds):
    clients, edges, capacities = load_preferences(prefs_path)
    digits_of = dict((c, info["digits"]) for c, info in runs["preference"]["assignment"]["clients"].items())

    by_edge = dict((m, dict((e, list(v["client_ids"])) for e, v in runs[m]["assignment"]["edges"].items())) for m in runs)
    sats = dict((m, satisfaction(by_edge[m], clients, edges)) for m in runs)
    compositions = dict((m, edge_composition(runs[m]["assignment"])) for m in runs)
    curves = dict((m, training_curve(runs[m])) for m in runs)
    execution = dict((m, execution_stats(runs[m])) for m in runs)

    seed_results = [random_assignment(clients, capacities, seed) for seed in range(1, num_seeds + 1)]
    seed_sats = [satisfaction(b, clients, edges) for b in seed_results]
    histogram = defaultdict(int)
    for s in seed_sats:
        histogram[str(s["first_choice"])] += 1
    seed_stats = {"seeds": num_seeds, "seed_range": [1, num_seeds],
                  "mean_first_choice": sum(s["first_choice"] for s in seed_sats) / num_seeds,
                  "stable_ratio": sum(1 for s in seed_sats if not s["blocking_pairs"]) / float(num_seeds),
                  "all_digits_both_edges_ratio": sum(1 for b in seed_results if covers_all_digits(b, digits_of)) / float(num_seeds),
                  "first_choice_histogram": dict(histogram)}

    conditions = dict((k, [runs[m]["config"].get(k) for m in ("preference", "random")]) for k in SAME_CONDITION_KEYS)
    initial_same = curves["preference"][0] == curves["random"][0]
    acc_diff = [abs(a["accuracy"] - b["accuracy"]) for a, b in zip(curves["preference"], curves["random"])]
    loss_diff = [abs(a["loss"] - b["loss"]) for a, b in zip(curves["preference"], curves["random"])]
    digit_diff = max(abs(x - y) for a, b in zip(curves["preference"], curves["random"])
                     for x, y in zip(a["per_digit"], b["per_digit"]))
    def shown(path):
        path = path.resolve()
        return path.relative_to(ROOT).as_posix() if ROOT in path.parents else path.as_posix()

    data = {"runs": dict((m, shown(runs[m]["dir"])) for m in runs),
            "same_conditions": dict((k, v[0] == v[1]) for k, v in conditions.items()),
            "initial_model_same": initial_same,
            "satisfaction": dict((m, dict(sats[m], blocking_pairs=[list(p) for p in sats[m]["blocking_pairs"]])) for m in runs),
            "edge_composition": compositions, "random_seed_repeats": seed_stats,
            "training": {"final": dict((m, {"accuracy": curves[m][-1]["accuracy"], "loss": curves[m][-1]["loss"]}) for m in runs),
                         "max_abs_accuracy_diff": max(acc_diff), "max_abs_loss_diff": max(loss_diff),
                         "max_abs_per_digit_accuracy_diff": digit_diff},
            "execution": execution}
    return data, sats, compositions, curves, seed_stats, conditions


def distribution_text(compositions, seed_stats, random_seed):
    """엣지별 숫자 분포 해석. 이번 무작위 실행의 분포가 선호 기반과 같은지에 따라 문장이 달라집니다."""
    def covers(m):
        return all(not info["missing_digits"] for info in compositions[m].values())

    def profile(m):
        return sorted(tuple(info["digit_counts"]) for info in compositions[m].values())

    text = ("- **엣지별 숫자 분포**: 엣지 선호 순위는 보유 숫자 종류가 많은 클라이언트(C3·C6, 4종류)를 앞에 둡니다. "
            "선호 기반 배정은 {}".format("두 엣지 모두 0~9를 보유합니다. " if covers("preference") else "일부 엣지에 없는 숫자가 있습니다. "))
    if profile("preference") == profile("random"):
        text += ("이번 무작위 배정(시드 {})도 우연히 두 엣지가 같은 숫자 분포가 되어, 두 실행의 엣지 구성 차이는 담당 클라이언트뿐입니다. "
                 "다만 무작위 배정을 {}번 반복하면 두 엣지가 모두 0~9를 갖는 경우는 {:.0%}이고, 나머지는 한 엣지에 일부 숫자가 빠집니다. "
                 "선호 기반은 같은 선호 순위로 항상 같은 배정이 나옵니다.").format(
                     random_seed, seed_stats["seeds"], seed_stats["all_digits_both_edges_ratio"])
    else:
        text += "이번 무작위 배정(시드 {})은 {}. 무작위 배정 {}번 반복 시 두 엣지가 모두 0~9를 갖는 경우는 {:.0%}입니다.".format(
            random_seed, "두 엣지 모두 0~9를 보유합니다" if covers("random") else "일부 엣지에 없는 숫자가 있습니다",
            seed_stats["seeds"], seed_stats["all_digits_both_edges_ratio"])
    return text


def write_markdown(out, data, sats, compositions, curves, seed_stats, conditions, runs):
    p, r = "preference", "random"
    lines = ["# 선호 기반 배정 vs 무작위 배정 비교", "",
             "`python -m experiments.compare_assignments`로 생성. 값은 아래 두 실행 결과 폴더의 로그에서 계산했습니다.", "",
             "- 선호 기반: `{}`".format(data["runs"][p]), "- 무작위: `{}` (시드 {})".format(data["runs"][r], runs[r]["config"]["seed"]), "",
             "## 0. 비교 조건", "",
             "명세: 두 방식에서 데이터 분할·초기 모델·학습 설정을 동일하게 유지합니다.", ""]
    rows = [[k, conditions[k][0], "같음" if conditions[k][0] == conditions[k][1] else "**다름: {}**".format(conditions[k][1])]
            for k in SAME_CONDITION_KEYS]
    rows.append(["초기 모델 평가값(라운드 0)", "정확도 {:.4f}".format(curves[p][0]["accuracy"]), "같음" if data["initial_model_same"] else "**다름**"])
    lines += [table(["항목", "선호 기반", "무작위"], rows), ""]

    lines += ["## 1. 배정 결과와 선호 충족도", ""]
    edge_of = dict((m, dict((c, e) for e, info in compositions[m].items() for c in info["clients"])) for m in (p, r))
    prefs = runs[p]["assignment"]["clients"]
    rows = [[c, ", ".join(str(d) for d in prefs[c]["digits"]), " > ".join(prefs[c]["preference"]),
             "{} ({}지망)".format(edge_of[p][c], prefs[c]["preference"].index(edge_of[p][c]) + 1),
             "{} ({}지망)".format(edge_of[r][c], prefs[c]["preference"].index(edge_of[r][c]) + 1)] for c in sorted(prefs)]
    lines += [table(["클라이언트", "보유 숫자", "엣지 선호", "선호 기반", "무작위"], rows), ""]
    rows = [["1지망 배정 수 (6명 중)", sats[p]["first_choice"], sats[r]["first_choice"]],
            ["클라이언트가 매긴 배정 엣지의 평균 순위 (1~2)", "{:.2f}".format(sats[p]["mean_rank_by_client"]), "{:.2f}".format(sats[r]["mean_rank_by_client"])],
            ["엣지가 매긴 담당 클라이언트의 평균 순위 (1~6)", "{:.2f}".format(sats[p]["mean_rank_by_edge"]), "{:.2f}".format(sats[r]["mean_rank_by_edge"])],
            ["blocking pair 수 (0이면 안정 매칭)", len(sats[p]["blocking_pairs"]),
             "{} {}".format(len(sats[r]["blocking_pairs"]), " ".join("({}, {})".format(*x) for x in sats[r]["blocking_pairs"]))]]
    lines += [table(["지표", "선호 기반", "무작위"], rows), "",
              "blocking pair: 서로 배정되지 않았지만 클라이언트도 엣지도 지금 상대보다 서로를 더 원하는 쌍입니다. "
              "이런 쌍이 있으면 둘 다 배정을 바꾸고 싶어 하므로 배정이 불안정합니다.", "",
              "![선호 충족도](fig_satisfaction.png)", ""]

    lines += ["## 2. 엣지별 구성과 숫자 분포", ""]
    rows = []
    for m in (p, r):
        for e, info in sorted(compositions[m].items()):
            rows.append([LABELS[m], e, ", ".join(info["clients"]), info["total_samples"], " ".join(str(c) for c in info["digit_counts"]),
                         "{}종류".format(info["digit_kinds"]) + (" (없음: {})".format(",".join(info["missing_digits"])) if info["missing_digits"] else ""),
                         "{:.3f}".format(info["entropy_bits"])])
    lines += [table(["배정", "엣지", "담당", "표본 수", "숫자 0~9 표본 수", "숫자 종류", "엔트로피(bit, 최대 3.32)"], rows), "",
              "![엣지별 숫자 분포](fig_edge_digits.png)", ""]

    lines += ["## 3. 학습 성능", ""]
    rows = [["최종 라운드 정확도", "{:.4f}".format(curves[p][-1]["accuracy"]), "{:.4f}".format(curves[r][-1]["accuracy"])],
            ["최종 라운드 손실", "{:.4f}".format(curves[p][-1]["loss"]), "{:.4f}".format(curves[r][-1]["loss"])],
            ["전 라운드 정확도 차이 최대값", "{:.2e}".format(data["training"]["max_abs_accuracy_diff"]), ""],
            ["전 라운드 손실 차이 최대값", "{:.2e}".format(data["training"]["max_abs_loss_diff"]), ""],
            ["전 라운드 숫자별 정확도 차이 최대값", "{:.2e}".format(data["training"]["max_abs_per_digit_accuracy_diff"]), ""]]
    lines += [table(["지표", "선호 기반", "무작위"], rows), ""]
    rows = [[d, "{:.4f}".format(a), "{:.4f}".format(b)] for d, a, b in zip(DIGITS, curves[p][-1]["per_digit"], curves[r][-1]["per_digit"])]
    lines += ["최종 라운드 숫자별 정확도", "", table(["숫자", "선호 기반", "무작위"], rows), "", "![학습 성능](fig_training.png)", ""]

    lines += ["## 4. 실행 기록", ""]
    ex = data["execution"]
    rows = [["평균 라운드 소요 시간 (ms)", "{:.1f}".format(ex[p]["mean_round_ms"]), "{:.1f}".format(ex[r]["mean_round_ms"])],
            ["평균 엣지 집계 시간 (ms)", "{:.3f}".format(ex[p]["mean_edge_aggregation_ms"]), "{:.3f}".format(ex[r]["mean_edge_aggregation_ms"])],
            ["요청 성공", "{}/{}".format(ex[p]["succeeded"], ex[p]["requests"]), "{}/{}".format(ex[r]["succeeded"], ex[r]["requests"])]]
    for hop in sorted(ex[p]["latency_ms"]):
        rows.append(["{} 평균 지연 (ms)".format(hop), "{:.2f}".format(ex[p]["latency_ms"][hop]["mean"]),
                     "{:.2f}".format(ex[r]["latency_ms"][hop]["mean"])])
    lines += [table(["지표", "선호 기반", "무작위"], rows), "",
              "지연은 한 PC 안에서 측정한 HTTP 요청·응답 시간입니다. 배정 방식보다 실행 시점의 PC 상태에 따라 달라집니다.", ""]

    lines += ["## 5. 무작위 배정 반복 (시드 {}~{})".format(*seed_stats["seed_range"]), "",
              "무작위 배정 한 번(시드 {})의 결과가 우연인지 보기 위해, 배정만 시드 {}개로 반복했습니다 (학습은 하지 않음).".format(
                  runs[r]["config"]["seed"], seed_stats["seeds"]), ""]
    rows = [["평균 1지망 배정 수", "{:.2f}".format(seed_stats["mean_first_choice"]), sats[p]["first_choice"]],
            ["안정 매칭(blocking pair 0) 비율", "{:.0%}".format(seed_stats["stable_ratio"]), "100% (항상 안정)"],
            ["두 엣지 모두 숫자 0~9 보유 비율", "{:.0%}".format(seed_stats["all_digits_both_edges_ratio"]),
             "보유" if all(not i["missing_digits"] for i in compositions[p].values()) else "미보유"]]
    lines += [table(["지표", "무작위 (반복 평균)", "선호 기반"], rows), ""]

    t = data["training"]
    lines += ["## 6. 해석", "",
              "- **선호 충족도는 선호 기반이 높습니다.** 1지망 배정 {}명 vs {}명. 선호 기반은 HospitalResident 안정 매칭이라 "
              "blocking pair가 {}개이고, 무작위는 {}개입니다. 무작위를 {}번 반복해도 평균 1지망 배정은 {:.2f}명입니다.".format(
                  sats[p]["first_choice"], sats[r]["first_choice"], len(sats[p]["blocking_pairs"]), len(sats[r]["blocking_pairs"]),
                  seed_stats["seeds"], seed_stats["mean_first_choice"]),
              distribution_text(compositions, seed_stats, runs[r]["config"]["seed"]),
              "- **학습 성능은 같습니다.** 최종 정확도 {:.4f} vs {:.4f}, 전 라운드 정확도 차이 최대 {:.1e}. "
              "모든 클라이언트가 같은 공동 모델에서 학습하고, 엣지 집계 한 번마다 중앙 집계를 하므로 "
              "2단계 표본 수 가중 평균 = 6개 전체 가중 평균이 됩니다 (`tests/test_aggregation.py`의 수작업 예제). "
              "따라서 배정을 바꿔도 공동 모델은 계산 오차 수준을 빼면 달라지지 않습니다. 명세의 '비교 실험 해석'과 같은 결과입니다.".format(
                  t["final"][p]["accuracy"], t["final"][r]["accuracy"], t["max_abs_accuracy_diff"]),
              "- **실행 기록**: 두 방식 모두 요청이 전부 성공했고, 라운드당 요청 수(17개)와 경로 구조가 같습니다. "
              "지연 차이는 배정 방식이 아니라 실행 시점의 PC 상태에서 옵니다.",
              "- 배정이 정확도에 영향을 주려면 집계 구조가 달라져야 합니다. 예: 엣지가 중앙 집계 전에 여러 번 자체 집계, "
              "일부 클라이언트만 참여, 엣지별 모델을 따로 평가. 이 프로젝트의 기본 설정에는 해당하지 않습니다.", ""]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="선호 기반 vs 무작위 배정 비교 보고서")
    parser.add_argument("--preference", type=Path, default=ROOT / "logs" / "sample_pref_fedavg_20r")
    parser.add_argument("--random", type=Path, default=ROOT / "logs" / "sample_rand_fedavg_20r")
    parser.add_argument("--preferences-file", type=Path, default=ROOT / "configs" / "preferences.yaml")
    parser.add_argument("--seeds", type=int, default=100, help="무작위 배정 반복 횟수")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "assignment_comparison")
    args = parser.parse_args()

    runs = {"preference": load_run(args.preference), "random": load_run(args.random)}
    for method, run in runs.items():
        if run["assignment"]["method"] != method:
            parser.error("{} 폴더의 배정 방식이 {}입니다.".format(run["dir"], run["assignment"]["method"]))
    data, sats, compositions, curves, seed_stats, conditions = build_report(runs, args.preferences_file, args.seeds)
    differing = [k for k, same in data["same_conditions"].items() if not same]
    if differing or not data["initial_model_same"]:
        print("경고: 비교 조건이 다릅니다: {}".format(differing or "초기 모델"))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out, data, sats, compositions, curves, seed_stats, conditions, runs)
    draw_figures(args.out, runs, curves, compositions, sats, seed_stats)
    p, r = sats["preference"], sats["random"]
    print("1지망 배정: 선호 기반 {} / 무작위 {} (무작위 {}회 평균 {:.2f})".format(
        p["first_choice"], r["first_choice"], args.seeds, seed_stats["mean_first_choice"]))
    print("blocking pair: 선호 기반 {} / 무작위 {}".format(len(p["blocking_pairs"]), len(r["blocking_pairs"])))
    print("정확도 차이 최대: {:.2e}".format(data["training"]["max_abs_accuracy_diff"]))
    print("보고서: {}".format(args.out / "comparison.md"))


if __name__ == "__main__":
    main()
