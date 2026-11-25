# Dashboard demo guide

**November 25 · English dashboard · MNIST · 6 clients, 2 edges, 1 central server**

Rechecked on November 25 at GitHub `main` commit `195142d`. The merged dashboard passed all four demo interactions. Its comparison table shows first choices, mean ranks and edge composition. The accompanying patch adds the blocking-pair counts from the report and puts the final accuracy beside them.

## Six required views and their 19 cards

The dashboard has four navigation sections. This table assigns each card to the requirement it primarily demonstrates. The assignment matrix also supplies evidence for experiment comparison.

| Required view | Cards | English card titles | What to show |
|---|---:|---|---|
| Training trends | 6 | Training trend & outliers · Edge training trend · Client training log · Peer outliers · Client learning clusters · Model and trajectory similarity | Switch rounds and trace the global model, a digit, and one client. The original samples support comparisons between learning histories. |
| Data distribution | 1 | Digit distribution & entropy | Compare training-example counts for digits 0–9 across clients and edges. |
| Hierarchy tree | 2 | Hierarchy tree · Client contribution | Follow Central → E1 → C1 and show C1’s participation and sample weight. |
| Preferences and assignment | 2 | Preference & assignment matrix · Client quality rank | Show the client’s preference, the edge’s preference, and the assigned partner. The rank control can display either side’s preference. |
| Communication status | 5 | Communication link map · Communication by round · Client communication profiles · Network traffic flow · Resources & timing | Inspect sender, receiver, model version, latency, and outcome. The resource selector also shows computation time. |
| Experiment comparison | 3 | Run accuracy comparison · Run metric comparison · Regional vs federated | Compare matched assignment runs. Use the matrix for satisfaction, stability, and edge composition. Regional training is a separate comparison. |
| **Total** | **19** | | |

## Four interactions to rehearse

From the repository root, run `python3 -m http.server 8000 --bind 127.0.0.1` and open `http://127.0.0.1:8000/web/training-trend.html`. Start with **Preference · FedAvg** and **Communication records → Measured**. The source line should say **Project logs**.

| Check | Click sequence | Observed result |
|---|---|---|
| Select a round | Change **Round** from **20** to **1**. | Global test accuracy changes from **80.44%** to **14.88%**. Loss changes from **0.9881** to **2.2172**. Successful requests through the selected round change from **340/340** to **17/17**. |
| Select a client | At round 1, set **Highlight → C1**. Open **Inspect individual requests and model versions**. | The tree and assignment identify **E1**. C1 holds **400 each** of digits **0, 1 and 2**. Its local training accuracy is **84.33%**, and its common-test accuracy is **27.01%**. Two successful requests run from C1 to E1, **GET /model** and **POST /submit**, both at model version **0**. |
| Show low digit accuracy | Under **Training trend & outliers**, select **Trend → Digit 5 test**. Compare round **1** with **20**. | Digit 5 rises from **3.14%** (28/892) to **66.93%** (597/892). The round-1 global score is **14.88%**. |
| Show a failed communication | Return to round **1** with **C1** selected. Under **Communication by round → Demonstrate a communication timeout**, click **Add demo timeout**. Inspect individual requests, then switch the source to **Injected only** and back to **Measured**. Click **Remove demo timeout**. | Measured + injected shows **17/18** successful. Injected only shows **0/1** and the C1 → E1 **POST /submit** row explicitly says **Simulated timeout / Injected demo**. Measured restores **17/17**. The two original sample logs each contain **340 successful measured requests**. |

Both 20-round FedAvg sample runs contain 340 successful requests. Call the failure a **simulated timeout** during the presentation.

## Assignment comparison

Select **Preference & assignment matrix → Table → Compare assignments**. In **Run accuracy comparison**, select **Compare → Assignments** and **Scale → Difference**. The accuracy difference is **0.00 percentage points** across all 20 training rounds.

| Metric | Preference matching | Random assignment |
|---|---:|---:|
| Clients receiving their first choice | 5/6 (83.33%) | 3/6 (50.00%) |
| Blocking client–edge pairs | 0 | 3 |
| Mean client rank of assigned edge | 1.17 | 1.50 |
| Mean edge rank of assigned clients | 2.67 | 4.00 |
| Final FedAvg common-test accuracy | 80.44% | 80.44% |
| Final FedAvg common-test loss | 0.9881 | 0.9881 |
| E1 clients | C1, C3, C5 | C2, C3, C4 |
| E2 clients | C2, C4, C6 | C1, C5, C6 |
| Digit coverage on each edge | 10/10 | 10/10 |

**Edge distribution.** In each of the four run–edge combinations, digits 0–5 have **400 examples per digit** and digits 6–9 have **300 per digit**, totaling **3,600 per edge**. For a visible membership change, point to C1 moving from E1 to E2.

**Blocking pair.** A client prefers a different edge, and that edge has a vacancy or prefers the client to one of its current members. The random run has three such pairs, **C1–E1**, **C4–E2**, and **C5–E1**. Count a client–edge pair once even when the edge prefers that client to several members.

**What to say.** “Preference matching gave two more clients their first choice and removed all three blocking pairs. Both runs used the same six local updates. Weighting by sample count at the edge and again at the center gives the same global average, so both runs finished at 80.44%.”

## Verification and handoff

The dashboard loaded `logs/sample_pref_fedavg_20r/` and `logs/sample_rand_fedavg_20r/`. All 19 cards appeared. In both experiments, selecting each of the 20 training rounds updated the displayed round and accuracy, and selecting each of the six clients highlighted its assigned edge. First-choice counts, mean ranks, edge membership, digit totals, final accuracy and loss, and round-20 per-digit accuracies matched the report. The random baseline shown here uses seed 42. The report separately gives **2.78** first choices on average across 100 random assignments. [Team comparison report](https://github.com/jekim4/hierarchical-fl-monitor/blob/main/reports/assignment_comparison/comparison.md)

The original comparison table on `main` has no blocking-pair column. The patch calculates the pairs from both preference lists, current assignments and capacities. In the updated table, **0** and **3** appear alongside **80.44%** for both runs. Hovering over **3** identifies the three pairs. The assignment CSV includes a `blocking_pairs` column.

To apply the checked update on a fresh branch, download both files to `~/Downloads`, then run the following from the repository root. The guide belongs in `docs/dashboard-demo-guide.md`.

```bash
git switch main
git pull --ff-only origin main
git switch -c role-c-demo-check
git apply --check ~/Downloads/dashboard-comparison.patch && git apply ~/Downloads/dashboard-comparison.patch
cp ~/Downloads/dashboard-demo-guide.md docs/dashboard-demo-guide.md
git add web/training-trend.html docs/dashboard-demo-guide.md
git commit -m "Show blocking pairs and document the dashboard demo"
```

For the team’s separate FedProx comparison, use Role A’s **single-central-server** results. The team previously reported **80.43% at μ = 0.01**. A’s November 25 report gives round-20 accuracy of **80.36% at μ = 0.1** and **79.86% at μ = 1**. [Team FedProx report](https://github.com/jekim4/hierarchical-fl-monitor/blob/main/reports/fedprox_mu_comparison/comparison.md)
