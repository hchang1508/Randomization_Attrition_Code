# FPPR-calibrated sign-adaptive Lee simulation

Run `python3 -I simulate.py` from this folder (needs numpy and pandas). The script reads the local FPPR replication dataset and writes `results.csv`. It is a Python port of the former `simulate.mjs` and reproduces its CSVs byte for byte (same generator, seeds, and summation order).

To run specific if-reporter counts instead of the h grid, add `--if-reporters M [M ...]`, e.g. `python3 -I simulate.py capital --if-reporters 9`. The output name gets an `_if9` suffix, and `h` is reported as M √845 / potential reporters.

The population has 845 clients, of whom 80 never report. Among the 765 potential treated reporters, the number of if-reporters is the nearest integer to 765 times h divided by the square root of 845. Always-reporters receive an identical capital value under both assignments, so their average treatment effect is exactly zero. The donor pool is the 380 observed capital values in the original treatment arm. Always-reporters are sampled with replacement from the bottom 361 values. If-reporters are sampled from the top 19 in the upper-tail design and from the bottom 361 in the comparison design. Each positive h uses the same always-reporters, reporting statuses, and assignment draws across its two designs.

For each scenario, the script constructs five fixed populations and draws 5,000 individual complete randomizations per population, each with 420 treated clients. This uses the FPPR outcome distribution and sample sizes under individual randomization. The original experiment randomized loan groups within strata.

Both versions choose the trimming arm from the estimated reporting gap and use analytical plug-in standard errors based on the influence functions for the trimmed mean and the reporting rates. The inclusive version follows the manuscript's order-statistic cutoff and retains all ties at that cutoff. The fractional version keeps exactly the desired mass. Both use 1.96 critical values at nominal 5%. Equal reporting rates use the treated-side formula with zero trim.

## Capital rejection rates

The 95% Monte Carlo intervals account for assignment draws conditional on the five fixed populations. They do not quantify uncertainty about the donor distribution or cutoff choice.

| Design | h | Trim rule | Rejection | 95% MC interval | Control trimmed | Control trimmed and lower endpoint positive |
|---|---:|---|---:|---:|---:|---:|
| no if reporters | 0 | inclusive | 2.23% | 2.05%–2.42% | 52.70% | 1.18% |
| no if reporters | 0 | fractional | 1.77% | 1.60%–1.93% | 52.70% | 0.98% |
| upper tail | 0.25 | inclusive | 4.26% | 4.01%–4.51% | 33.96% | 4.14% |
| upper tail | 0.25 | fractional | 3.48% | 3.25%–3.71% | 33.96% | 3.40% |
| same distribution | 0.25 | inclusive | 2.34% | 2.15%–2.52% | 33.96% | 0.76% |
| same distribution | 0.25 | fractional | 1.80% | 1.64%–1.97% | 33.96% | 0.64% |
| upper tail | 0.5 | inclusive | 7.36% | 7.03%–7.68% | 22.28% | 7.34% |
| upper tail | 0.5 | fractional | 6.65% | 6.34%–6.96% | 22.28% | 6.64% |
| same distribution | 0.5 | inclusive | 2.34% | 2.15%–2.52% | 22.28% | 0.47% |
| same distribution | 0.5 | fractional | 1.67% | 1.51%–1.83% | 22.28% | 0.39% |
| upper tail | 1 | inclusive | 6.01% | 5.72%–6.31% | 6.70% | 5.96% |
| upper tail | 1 | fractional | 5.91% | 5.62%–6.20% | 6.70% | 5.89% |
| same distribution | 1 | inclusive | 2.28% | 2.09%–2.46% | 6.70% | 0.15% |
| same distribution | 1 | fractional | 1.43% | 1.28%–1.58% | 6.70% | 0.13% |
| upper tail | 1.5 | inclusive | 1.60% | 1.44%–1.76% | 1.38% | 1.38% |
| upper tail | 1.5 | fractional | 1.50% | 1.35%–1.65% | 1.38% | 1.38% |
| same distribution | 1.5 | inclusive | 2.01% | 1.84%–2.19% | 1.38% | 0.04% |
| same distribution | 1.5 | fractional | 1.00% | 0.88%–1.13% | 1.38% | 0.03% |

The upper-tail design exceeds 5% at h = 0.5 and h = 1 under both trimming rules. At h = 0.5, the inclusive rejection rate ranges from 6.92% to 8.08% across the five populations. Wrong-sign trimming and a positive lower confidence endpoint account for 7.34 percentage points of the 7.36% overall rejection rate. At h = 1.5 the control arm is trimmed in only 1.38% of draws.

The CSV gives counts by design, h, fixed population, and trimming rule. The four branch columns record joint counts of the trimming arm and rejecting endpoint. Divide by draws for branch contributions to the overall rejection rate. The two trimming rules evaluate the same draws.

## Profit and log income

Run `python3 -I simulate.py profit` or `python3 -I simulate.py log_income` to write the corresponding outcome CSV. Profit uses the top 19 of 373 observed treated values and 752 potential treated reporters. Log income uses the top 18 of 369 values of `ln_Q50` and 749 potential treated reporters. Tail counts round 5% of the treated donor count to the nearest integer. The log-income variable treats zero income as missing. Both calibrations use the pooled number of observed outcomes for the number of potential treated reporters. The assignment design and Monte Carlo sample sizes match the capital simulation.

### Profit

| h | If-reporters | Trim rule | Upper-tail rejection | 95% MC interval | Same-distribution rejection | Control trimmed | Control trimmed and lower endpoint positive |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 0 | inclusive | 2.03% | 1.85%–2.20% | — | 47.23% | 1.00% |
| 0 | 0 | fractional | 1.21% | 1.08%–1.35% | — | 47.23% | 0.60% |
| 0.25 | 6 | inclusive | 3.95% | 3.71%–4.19% | 2.10% | 36.68% | 3.78% |
| 0.25 | 6 | fractional | 2.72% | 2.52%–2.92% | 1.30% | 36.68% | 2.64% |
| 0.5 | 13 | inclusive | 6.04% | 5.74%–6.33% | 2.02% | 23.47% | 6.00% |
| 0.5 | 13 | fractional | 4.97% | 4.70%–5.24% | 1.16% | 23.47% | 4.95% |
| 1 | 26 | inclusive | 5.80% | 5.51%–6.09% | 1.83% | 7.94% | 5.67% |
| 1 | 26 | fractional | 5.48% | 5.20%–5.77% | 0.74% | 7.94% | 5.41% |
| 1.5 | 39 | inclusive | 2.27% | 2.08%–2.45% | 1.70% | 1.93% | 1.90% |
| 1.5 | 39 | fractional | 2.04% | 1.86%–2.21% | 0.50% | 1.93% | 1.88% |

### Log income

| h | If-reporters | Trim rule | Upper-tail rejection | 95% MC interval | Same-distribution rejection | Control trimmed | Control trimmed and lower endpoint positive |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 0 | inclusive | 0.60% | 0.50%–0.70% | — | 51.67% | 0.10% |
| 0 | 0 | fractional | 0.42% | 0.34%–0.50% | — | 51.67% | 0.08% |
| 0.25 | 6 | inclusive | 0.58% | 0.49%–0.68% | 0.55% | 36.78% | 0.20% |
| 0.25 | 6 | fractional | 0.44% | 0.36%–0.53% | 0.40% | 36.78% | 0.17% |
| 0.5 | 13 | inclusive | 0.87% | 0.76%–0.99% | 0.43% | 23.64% | 0.42% |
| 0.5 | 13 | fractional | 0.65% | 0.55%–0.75% | 0.31% | 23.64% | 0.32% |
| 1 | 26 | inclusive | 1.63% | 1.47%–1.79% | 0.33% | 8.16% | 0.54% |
| 1 | 26 | fractional | 1.32% | 1.17%–1.46% | 0.20% | 8.16% | 0.44% |
| 1.5 | 39 | inclusive | 2.32% | 2.13%–2.50% | 0.12% | 2.03% | 0.48% |
| 1.5 | 39 | fractional | 1.90% | 1.73%–2.07% | 0.05% | 2.03% | 0.39% |

## Raw income

Run `python3 -I simulate.py income` to write `results_income.csv`. Raw income uses the top 19 of 382 observed treated values and 769 potential treated reporters. Reported zero incomes remain in the donor pool. The assignment design and Monte Carlo sample sizes match the capital simulation.

| h | If-reporters | Trim rule | Upper-tail rejection | 95% MC interval | Same-distribution rejection | Control trimmed | Control trimmed and lower endpoint positive |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 0 | inclusive | 1.92% | 1.75%–2.09% | — | 52.87% | 1.02% |
| 0 | 0 | fractional | 1.25% | 1.11%–1.39% | — | 52.87% | 0.66% |
| 0.25 | 7 | inclusive | 3.26% | 3.04%–3.48% | 1.99% | 33.57% | 3.10% |
| 0.25 | 7 | fractional | 2.34% | 2.15%–2.52% | 1.27% | 33.57% | 2.25% |
| 0.5 | 13 | inclusive | 4.62% | 4.36%–4.88% | 1.94% | 21.88% | 4.57% |
| 0.5 | 13 | fractional | 3.68% | 3.45%–3.91% | 1.18% | 21.88% | 3.66% |
| 1 | 26 | inclusive | 4.79% | 4.53%–5.06% | 1.43% | 6.53% | 4.70% |
| 1 | 26 | fractional | 4.48% | 4.22%–4.74% | 0.78% | 6.53% | 4.41% |
| 1.5 | 40 | inclusive | 1.45% | 1.30%–1.60% | 0.86% | 1.05% | 1.04% |
| 1.5 | 40 | fractional | 1.26% | 1.12%–1.39% | 0.44% | 1.05% | 1.02% |

## Conditional Lee

Run `python3 -I simulate.py OUTCOME conditional` using `capital`, `profit`, `income`, or `log_income` for OUTCOME. This reuses the populations and assignment draws for sign-adaptive Lee. The reporting-rate pretest and the complete-case comparison use the manuscript’s variance formulas and the same 5% two-sided normal critical value. A rejected pretest sends the draw to sign-adaptive Lee.

In each outcome CSV, `reject` counts rejections through the Lee branch. The `control_trims` and arm-by-endpoint counts also refer to the Lee branch. The final three columns record pretest nonrejections, complete-case rejections, and the total conditional Lee rejections. In the tables below, all rates use the full assignment count as their denominator. Monte Carlo intervals condition on the five synthetic populations.

### capital

| Design | h | Rule | Overall rejection | 95% MC interval | Pretest nonrejection | Complete-case rejection | Lee rejection |
|---|---:|---|---:|---:|---:|---:|---:|
| no if reporters | 0 | inclusive | 4.88% | 4.61%–5.15% | 95.42% | 4.76% | 0.12% |
| no if reporters | 0 | fractional | 4.81% | 4.55%–5.08% | 95.42% | 4.76% | 0.06% |
| upper tail | 0.25 | inclusive | 11.34% | 10.95%–11.73% | 93.54% | 11.20% | 0.14% |
| upper tail | 0.25 | fractional | 11.29% | 10.90%–11.68% | 93.54% | 11.20% | 0.08% |
| same distribution | 0.25 | inclusive | 4.80% | 4.54%–5.06% | 93.54% | 4.63% | 0.17% |
| same distribution | 0.25 | fractional | 4.70% | 4.44%–4.97% | 93.54% | 4.63% | 0.07% |
| upper tail | 0.5 | inclusive | 27.43% | 26.88%–27.98% | 88.99% | 27.31% | 0.12% |
| upper tail | 0.5 | fractional | 27.40% | 26.84%–27.95% | 88.99% | 27.31% | 0.09% |
| same distribution | 0.5 | inclusive | 4.72% | 4.45%–4.98% | 88.99% | 4.48% | 0.23% |
| same distribution | 0.5 | fractional | 4.56% | 4.31%–4.82% | 88.99% | 4.48% | 0.08% |
| upper tail | 1 | inclusive | 60.24% | 59.63%–60.85% | 71.41% | 60.22% | 0.02% |
| upper tail | 1 | fractional | 60.24% | 59.63%–60.85% | 71.41% | 60.22% | 0.02% |
| same distribution | 1 | inclusive | 4.18% | 3.93%–4.42% | 71.41% | 3.60% | 0.57% |
| same distribution | 1 | fractional | 3.83% | 3.59%–4.07% | 71.41% | 3.60% | 0.23% |
| upper tail | 1.5 | inclusive | 44.14% | 43.52%–44.75% | 44.58% | 44.13% | 0.01% |
| upper tail | 1.5 | fractional | 44.14% | 43.52%–44.75% | 44.58% | 44.13% | 0.01% |
| same distribution | 1.5 | inclusive | 3.23% | 3.01%–3.45% | 44.58% | 2.17% | 1.06% |
| same distribution | 1.5 | fractional | 2.57% | 2.38%–2.77% | 44.58% | 2.17% | 0.40% |

### profit

| Design | h | Rule | Overall rejection | 95% MC interval | Pretest nonrejection | Complete-case rejection | Lee rejection |
|---|---:|---|---:|---:|---:|---:|---:|
| no if reporters | 0 | inclusive | 4.96% | 4.69%–5.23% | 95.13% | 4.85% | 0.11% |
| no if reporters | 0 | fractional | 4.87% | 4.60%–5.13% | 95.13% | 4.85% | 0.02% |
| upper tail | 0.25 | inclusive | 10.65% | 10.27%–11.03% | 93.84% | 10.49% | 0.16% |
| upper tail | 0.25 | fractional | 10.53% | 10.15%–10.91% | 93.84% | 10.49% | 0.04% |
| same distribution | 0.25 | inclusive | 5.00% | 4.73%–5.27% | 93.84% | 4.89% | 0.11% |
| same distribution | 0.25 | fractional | 4.92% | 4.65%–5.19% | 93.84% | 4.89% | 0.03% |
| upper tail | 0.5 | inclusive | 22.56% | 22.06%–23.07% | 90.01% | 22.47% | 0.10% |
| upper tail | 0.5 | fractional | 22.52% | 22.02%–23.03% | 90.01% | 22.47% | 0.06% |
| same distribution | 0.5 | inclusive | 4.66% | 4.40%–4.93% | 90.01% | 4.46% | 0.20% |
| same distribution | 0.5 | fractional | 4.51% | 4.25%–4.77% | 90.01% | 4.46% | 0.04% |
| upper tail | 1 | inclusive | 48.87% | 48.25%–49.49% | 73.68% | 48.84% | 0.03% |
| upper tail | 1 | fractional | 48.87% | 48.25%–49.49% | 73.68% | 48.84% | 0.03% |
| same distribution | 1 | inclusive | 4.20% | 3.96%–4.45% | 73.68% | 3.77% | 0.44% |
| same distribution | 1 | fractional | 3.81% | 3.57%–4.05% | 73.68% | 3.77% | 0.04% |
| upper tail | 1.5 | inclusive | 46.06% | 45.44%–46.67% | 49.05% | 46.05% | 0.01% |
| upper tail | 1.5 | fractional | 46.05% | 45.43%–46.67% | 49.05% | 46.05% | 0.00% |
| same distribution | 1.5 | inclusive | 3.37% | 3.14%–3.59% | 49.05% | 2.64% | 0.73% |
| same distribution | 1.5 | fractional | 2.72% | 2.52%–2.93% | 49.05% | 2.64% | 0.09% |

### income

| Design | h | Rule | Overall rejection | 95% MC interval | Pretest nonrejection | Complete-case rejection | Lee rejection |
|---|---:|---|---:|---:|---:|---:|---:|
| no if reporters | 0 | inclusive | 4.82% | 4.55%–5.09% | 94.44% | 4.78% | 0.04% |
| no if reporters | 0 | fractional | 4.80% | 4.54%–5.07% | 94.44% | 4.78% | 0.02% |
| upper tail | 0.25 | inclusive | 9.89% | 9.52%–10.26% | 93.20% | 9.84% | 0.05% |
| upper tail | 0.25 | fractional | 9.87% | 9.50%–10.24% | 93.20% | 9.84% | 0.03% |
| same distribution | 0.25 | inclusive | 4.76% | 4.50%–5.02% | 93.20% | 4.69% | 0.07% |
| same distribution | 0.25 | fractional | 4.72% | 4.46%–4.99% | 93.20% | 4.69% | 0.03% |
| upper tail | 0.5 | inclusive | 18.51% | 18.03%–18.99% | 89.18% | 18.46% | 0.04% |
| upper tail | 0.5 | fractional | 18.50% | 18.02%–18.98% | 89.18% | 18.46% | 0.04% |
| same distribution | 0.5 | inclusive | 4.59% | 4.33%–4.85% | 89.18% | 4.54% | 0.05% |
| same distribution | 0.5 | fractional | 4.58% | 4.32%–4.84% | 89.18% | 4.54% | 0.04% |
| upper tail | 1 | inclusive | 46.68% | 46.06%–47.29% | 70.56% | 46.66% | 0.02% |
| upper tail | 1 | fractional | 46.68% | 46.06%–47.29% | 70.56% | 46.66% | 0.02% |
| same distribution | 1 | inclusive | 3.69% | 3.45%–3.92% | 70.56% | 3.56% | 0.12% |
| same distribution | 1 | fractional | 3.63% | 3.40%–3.86% | 70.56% | 3.56% | 0.07% |
| upper tail | 1.5 | inclusive | 38.51% | 37.90%–39.11% | 40.73% | 38.47% | 0.04% |
| upper tail | 1.5 | fractional | 38.49% | 37.89%–39.10% | 40.73% | 38.47% | 0.02% |
| same distribution | 1.5 | inclusive | 2.22% | 2.04%–2.40% | 40.73% | 2.04% | 0.18% |
| same distribution | 1.5 | fractional | 2.17% | 1.99%–2.35% | 40.73% | 2.04% | 0.13% |

### log income

| Design | h | Rule | Overall rejection | 95% MC interval | Pretest nonrejection | Complete-case rejection | Lee rejection |
|---|---:|---|---:|---:|---:|---:|---:|
| no if reporters | 0 | inclusive | 4.69% | 4.43%–4.95% | 94.82% | 4.69% | 0.00% |
| no if reporters | 0 | fractional | 4.69% | 4.43%–4.95% | 94.82% | 4.69% | 0.00% |
| upper tail | 0.25 | inclusive | 5.75% | 5.46%–6.04% | 93.68% | 5.75% | 0.00% |
| upper tail | 0.25 | fractional | 5.75% | 5.46%–6.04% | 93.68% | 5.75% | 0.00% |
| same distribution | 0.25 | inclusive | 4.64% | 4.38%–4.90% | 93.68% | 4.64% | 0.00% |
| same distribution | 0.25 | fractional | 4.64% | 4.38%–4.90% | 93.68% | 4.64% | 0.00% |
| upper tail | 0.5 | inclusive | 8.58% | 8.23%–8.93% | 90.43% | 8.57% | 0.01% |
| upper tail | 0.5 | fractional | 8.58% | 8.23%–8.92% | 90.43% | 8.57% | 0.00% |
| same distribution | 0.5 | inclusive | 4.47% | 4.22%–4.73% | 90.43% | 4.46% | 0.01% |
| same distribution | 0.5 | fractional | 4.47% | 4.21%–4.72% | 90.43% | 4.46% | 0.00% |
| upper tail | 1 | inclusive | 18.05% | 17.58%–18.53% | 73.71% | 18.03% | 0.02% |
| upper tail | 1 | fractional | 18.05% | 17.58%–18.53% | 73.71% | 18.03% | 0.02% |
| same distribution | 1 | inclusive | 3.74% | 3.51%–3.98% | 73.71% | 3.74% | 0.01% |
| same distribution | 1 | fractional | 3.74% | 3.50%–3.98% | 73.71% | 3.74% | 0.00% |
| upper tail | 1.5 | inclusive | 24.35% | 23.82%–24.88% | 50.64% | 24.22% | 0.13% |
| upper tail | 1.5 | fractional | 24.32% | 23.78%–24.85% | 50.64% | 24.22% | 0.10% |
| same distribution | 1.5 | inclusive | 2.56% | 2.37%–2.76% | 50.64% | 2.54% | 0.02% |
| same distribution | 1.5 | fractional | 2.54% | 2.35%–2.74% | 50.64% | 2.54% | 0.00% |
