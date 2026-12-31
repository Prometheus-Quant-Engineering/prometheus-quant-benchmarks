# Prometheus Quant Engine v2.1 — Reproducible Numerical Benchmarks

[![API Status](https://img.shields.io/badge/API-Online-success?style=for-the-badge&color=059669)](https://prometheusquantengine.com/status)
[![Documentation](https://img.shields.io/badge/Docs-Read-blue?style=for-the-badge)](https://prometheusquantengine.com/web-docs)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

Independent, zero-trust numerical audit suite verifying all **7 quantitative engines** of **[Prometheus Quant Engine v2.1](https://prometheusquantengine.com)** against exact closed-form and semi-analytical pricing & risk references implemented in **pure Python stdlib (`math` + `cmath`)**.

## Audited Analytical References

| Engine / Contract | Pure-Python Exact Reference | Verified Invariants |
| :--- | :--- | :--- |
| **GBM European (`q = 2%`)** | Black–Scholes–Merton (1973) | Fair Value (`< 1e-5` at 1M paths), analytical Delta, and exact Put-Call Parity |
| **GBM Arithmetic Asian** | Discrete Geometric Asian AM–GM Lower Bound | Strict bound `Geom < Arith < Euro` + optimal-$\beta^*$ Control Variate CI collapse |
| **GBM Continuous Barrier** | Reiner–Rubinstein (1991) | Brownian Bridge survival accuracy + exact Knock-In / Knock-Out parity |
| **Heston QE-M (`Feller` OK & Violated)** | Fang–Oosterlee (2008) COS + Albrecher (2007) Little Trap | Zero Euler truncation bias under $2\kappa\theta < \xi^2$ + `feller_satisfied` telemetry |
| **Bates Jump-Diffusion** | Fang–Oosterlee (2008) COS-Bates | Compound Poisson crash-skew tail risk premium |
| **2D Exchange Spread (`w = [1, -1]`)** | Margrabe (1978) | Fair Value, Deltas, Cross-Gamma, and exact `Rho == 0` |
| **2D Worst-Of Call & Best-Of Put** | Stulz (1982) via Genz (2004) 16-pt BVN quadrature | Fair Value, Deltas, and analytical Cross-Gamma $\Gamma_{01}$ |
| **5D Phoenix Autocallable** | Matrix Symmetry & Financial Bounds | Exact symmetric Cross-Gamma $\max|\Gamma_{ij} - \Gamma_{ji}| == 0.0$ |
| **5D Portfolio VaR / CVaR + Euler** | Exact Multivariate Gaussian VaR / CVaR & Euler Theorem | $\text{CVaR}_{99}$ convergence + exact additive $\sum \text{ComponentCVaR}_i = \text{CVaR}$ |
| **Heston 15-Quote Surface Calibration** | Synthetic COS Surface Recovery | Exact 5-parameter recovery (`RMSE < 0.05 bps`) + `heston_option_template` |

## Quickstart: Zero-Registration Audit (`--mode demo`)

Runs 3 deterministic 1D GBM benchmarks (European Call vs BSM, Put-Call Parity, and Arithmetic Asian vs Geometric lower bound) using the **Public Demo Key** (`pmt_live_public_colab_demo`, strictly $\le 100\text{k OPS}_{\text{eff}}$ per call, `3 req/min` per IP):

```bash
git clone https://github.com/Prometheus-Quant-Engineering/prometheus-quant-benchmarks.git
cd prometheus-quant-benchmarks
pip install -e .
prometheus-benchmarks --mode demo
```

## Full Institutional Audit (`--mode institutional`)

Exercises all 7 engines across synchronous singles, atomic `/batch` calls, offloaded **AWS SQS / Fargate Spot** jobs (`500k` 2D exact grids, Feller-violating Heston/Bates async batch, `5×5` Cross-Gamma 5D Phoenix Autocallable), 5D Portfolio VaR/CVaR + Euler, and 15-quote Heston surface calibration. Total compute cost: **`~0.670 Cr`** (fits inside your free **`1.00 Cr`** developer sandbox):

```bash
export PROMETHEUS_API_KEY="pmt_live_your_api_key_here"
prometheus-benchmarks --mode institutional --json-out benchmark_report.json
```

> **Dedicated VPC / On-Premise Deployments:** You may optionally pass `--base-url` (or set `PROMETHEUS_BASE_URL`) to target a licensed private cluster endpoint.

## Run Offline Reference Unit Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## Disclaimer & License

Prometheus Quant Engine provides cloud numerical computation software and is not a registered broker-dealer or investment advisor. This repository is distributed under the MIT License.
