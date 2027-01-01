#!/usr/bin/env python3
"""
Prometheus Quant Engine v2.1 — Reproducible Numerical Verification Suite.

Modes:
  --mode demo           (Default) Zero registration using `pmt_live_public_colab_demo`.
                        Executes 3 verified 1D GBM benchmarks (<= 100k OPS_eff each; 3 req/min limit).
  --mode institutional  Uses private PROMETHEUS_API_KEY (~0.670 Cr total out of 1.00 Cr free seed).
                        Audits all 7 quantitative engines: sync singles, atomic /batch, async
                        Fargate Spot jobs, 5D Portfolio VaR/CVaR Euler, and Heston 15-quote calibration.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
import sys
import time
from typing import Optional

from prometheus_qengine import (
    AsianOption,
    AutocallableOption,
    BarrierOption,
    BarrierType,
    CalibrationQuote,
    EuropeanOption,
    HestonCalibrationRequest,
    HestonOption,
    HestonPayoffType,
    MonitoringType,
    MultiAssetGreeksMode,
    MultiAssetOption,
    MultiAssetPayoffType,
    OptionType,
    PortfolioRiskRequest,
    PrometheusClient,
    RiskDistribution,
    build_equicorrelation_matrix,
)

from .references import (
    bsm_full,
    bsm_price,
    cos_heston_bates,
    gaussian_portfolio_risk_exact,
    geometric_asian_discrete_price,
    margrabe_full,
    reiner_rubinstein_down_out_call,
    stulz_2d_full,
)

DEMO_API_KEY = "pmt_live_public_colab_demo"
DEFAULT_BASE_URL = "https://api.prometheusquantengine.com/api/v1"


@dataclass
class AuditRow:
    name: str
    reference_model: str
    engine_value: float
    reference_value: float
    abs_error: float
    rel_error_pct: float
    wall_ms: float
    ops_eff: int
    cost_cr: float
    passed: bool
    note: str = ""


def _rel_pct(val: float, ref: float) -> float:
    return (abs(val - ref) / abs(ref) * 100.0) if abs(ref) > 1e-12 else abs(val - ref) * 100.0


def _max_matrix_asymmetry(mat: list[list[Optional[float]]]) -> float:
    n = len(mat)
    if n == 0:
        return float("inf")
    return max(
        abs(float(mat[i][j] or 0.0) - float(mat[j][i] or 0.0))
        for i in range(n)
        for j in range(n)
    )


def run_demo_suite(client: PrometheusClient) -> list[AuditRow]:
    """3 zero-registration 1D GBM benchmarks (<= 100k OPS_eff each; 3 req/min demo limit)."""
    rows: list[AuditRow] = []

    # 1. European Call (q=2%) vs exact BSM (100k OPS_eff)
    opt1 = EuropeanOption(
        s_0=100.0, strike=100.0, volatility=0.20, time_to_maturity=1.0,
        risk_free_rate=0.05, dividend_yield=0.02, option_type=OptionType.CALL,
        n_simulations=100_000, seed=42, label="Bench_Demo_BSM_Call",
    )
    t0 = time.perf_counter()
    r1 = client.price(opt1)
    ms1 = (time.perf_counter() - t0) * 1000.0
    ref1 = bsm_full(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, True)
    err1 = abs(r1.fair_value - ref1["price"])
    rows.append(AuditRow(
        name="1. GBM European Call (q=2%)",
        reference_model="Black-Scholes-Merton",
        engine_value=r1.fair_value,
        reference_value=ref1["price"],
        abs_error=err1,
        rel_error_pct=_rel_pct(r1.fair_value, ref1["price"]),
        wall_ms=ms1,
        ops_eff=r1.ops_eff or opt1.estimate_ops_eff(),
        cost_cr=r1.credits_cost,
        passed=err1 < 1e-4 and abs((r1.delta or 0.0) - ref1["delta"]) < 1e-3,
        note=f"Delta err={abs((r1.delta or 0.0) - ref1['delta']):.2e}",
    ))

    # 2. European Put + Exact Put-Call Parity Check (100k OPS_eff)
    opt2 = EuropeanOption(
        s_0=100.0, strike=100.0, volatility=0.20, time_to_maturity=1.0,
        risk_free_rate=0.05, dividend_yield=0.02, option_type=OptionType.PUT,
        n_simulations=100_000, seed=42, label="Bench_Demo_BSM_Put",
    )
    t0 = time.perf_counter()
    r2 = client.price(opt2)
    ms2 = (time.perf_counter() - t0) * 1000.0
    ref2 = bsm_full(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, False)
    parity_lhs = r1.fair_value - r2.fair_value
    parity_rhs = 100.0 * math.exp(-0.02) - 100.0 * math.exp(-0.05)
    parity_err = abs(parity_lhs - parity_rhs)
    rows.append(AuditRow(
        name="2. GBM European Put-Call Parity",
        reference_model="Exact BSM Parity",
        engine_value=r2.fair_value,
        reference_value=ref2["price"],
        abs_error=abs(r2.fair_value - ref2["price"]),
        rel_error_pct=_rel_pct(r2.fair_value, ref2["price"]),
        wall_ms=ms2,
        ops_eff=r2.ops_eff or opt2.estimate_ops_eff(),
        cost_cr=r2.credits_cost,
        passed=parity_err < 1e-4,
        note=f"|C-P-(Se^-qT-Ke^-rT)|={parity_err:.2e}",
    ))

    # 3. Arithmetic Asian Call (10k x 10 = 100k OPS_eff) vs Exact Geometric Lower Bound & BSM Upper Bound
    opt3 = AsianOption(
        s_0=100.0, strike=100.0, volatility=0.20, time_to_maturity=1.0,
        risk_free_rate=0.05, dividend_yield=0.02, option_type=OptionType.CALL,
        n_simulations=10_000, m_steps=10, seed=42, label="Bench_Demo_Asian_CV",
    )
    t0 = time.perf_counter()
    r3 = client.price(opt3)
    ms3 = (time.perf_counter() - t0) * 1000.0
    geom_lb = geometric_asian_discrete_price(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, 10, True)
    ci_width = (r3.ci_upper - r3.ci_lower) if (r3.ci_upper is not None and r3.ci_lower is not None) else 999.0
    rows.append(AuditRow(
        name="3. GBM Arithmetic Asian (10k x 10)",
        reference_model="Geom Asian AM-GM LB",
        engine_value=r3.fair_value,
        reference_value=geom_lb,
        abs_error=r3.fair_value - geom_lb,
        rel_error_pct=_rel_pct(r3.fair_value, geom_lb),
        wall_ms=ms3,
        ops_eff=r3.ops_eff or opt3.estimate_ops_eff(),
        cost_cr=r3.credits_cost,
        passed=(geom_lb < r3.fair_value < ref1["price"] and ci_width < 0.05),
        note=f"GeomLB={geom_lb:.4f} < Arith < Euro, CI={ci_width:.4f}",
    ))

    return rows


def run_institutional_suite(client: PrometheusClient) -> list[AuditRow]:
    """
    High-precision institutional suite (~0.670 Cr total out of 1.00 Cr free Seed Allocation).
    Audits all 7 quantitative engines: sync singles, atomic /batch, async Fargate Spot jobs,
    5D Gaussian Portfolio VaR/CVaR + Euler, and Heston 15-quote surface calibration.
    """
    rows: list[AuditRow] = []

    # Call 1 (Sync Single): 1M-path European Call vs exact BSM (0.010 Cr)
    opt_eur = EuropeanOption(
        s_0=100.0, strike=100.0, volatility=0.20, time_to_maturity=1.0,
        risk_free_rate=0.05, dividend_yield=0.02, option_type=OptionType.CALL,
        n_simulations=1_000_000, seed=42, label="Bench_Inst_BSM_1M",
    )
    t0 = time.perf_counter()
    r_eur = client.price(opt_eur)
    ms_eur = (time.perf_counter() - t0) * 1000.0
    ref_eur = bsm_full(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, True)
    rows.append(AuditRow(
        name="1. GBM European 1M (q=2%)",
        reference_model="Black-Scholes-Merton",
        engine_value=r_eur.fair_value,
        reference_value=ref_eur["price"],
        abs_error=abs(r_eur.fair_value - ref_eur["price"]),
        rel_error_pct=_rel_pct(r_eur.fair_value, ref_eur["price"]),
        wall_ms=ms_eur,
        ops_eff=r_eur.ops_eff or opt_eur.estimate_ops_eff(),
        cost_cr=r_eur.credits_cost,
        passed=abs(r_eur.fair_value - ref_eur["price"]) < 1e-5,
        note="Control Variate collapse",
    ))

    # Call 2 (Sync /batch): Continuous Barrier DO + DI (13M OPS_eff = 0.130 Cr)
    b_do = BarrierOption(
        s_0=100.0, strike=100.0, volatility=0.25, time_to_maturity=1.0,
        risk_free_rate=0.05, dividend_yield=0.02, option_type=OptionType.CALL,
        n_simulations=100_000, m_steps=50, barrier_type=BarrierType.DOWN_AND_OUT,
        barrier_level=85.0, monitoring=MonitoringType.CONTINUOUS, seed=2026,
        label="Bench_Inst_Barrier_DO",
    )
    b_di = BarrierOption(
        s_0=100.0, strike=100.0, volatility=0.25, time_to_maturity=1.0,
        risk_free_rate=0.05, dividend_yield=0.02, option_type=OptionType.CALL,
        n_simulations=100_000, m_steps=50, barrier_type=BarrierType.DOWN_AND_IN,
        barrier_level=85.0, monitoring=MonitoringType.CONTINUOUS, seed=2026,
        label="Bench_Inst_Barrier_DI",
    )
    t0 = time.perf_counter()
    batch_bar = client.price_batch([b_do, b_di], batch_label="Bench_Inst_Barrier_Parity")
    ms_bar = (time.perf_counter() - t0) * 1000.0
    res_do, res_di = batch_bar.results[0], batch_bar.results[1]
    rr_do = reiner_rubinstein_down_out_call(100.0, 100.0, 85.0, 1.0, 0.05, 0.02, 0.25)
    van_ref = bsm_price(100.0, 100.0, 1.0, 0.05, 0.02, 0.25, True)
    parity_err = abs((res_do.fair_value + res_di.fair_value) - van_ref)
    rows.append(AuditRow(
        name="2. /batch Cont Barrier DO (100k x 50)",
        reference_model="Reiner-Rubinstein",
        engine_value=res_do.fair_value,
        reference_value=rr_do,
        abs_error=abs(res_do.fair_value - rr_do),
        rel_error_pct=_rel_pct(res_do.fair_value, rr_do),
        wall_ms=ms_bar,
        ops_eff=batch_bar.total_ops_eff,
        cost_cr=batch_bar.total_credits_cost,
        passed=_rel_pct(res_do.fair_value, rr_do) < 0.35 and parity_err < 1e-4,
        note=f"|DO+DI-BS|={parity_err:.2e}",
    ))

    # Call 3 (Async /batch on Fargate Spot): Heston Feller-Violated + Bates Crash Put (25.6M OPS_eff = 0.256 Cr)
    h_put = HestonOption(
        payoff_type=HestonPayoffType.EUROPEAN, s_0=100.0, strike=90.0,
        time_to_maturity=1.0, risk_free_rate=0.05, dividend_yield=0.01,
        option_type=OptionType.PUT, v_0=0.04, kappa=2.0, theta=0.04,
        xi=0.45, rho=-0.70, n_simulations=50_000, m_steps=64, seed=42,
        label="Bench_Inst_Heston_FellerViol",
    )
    b_put = HestonOption(
        payoff_type=HestonPayoffType.EUROPEAN, s_0=100.0, strike=90.0,
        time_to_maturity=1.0, risk_free_rate=0.05, dividend_yield=0.01,
        option_type=OptionType.PUT, v_0=0.04, kappa=2.0, theta=0.04,
        xi=0.45, rho=-0.70, lambda_j=0.60, mu_j=-0.15, sigma_j=0.20,
        n_simulations=50_000, m_steps=64, seed=42, label="Bench_Inst_Bates_Crash",
    )
    t0 = time.perf_counter()
    batch_sv = client.price_batch([h_put, b_put], batch_label="Bench_Inst_Heston_Bates_Async")
    ms_sv = (time.perf_counter() - t0) * 1000.0
    res_h, res_b = batch_sv.results[0], batch_sv.results[1]
    ref_h = cos_heston_bates(100.0, 90.0, 1.0, 0.05, 0.01, 0.04, 2.0, 0.04, 0.45, -0.70, False)
    ref_b = cos_heston_bates(100.0, 90.0, 1.0, 0.05, 0.01, 0.04, 2.0, 0.04, 0.45, -0.70, False, 0.60, -0.15, 0.20)
    rows.append(AuditRow(
        name="3a. Async /batch Heston QE-M (Feller=F)",
        reference_model="Fang-Oosterlee COS",
        engine_value=res_h.fair_value,
        reference_value=ref_h,
        abs_error=abs(res_h.fair_value - ref_h),
        rel_error_pct=_rel_pct(res_h.fair_value, ref_h),
        wall_ms=ms_sv,
        ops_eff=res_h.ops_eff or h_put.estimate_ops_eff(),
        cost_cr=res_h.credits_cost,
        passed=_rel_pct(res_h.fair_value, ref_h) < 1.2 and res_h.feller_satisfied is False,
        note="Fargate Spot async batch",
    ))
    rows.append(AuditRow(
        name="3b. Async /batch Bates Crash Put",
        reference_model="COS-Bates Exact",
        engine_value=res_b.fair_value,
        reference_value=ref_b,
        abs_error=abs(res_b.fair_value - ref_b),
        rel_error_pct=_rel_pct(res_b.fair_value, ref_b),
        wall_ms=ms_sv,
        ops_eff=res_b.ops_eff or b_put.estimate_ops_eff(),
        cost_cr=res_b.credits_cost,
        passed=_rel_pct(res_b.fair_value, ref_b) < 1.5 and res_b.model_type == "Bates",
        note=f"Jump prem=+${res_b.fair_value - res_h.fair_value:.3f}",
    ))

    # Call 4 (Sync /batch): 500k-path Margrabe + Stulz Worst-Of + Stulz Best-Of (4.725M OPS_eff = 0.04725 Cr)
    m_spread = MultiAssetOption(
        payoff_type=MultiAssetPayoffType.BASKET,
        s_0=[100.0, 95.0], volatilities=[0.25, 0.30], dividend_yields=[0.02, 0.03],
        corr_matrix=build_equicorrelation_matrix(2, 0.55), weights=[1.0, -1.0],
        strike=0.0, time_to_maturity=1.0, risk_free_rate=0.05,
        option_type=OptionType.CALL, n_simulations=500_000, m_steps=1,
        greeks_mode=MultiAssetGreeksMode.FULL_CROSS_GAMMA, seed=2026, label="Bench_Inst_Margrabe",
    )
    s_wo = MultiAssetOption(
        payoff_type=MultiAssetPayoffType.WORST_OF,
        s_0=[100.0, 100.0], volatilities=[0.25, 0.35], dividend_yields=[0.02, 0.03],
        corr_matrix=build_equicorrelation_matrix(2, 0.60), strike=0.95,
        time_to_maturity=1.0, risk_free_rate=0.05, option_type=OptionType.CALL,
        notional=100.0, n_simulations=500_000, m_steps=1,
        greeks_mode=MultiAssetGreeksMode.FULL_CROSS_GAMMA, seed=2026, label="Bench_Inst_Stulz_WO",
    )
    s_bo = MultiAssetOption(
        payoff_type=MultiAssetPayoffType.BEST_OF,
        s_0=[100.0, 100.0], volatilities=[0.25, 0.35], dividend_yields=[0.02, 0.03],
        corr_matrix=build_equicorrelation_matrix(2, 0.60), strike=1.05,
        time_to_maturity=1.0, risk_free_rate=0.05, option_type=OptionType.PUT,
        notional=100.0, n_simulations=500_000, m_steps=1,
        greeks_mode=MultiAssetGreeksMode.FULL_CROSS_GAMMA, seed=2026, label="Bench_Inst_Stulz_BO",
    )
    t0 = time.perf_counter()
    batch_2d = client.price_batch([m_spread, s_wo, s_bo], batch_label="Bench_Inst_2D_Exact")
    ms_2d = (time.perf_counter() - t0) * 1000.0
    rm, rwo, rbo = batch_2d.results
    ref_m = margrabe_full(100.0, 95.0, 1.0, 0.02, 0.03, 0.25, 0.30, 0.55)
    ref_wo = stulz_2d_full(100.0, 100.0, 95.0, 1.0, 0.05, 0.02, 0.03, 0.25, 0.35, 0.60, True, True)
    ref_bo = stulz_2d_full(100.0, 100.0, 105.0, 1.0, 0.05, 0.02, 0.03, 0.25, 0.35, 0.60, False, False)

    for lbl, rmod, res_item, ref_d in (
        ("4a. /batch 2D Margrabe 500k", "Margrabe (1978)", rm, ref_m),
        ("4b. /batch 2D Worst-Of Call 500k", "Stulz (1982)", rwo, ref_wo),
        ("4c. /batch 2D Best-Of Put 500k", "Stulz (1982)", rbo, ref_bo),
    ):
        rows.append(AuditRow(
            name=lbl,
            reference_model=rmod,
            engine_value=res_item.fair_value,
            reference_value=ref_d["price"],
            abs_error=abs(res_item.fair_value - ref_d["price"]),
            rel_error_pct=_rel_pct(res_item.fair_value, ref_d["price"]),
            wall_ms=ms_2d,
            ops_eff=res_item.ops_eff or 1_575_000,
            cost_cr=res_item.credits_cost,
            passed=_rel_pct(res_item.fair_value, ref_d["price"]) < 0.35,
            note=f"G01={res_item.cross_gammas[0][1]:.5f} vs {ref_d['cross_gamma01']:.5f}",
        ))

    # Call 5 (Async Single on Fargate Spot): 5D Phoenix Autocallable 5x5 Cross-Gamma (16.2M OPS_eff = 0.162 Cr)
    ac_5d = AutocallableOption(
        s_0=[100.0] * 5, volatilities=[0.35, 0.40, 0.45, 0.38, 0.42],
        dividend_yields=[0.01, 0.00, 0.02, 0.01, -0.02],
        corr_matrix=build_equicorrelation_matrix(5, 0.65),
        time_to_maturity=1.0, risk_free_rate=0.05, n_simulations=100_000, m_steps=12,
        notional=100.0, autocall_barrier=1.00, coupon_barrier=0.70, coupon_rate=0.015,
        ki_barrier=0.60, memory_coupon=True, greeks_mode=MultiAssetGreeksMode.FULL_CROSS_GAMMA,
        seed=2026, label="Bench_Inst_5D_Autocall",
    )
    t0 = time.perf_counter()
    r5d = client.price(ac_5d)
    ms_5d = (time.perf_counter() - t0) * 1000.0
    asym5 = _max_matrix_asymmetry(r5d.cross_gammas)
    rows.append(AuditRow(
        name="5. Async 5D Phoenix Autocall (5x5 CG)",
        reference_model="Exact Symmetry",
        engine_value=asym5,
        reference_value=0.0,
        abs_error=asym5,
        rel_error_pct=0.0,
        wall_ms=ms_5d,
        ops_eff=r5d.ops_eff or ac_5d.estimate_ops_eff(),
        cost_cr=r5d.credits_cost,
        passed=(asym5 == 0.0 and len(r5d.cross_gammas) == 5 and 0.0 < r5d.fair_value < 120.0),
        note=f"FV={r5d.fair_value:.2f}, AC={100*(r5d.autocall_probability or 0):.1f}%, Life={r5d.expected_life:.3f}Y",
    ))

    # Call 6 (Sync Risk): 5D Gaussian Portfolio VaR/CVaR + Euler vs Exact Closed Form (1.5M OPS_eff = 0.015 Cr)
    pos_5 = [500_000.0, 300_000.0, -200_000.0, 250_000.0, 150_000.0]
    mu_5 = [0.08, 0.10, 0.05, 0.12, 0.06]
    vol_5 = [0.20, 0.30, 0.25, 0.35, 0.18]
    corr_5 = [
        [1.00, 0.55, 0.40, 0.35, 0.25],
        [0.55, 1.00, 0.50, 0.45, 0.30],
        [0.40, 0.50, 1.00, 0.30, 0.20],
        [0.35, 0.45, 0.30, 1.00, 0.40],
        [0.25, 0.30, 0.20, 0.40, 1.00],
    ]
    T_10d = 10.0 / 252.0
    risk_req = PortfolioRiskRequest(
        positions=pos_5, expected_returns=mu_5, volatilities=vol_5, corr_matrix=corr_5,
        horizon_years=T_10d, distribution=RiskDistribution.GAUSSIAN,
        confidence_levels=[0.95, 0.99], n_simulations=200_000,
        compute_component_risk=True, seed=2026, label="Bench_Inst_PortfolioRisk_5D",
    )
    t0 = time.perf_counter()
    r_risk = client.compute_portfolio_risk(risk_req)
    ms_risk = (time.perf_counter() - t0) * 1000.0
    ref_risk = gaussian_portfolio_risk_exact(pos_5, mu_5, vol_5, corr_5, T_10d, alpha=0.99)
    m99 = r_risk.metrics[-1]
    euler_gap = abs(sum(float(x or 0.0) for x in m99.component_cvar) - m99.cvar)
    rows.append(AuditRow(
        name="6. 5D Portfolio CVaR99 + Euler",
        reference_model="Gaussian Exact + Euler",
        engine_value=m99.cvar,
        reference_value=float(ref_risk["cvar"]),
        abs_error=abs(m99.cvar - float(ref_risk["cvar"])),
        rel_error_pct=_rel_pct(m99.cvar, float(ref_risk["cvar"])),
        wall_ms=ms_risk,
        ops_eff=r_risk.ops_eff,
        cost_cr=r_risk.credits_cost,
        passed=_rel_pct(m99.cvar, float(ref_risk["cvar"])) < 1.5 and euler_gap < 1e-4,
        note=f"Euler gap={euler_gap:.2e}",
    ))

    # Call 7 (Sync Calibration): 15-Quote Heston Surface Recovery (5M OPS_eff = 0.050 Cr)
    cal_quotes = []
    for T_q in (0.25, 0.50, 1.00):
        for K_q in (85.0, 92.5, 100.0, 107.5, 115.0):
            is_c = K_q >= 100.0
            p_q = cos_heston_bates(100.0, K_q, T_q, 0.05, 0.02, 0.04, 2.0, 0.04, 0.35, -0.70, is_c)
            cal_quotes.append(
                CalibrationQuote(
                    strike=K_q, time_to_maturity=T_q,
                    option_type=OptionType.CALL if is_c else OptionType.PUT,
                    market_price=round(p_q, 6),
                )
            )
    cal_req = HestonCalibrationRequest(
        s_0=100.0, risk_free_rate=0.05, dividend_yield=0.02,
        quotes=cal_quotes, calibrate_bates=False, n_starts=8, max_iter=60,
        seed=42, label="Bench_Inst_Heston_Calib_15Q",
    )
    t0 = time.perf_counter()
    r_cal = client.calibrate_heston(cal_req)
    ms_cal = (time.perf_counter() - t0) * 1000.0
    rows.append(AuditRow(
        name="7. Heston 15-Quote Surface Calib",
        reference_model="COS + Multi-Start LM",
        engine_value=r_cal.rmse_iv_bps,
        reference_value=0.0,
        abs_error=r_cal.rmse_iv_bps,
        rel_error_pct=0.0,
        wall_ms=ms_cal,
        ops_eff=r_cal.ops_eff,
        cost_cr=r_cal.credits_cost,
        passed=(
            r_cal.converged
            and r_cal.rmse_iv_bps < 0.05
            and abs(r_cal.rho - (-0.70)) < 1e-3
            and bool(r_cal.heston_option_template)
        ),
        note=f"v0={r_cal.v_0:.4f}, xi={r_cal.xi:.3f}, rho={r_cal.rho:.3f}",
    ))

    return rows


def print_report(rows: list[AuditRow], mode: str, base_url: str) -> None:
    print("=" * 120)
    print(f" PROMETHEUS QUANT ENGINE v2.1 — REPRODUCIBLE BENCHMARK AUDIT ({mode.upper()})")
    print(f" Target API: {base_url}")
    print("=" * 120)
    print(
        f" {'Benchmark':<39} | {'Reference':<22} | {'Engine':>12} | {'Ref':>12} | {'Rel Err':>8} | {'Status':<6} | Note"
    )
    print("-" * 120)
    total_cost = 0.0
    for r in rows:
        total_cost += r.cost_cr
        status = "PASS" if r.passed else "FAIL"
        print(
            f" {r.name:<39} | {r.reference_model:<22} | {r.engine_value:12.5f} | "
            f"{r.reference_value:12.5f} | {r.rel_error_pct:7.4f}% | {status:<6} | {r.note}"
        )
    print("-" * 120)
    passed_count = sum(1 for r in rows if r.passed)
    print(f" Passed: {passed_count}/{len(rows)} | Total Billed Credits: {total_cost:.6f} Cr")
    print("=" * 120)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prometheus Quant Engine v2.1 Benchmark Suite")
    parser.add_argument(
        "--mode",
        choices=["demo", "institutional"],
        default="demo",
        help="demo (zero signup, 3 GBM checks <=100k OPS_eff) or institutional (private API key, ~0.670 Cr across all 7 engines)",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("PROMETHEUS_BASE_URL", DEFAULT_BASE_URL),
        help="Optional API base URL override (e.g., dedicated VPC or on-premise endpoint)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write machine-readable JSON audit report",
    )
    args = parser.parse_args()

    api_key = os.getenv("PROMETHEUS_API_KEY", "").strip()
    if args.mode == "demo":
        api_key = api_key or DEMO_API_KEY
    elif not api_key or api_key == DEMO_API_KEY:
        print(
            "ERROR: --mode institutional requires a private PROMETHEUS_API_KEY "
            "(claim 1.00 Free Cr = 100M OPS_eff at https://prometheusquantengine.com).",
            file=sys.stderr,
        )
        sys.exit(2)

    with PrometheusClient(api_key=api_key, base_url=args.base_url) as client:
        rows = run_demo_suite(client) if args.mode == "demo" else run_institutional_suite(client)

    print_report(rows, args.mode, args.base_url)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump([asdict(r) for r in rows], fh, indent=2)
        print(f"Saved JSON report to {args.json_out}")

    if not all(r.passed for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
