import math
import pytest

from prometheus_benchmarks.references import (
    bsm_full,
    bsm_price,
    cos_heston_bates,
    gaussian_portfolio_risk_exact,
    geometric_asian_discrete_price,
    margrabe_full,
    reiner_rubinstein_down_out_call,
    stulz_2d_full,
)


def test_bsm_and_cos_zero_vol_of_vol_identity():
    bs = bsm_full(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, is_call=True)
    cos_bs = cos_heston_bates(
        100.0, 100.0, 1.0, 0.05, 0.02, v_0=0.04, kappa=2.0, theta=0.04, xi=0.0, rho=-0.7, is_call=True
    )
    assert bs["price"] == pytest.approx(9.22700551, abs=1e-7)
    assert cos_bs == pytest.approx(bs["price"], abs=1e-7)

    geom_asian = geometric_asian_discrete_price(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, 10, is_call=True)
    assert 0.0 < geom_asian < bs["price"]


def test_put_call_parity_on_cos_heston_and_bates():
    c_h = cos_heston_bates(100.0, 95.0, 1.0, 0.05, 0.01, 0.04, 2.0, 0.04, 0.45, -0.70, is_call=True)
    p_h = cos_heston_bates(100.0, 95.0, 1.0, 0.05, 0.01, 0.04, 2.0, 0.04, 0.45, -0.70, is_call=False)
    rhs = 100.0 * math.exp(-0.01) - 95.0 * math.exp(-0.05)
    assert (c_h - p_h) == pytest.approx(rhs, abs=1e-8)

    c_b = cos_heston_bates(100.0, 90.0, 1.0, 0.05, 0.01, 0.04, 2.0, 0.04, 0.45, -0.70, True, 0.60, -0.15, 0.20)
    p_b = cos_heston_bates(100.0, 90.0, 1.0, 0.05, 0.01, 0.04, 2.0, 0.04, 0.45, -0.70, False, 0.60, -0.15, 0.20)
    rhs_b = 100.0 * math.exp(-0.01) - 90.0 * math.exp(-0.05)
    assert (c_b - p_b) == pytest.approx(rhs_b, abs=1e-8)
    assert p_b > p_h


def test_reiner_rubinstein_margrabe_and_stulz():
    rr = reiner_rubinstein_down_out_call(100.0, 100.0, 85.0, 1.0, 0.05, 0.02, 0.25)
    van = bsm_price(100.0, 100.0, 1.0, 0.05, 0.02, 0.25, True)
    assert 0.0 < rr < van

    m = margrabe_full(100.0, 95.0, 1.0, 0.02, 0.03, 0.25, 0.30, 0.55)
    assert m["price"] > 5.0
    assert m["delta0"] > 0.0 and m["delta1"] < 0.0

    wo = stulz_2d_full(100.0, 100.0, 95.0, 1.0, 0.05, 0.02, 0.03, 0.25, 0.35, 0.60, True, True)
    bo = stulz_2d_full(100.0, 100.0, 105.0, 1.0, 0.05, 0.02, 0.03, 0.25, 0.35, 0.60, False, False)
    assert wo["price"] > 0.0 and bo["price"] > 0.0
    assert wo["cross_gamma01"] > 0.0


def test_gaussian_portfolio_risk_exact_euler():
    pos = [500_000.0, -200_000.0]
    ref = gaussian_portfolio_risk_exact(
        positions=pos,
        expected_returns=[0.08, 0.05],
        volatilities=[0.20, 0.25],
        corr_matrix=[[1.0, 0.4], [0.4, 1.0]],
        horizon_years=10.0 / 252.0,
        alpha=0.99,
    )
    assert float(ref["cvar"]) > float(ref["var"]) > 0.0
    assert sum(ref["component_cvar"]) == pytest.approx(float(ref["cvar"]), rel=1e-12)
