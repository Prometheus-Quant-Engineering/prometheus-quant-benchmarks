"""
Independent Pure-Python Analytical & Semi-Analytical Pricing References.

Zero external numerical dependencies (uses Python stdlib `math` & `cmath` only) so every
formula can be audited line-by-line by third-party quantitative engineers:
- Black-Scholes-Merton (1973) with continuous yield q
- Discrete Geometric Asian Call/Put closed-form lower bound (AM-GM / Jensen bound)
- Reiner-Rubinstein (1991) continuous Down-and-Out / Down-and-In barrier
- Fang-Oosterlee (2008) Fourier-Cosine (COS) Heston & Bates with Albrecher (2007) Little Heston Trap
- Margrabe (1978) 2D Exchange / Spread option + central-difference Greeks
- Stulz (1982) 2D Min/Max (Worst-Of / Best-Of) option via Genz (2004) 16-pt Gauss-Legendre BVN CDF
- Exact closed-form Gaussian Portfolio VaR / CVaR & additive Euler Component CVaR
"""

from __future__ import annotations

import cmath
import math

SQRT1_2 = 0.70710678118654752440
TWO_PI = 2.0 * math.pi

# 16-point Gauss-Legendre nodes & weights on [-1, 1]
_GL16_X_POS = (
    0.0950125098376375,
    0.2816035507792589,
    0.4580167776572274,
    0.6178762444026438,
    0.7554044083550030,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
)
_GL16_W_POS = (
    0.1894506104550686,
    0.1826034150449236,
    0.1691565193950026,
    0.1495959888165768,
    0.1246289712555340,
    0.0951585116824926,
    0.0622535239386477,
    0.0271524594117540,
)
_GL16_X = tuple(-x for x in reversed(_GL16_X_POS)) + _GL16_X_POS
_GL16_W = tuple(reversed(_GL16_W_POS)) + _GL16_W_POS


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x * SQRT1_2)


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(TWO_PI)


def norm_inv_cdf(p: float) -> float:
    """Exact inverse standard normal CDF via bisection on erfc (<1e-13)."""
    lo, hi = -8.0, 8.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ==============================================================================
# 1. BLACK-SCHOLES-MERTON (1973) & DISCRETE GEOMETRIC ASIAN CLOSED FORM
# ==============================================================================


def bsm_price(
    S: float, K: float, T: float, r: float, q: float, sigma: float, is_call: bool = True
) -> float:
    phi = 1.0 if is_call else -1.0
    vs = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vs
    d2 = d1 - vs
    return phi * (S * math.exp(-q * T) * norm_cdf(phi * d1) - K * math.exp(-r * T) * norm_cdf(phi * d2))


def bsm_full(
    S: float, K: float, T: float, r: float, q: float, sigma: float, is_call: bool = True
) -> dict[str, float]:
    phi = 1.0 if is_call else -1.0
    sqrt_T = math.sqrt(T)
    vs = sigma * sqrt_T
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vs
    d2 = d1 - vs
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    pdf_d1 = norm_pdf(d1)

    price = phi * (S * df_q * norm_cdf(phi * d1) - K * df_r * norm_cdf(phi * d2))
    delta = phi * df_q * norm_cdf(phi * d1)
    gamma = (df_q * pdf_d1) / (S * vs)
    vega = S * df_q * pdf_d1 * sqrt_T
    rho = phi * K * T * df_r * norm_cdf(phi * d2)
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega, "rho": rho}


def geometric_asian_discrete_price(
    S: float, K: float, T: float, r: float, q: float, sigma: float, M: int, is_call: bool = True
) -> float:
    """Exact discrete Geometric Asian price (strict analytical lower bound for Arithmetic Asian Call)."""
    phi = 1.0 if is_call else -1.0
    dt = T / float(M)
    mu = (r - q) - 0.5 * sigma * sigma
    vol_sq_g = (sigma * sigma * dt * (M + 1.0) * (2.0 * M + 1.0)) / (6.0 * M * T)
    vol_g = math.sqrt(vol_sq_g)
    mu_g = 0.5 * vol_sq_g + (mu * (M + 1.0)) / (2.0 * M)
    denom = vol_g * math.sqrt(T)
    d1 = (math.log(S / K) + (mu_g + 0.5 * vol_sq_g) * T) / denom
    d2 = d1 - denom
    return math.exp(-r * T) * phi * (math.exp(mu_g * T) * S * norm_cdf(phi * d1) - K * norm_cdf(phi * d2))


# ==============================================================================
# 2. REINER-RUBINSTEIN (1991) CONTINUOUS BARRIER (H < S AND H <= K)
# ==============================================================================


def reiner_rubinstein_down_out_call(
    S: float, K: float, H: float, T: float, r: float, q: float, sigma: float
) -> float:
    if not (H < S and H <= K):
        raise ValueError("This closed-form branch requires H < S and H <= K.")
    lam = (r - q + 0.5 * sigma * sigma) / (sigma * sigma)
    c_van = bsm_price(S, K, T, r, q, sigma, True)
    c_di = ((H / S) ** (2.0 * lam - 2.0)) * bsm_price((H * H) / S, K, T, r, q, sigma, True)
    return c_van - c_di


# ==============================================================================
# 3. FANG-OOSTERLEE (2008) COS HESTON / BATES (ALBRECHER LITTLE HESTON TRAP)
# ==============================================================================


def _heston_bates_log_cf(
    u: float,
    T: float,
    r: float,
    q: float,
    v_0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    lambda_j: float,
    mu_j: float,
    sigma_j: float,
) -> complex:
    if u == 0.0:
        return 0.0j
    iu = complex(0.0, u)
    k_bar = math.expm1(mu_j + 0.5 * sigma_j * sigma_j) if lambda_j > 0.0 else 0.0
    drift_cf = iu * ((r - q - lambda_j * k_bar) * T)

    if xi <= 1e-12:
        kT = kappa * T
        c1 = (-math.expm1(-kT) / kappa) if kT > 1e-10 else (T * (1.0 - 0.5 * kT + kT * kT / 6.0))
        int_v = max(theta * T + (v_0 - theta) * c1, 0.0)
        heston_exp = -0.5 * complex(u * u, u) * int_v
    else:
        xi2 = xi * xi
        a = kappa * theta
        b = kappa - (rho * xi) * iu
        d = cmath.sqrt(b * b + xi2 * complex(u * u, u))
        if d.real < 0.0:
            d = -d
        g = (b - d) / (b + d)
        exp_dT = cmath.exp(-d * T)
        one_minus_g_exp = 1.0 - g * exp_dT
        one_minus_g = 1.0 - g
        C = (a / xi2) * ((b - d) * T - 2.0 * cmath.log(one_minus_g_exp / one_minus_g))
        D = ((b - d) / xi2) * ((1.0 - exp_dT) / one_minus_g_exp)
        heston_exp = C + D * v_0

    jump_exp = (
        (lambda_j * T) * (cmath.exp(iu * mu_j - 0.5 * sigma_j * sigma_j * u * u) - 1.0)
        if lambda_j > 0.0
        else 0.0j
    )
    return drift_cf + heston_exp + jump_exp


def cos_heston_bates(
    S_0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v_0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    is_call: bool = True,
    lambda_j: float = 0.0,
    mu_j: float = 0.0,
    sigma_j: float = 0.0,
) -> float:
    """Fang-Oosterlee (2008) COS semi-analytical European price for Heston & Bates."""
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)

    h1, h4 = 1e-3, 5e-2
    f1 = _heston_bates_log_cf(h1, T, r, q, v_0, kappa, theta, xi, rho, lambda_j, mu_j, sigma_j)
    f2 = _heston_bates_log_cf(2.0 * h1, T, r, q, v_0, kappa, theta, xi, rho, lambda_j, mu_j, sigma_j)
    c1 = (8.0 * f1.imag - f2.imag) / (6.0 * h1)
    c2 = max(abs(-(16.0 * f1.real - f2.real) / (6.0 * h1 * h1)), 1e-8)

    g1 = _heston_bates_log_cf(h4, T, r, q, v_0, kappa, theta, xi, rho, lambda_j, mu_j, sigma_j).real
    g2 = _heston_bates_log_cf(2.0 * h4, T, r, q, v_0, kappa, theta, xi, rho, lambda_j, mu_j, sigma_j).real
    c4 = max(abs(2.0 * (g2 - 4.0 * g1) / (h4**4)), 0.0)

    width = max(12.0 * math.sqrt(c2 + math.sqrt(c4)), 3.0)
    x0 = math.log(S_0 / K)
    a = x0 + c1 - width
    b = x0 + c1 + width
    bma = b - a

    feller_ok = (xi <= 1e-12) or (2.0 * kappa * theta >= xi * xi)
    n_cos = 512 if feller_ok else 2048

    put_val = 0.0
    if b <= 0.0:
        put_val = max(0.0, K * df_r - S_0 * df_q)
    elif a < 0.0:
        pi_over_bma = math.pi / bma
        exp_a = math.exp(a)
        x0_minus_a = x0 - a
        two_K_over_bma = (2.0 * K) / bma
        total = 0.0
        for k in range(n_cos):
            u = k * pi_over_bma
            ua = -u * a
            denom = 1.0 + u * u
            chi_k = (math.cos(ua) - exp_a + u * math.sin(ua)) / denom
            psi_k = (-a) if k == 0 else (math.sin(ua) / u)
            v_k = two_K_over_bma * (psi_k - chi_k)
            log_cf = _heston_bates_log_cf(u, T, r, q, v_0, kappa, theta, xi, rho, lambda_j, mu_j, sigma_j)
            term = cmath.exp(log_cf + complex(0.0, u * x0_minus_a)).real * v_k
            total += (0.5 * term) if k == 0 else term
        put_val = max(0.0, df_r * total)

    return max(0.0, put_val + S_0 * df_q - K * df_r) if is_call else put_val


# ==============================================================================
# 4. MARGRABE (1978) & STULZ (1982) 2D CORRELATED MULTI-ASSET CLOSED FORMS
# ==============================================================================


def bvn_cdf(a: float, b: float, rho: float) -> float:
    """Genz (2004) trigonometric Gauss-Legendre bivariate normal CDF (<1e-9 error)."""
    if abs(rho) < 1e-15:
        return norm_cdf(a) * norm_cdf(b)
    if rho >= 1.0 - 1e-15:
        return norm_cdf(min(a, b))
    if rho <= -1.0 + 1e-15:
        return max(0.0, norm_cdf(a) + norm_cdf(b) - 1.0)
    if abs(rho) <= 0.925:
        asr = math.asin(rho)
        half = 0.5 * asr
        ab = a * b
        a2b2 = a * a + b * b
        s = 0.0
        for xi, wi in zip(_GL16_X, _GL16_W):
            t = half * (xi + 1.0)
            st = math.sin(t)
            ct2 = 1.0 - st * st
            s += wi * math.exp(-(a2b2 - 2.0 * ab * st) / (2.0 * ct2))
        return norm_cdf(a) * norm_cdf(b) + (half / TWO_PI) * s
    if rho < 0.0:
        return norm_cdf(a) - bvn_cdf(a, -b, -rho)
    asr = math.asin(rho)
    half = 0.5 * (0.5 * math.pi - asr)
    mid = 0.5 * (0.5 * math.pi + asr)
    ab = a * b
    a2b2 = a * a + b * b
    s = 0.0
    for xi, wi in zip(_GL16_X, _GL16_W):
        t = mid + half * xi
        st = math.sin(t)
        ct2 = max(math.cos(t) ** 2, 1e-300)
        arg = -(a2b2 - 2.0 * ab * st) / (2.0 * ct2)
        if arg > -700.0:
            s += wi * math.exp(arg)
    return norm_cdf(min(a, b)) - (half / TWO_PI) * s


def margrabe_exchange_price(
    S1: float, S2: float, T: float, q1: float, q2: float, sig1: float, sig2: float, rho: float
) -> float:
    sig_m = math.sqrt(max(sig1 * sig1 + sig2 * sig2 - 2.0 * rho * sig1 * sig2, 0.0))
    if sig_m <= 1e-12:
        return max(S1 * math.exp(-q1 * T) - S2 * math.exp(-q2 * T), 0.0)
    vs = sig_m * math.sqrt(T)
    d1 = (math.log(S1 / S2) + (q2 - q1 + 0.5 * sig_m * sig_m) * T) / vs
    d2 = d1 - vs
    return S1 * math.exp(-q1 * T) * norm_cdf(d1) - S2 * math.exp(-q2 * T) * norm_cdf(d2)


def margrabe_full(
    S1: float, S2: float, T: float, q1: float, q2: float, sig1: float, sig2: float, rho: float
) -> dict[str, float]:
    p0 = margrabe_exchange_price(S1, S2, T, q1, q2, sig1, sig2, rho)
    dS = 1e-2
    d0 = (margrabe_exchange_price(S1 + dS, S2, T, q1, q2, sig1, sig2, rho)
        - margrabe_exchange_price(S1 - dS, S2, T, q1, q2, sig1, sig2, rho)) / (2.0 * dS)
    d1 = (margrabe_exchange_price(S1, S2 + dS, T, q1, q2, sig1, sig2, rho)
        - margrabe_exchange_price(S1, S2 - dS, T, q1, q2, sig1, sig2, rho)) / (2.0 * dS)
    g01 = (margrabe_exchange_price(S1 + dS, S2 + dS, T, q1, q2, sig1, sig2, rho)
         - margrabe_exchange_price(S1 + dS, S2 - dS, T, q1, q2, sig1, sig2, rho)
         - margrabe_exchange_price(S1 - dS, S2 + dS, T, q1, q2, sig1, sig2, rho)
         + margrabe_exchange_price(S1 - dS, S2 - dS, T, q1, q2, sig1, sig2, rho)) / (4.0 * dS * dS)
    return {"price": p0, "delta0": d0, "delta1": d1, "cross_gamma01": g01, "rho": 0.0}


def stulz_2d_price(
    S1: float,
    S2: float,
    K: float,
    T: float,
    r: float,
    q1: float,
    q2: float,
    sig1: float,
    sig2: float,
    rho: float,
    is_min: bool = True,
    is_call: bool = True,
) -> float:
    sig_m = math.sqrt(max(sig1 * sig1 + sig2 * sig2 - 2.0 * rho * sig1 * sig2, 0.0))
    sqrt_T = math.sqrt(T)
    y1 = (math.log(S1 / K) + (r - q1 + 0.5 * sig1 * sig1) * T) / (sig1 * sqrt_T)
    y2 = (math.log(S2 / K) + (r - q2 + 0.5 * sig2 * sig2) * T) / (sig2 * sqrt_T)
    bs1 = S1 * math.exp(-q1 * T) * norm_cdf(y1) - K * math.exp(-r * T) * norm_cdf(y1 - sig1 * sqrt_T)
    bs2 = S2 * math.exp(-q2 * T) * norm_cdf(y2) - K * math.exp(-r * T) * norm_cdf(y2 - sig2 * sqrt_T)

    if sig_m > 1e-12:
        d1 = (math.log(S1 / S2) + (q2 - q1 - 0.5 * sig_m * sig_m) * T) / (sig_m * sqrt_T)
        d2 = (math.log(S2 / S1) + (q1 - q2 - 0.5 * sig_m * sig_m) * T) / (sig_m * sqrt_T)
        rho1 = (sig1 - rho * sig2) / sig_m
        rho2 = (sig2 - rho * sig1) / sig_m
        call_min = (
            S1 * math.exp(-q1 * T) * bvn_cdf(y1, -d1 - sig_m * sqrt_T, -rho1)
            + S2 * math.exp(-q2 * T) * bvn_cdf(y2, -d2 - sig_m * sqrt_T, -rho2)
            - K * math.exp(-r * T) * bvn_cdf(y1 - sig1 * sqrt_T, y2 - sig2 * sqrt_T, rho)
        )
    else:
        call_min = min(bs1, bs2)

    call_val = call_min if is_min else (bs1 + bs2 - call_min)
    if is_call:
        return call_val
    margrabe = margrabe_exchange_price(S1, S2, T, q1, q2, sig1, sig2, rho)
    e_min = S1 * math.exp(-q1 * T) - margrabe
    e_max = S1 * math.exp(-q1 * T) + S2 * math.exp(-q2 * T) - e_min
    return K * math.exp(-r * T) - (e_min if is_min else e_max) + call_val


def stulz_2d_full(
    S1: float,
    S2: float,
    K: float,
    T: float,
    r: float,
    q1: float,
    q2: float,
    sig1: float,
    sig2: float,
    rho: float,
    is_min: bool = True,
    is_call: bool = True,
) -> dict[str, float]:
    p0 = stulz_2d_price(S1, S2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)
    dS1, dS2, dSg1, dSg2 = S1 * 1e-4, S2 * 1e-4, S1 * 1e-3, S2 * 1e-3
    d0 = (stulz_2d_price(S1 + dS1, S2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)
        - stulz_2d_price(S1 - dS1, S2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)) / (2.0 * dS1)
    d1 = (stulz_2d_price(S1, S2 + dS2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)
        - stulz_2d_price(S1, S2 - dS2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)) / (2.0 * dS2)
    g01 = (stulz_2d_price(S1 + dSg1, S2 + dSg2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)
         - stulz_2d_price(S1 + dSg1, S2 - dSg2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)
         - stulz_2d_price(S1 - dSg1, S2 + dSg2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)
         + stulz_2d_price(S1 - dSg1, S2 - dSg2, K, T, r, q1, q2, sig1, sig2, rho, is_min, is_call)) / (4.0 * dSg1 * dSg2)
    return {"price": p0, "delta0": d0, "delta1": d1, "cross_gamma01": g01}


# ==============================================================================
# 5. EXACT ANALYTICAL GAUSSIAN PORTFOLIO VaR / CVaR & EULER DECOMPOSITION
# ==============================================================================


def gaussian_portfolio_risk_exact(
    positions: list[float],
    expected_returns: list[float],
    volatilities: list[float],
    corr_matrix: list[list[float]],
    horizon_years: float,
    alpha: float = 0.99,
) -> dict[str, object]:
    """Exact closed-form VaR, CVaR, Volatility, and Euler Component CVaR for Gaussian returns."""
    d = len(positions)
    sqrt_T = math.sqrt(horizon_years)
    mu_p = sum(positions[i] * expected_returns[i] * horizon_years for i in range(d))
    a = [positions[i] * volatilities[i] * sqrt_T for i in range(d)]
    sigma_a = [sum(corr_matrix[i][j] * a[j] for j in range(d)) for i in range(d)]
    sig_p = math.sqrt(max(sum(a[i] * sigma_a[i] for i in range(d)), 0.0))
    z = norm_inv_cdf(alpha)
    k_cvar = norm_pdf(z) / (1.0 - alpha)
    var_val = -mu_p + sig_p * z
    cvar_val = -mu_p + sig_p * k_cvar
    comp_cvar = [
        -positions[i] * expected_returns[i] * horizon_years + (a[i] * sigma_a[i] / sig_p) * k_cvar
        for i in range(d)
    ]
    return {
        "expected_pnl": mu_p,
        "portfolio_volatility": sig_p,
        "var": var_val,
        "cvar": cvar_val,
        "component_cvar": comp_cvar,
    }
