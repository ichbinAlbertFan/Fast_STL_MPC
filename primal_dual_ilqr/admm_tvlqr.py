from __future__ import annotations
from dataclasses import dataclass
import jax
import jax.numpy as jnp
from jax import jit, lax, scipy, vmap
from jax.tree_util import register_pytree_node_class
from typing import NamedTuple
import math
from functools import partial
import time
# -----------------------------
# Cache container (PyTree-friendly)
# -----------------------------
class ACPScanCache(NamedTuple):
    Ar:  jnp.ndarray   # (2L, T, n, n)
    Al:  jnp.ndarray
    ArC: jnp.ndarray
    AlP: jnp.ndarray
    Cn:  jnp.ndarray
    Pn:  jnp.ndarray

@register_pytree_node_class
@dataclass(frozen=True)
class ADMMConfig:
    rho_update_frequency: int = 25
    max_iterations: int = 400
    eps_abs: float = 1e-2
    eps_rel: float = 1e-2
    condense_block_size: int = 1
    rho_max: int = 1e5
    initial_rho: float = 1.0
    infeasibility_check_frequency: int = 50
    infeasibility_check_warmup: int = 25
    eps_infeas: float = 1e-4

    def tree_flatten(self):
        children = (
            self.rho_update_frequency,
            self.max_iterations,
            self.eps_abs,
            self.eps_rel,
            self.condense_block_size,
            self.rho_max,
            self.initial_rho,
            self.infeasibility_check_frequency,
            self.infeasibility_check_warmup,
            self.eps_infeas,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

@register_pytree_node_class
@dataclass
class ADMMWarmStart:
    w: jnp.ndarray          # (T+1, m)
    y: jnp.ndarray          # (T+1, m)
    rho: jnp.ndarray  

    def tree_flatten(self):
        children = (self.w, self.y, self.rho)
        return children, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


class FarkasCertificate(NamedTuple):
    ray: jnp.ndarray
    certified: jnp.ndarray
    ray_norm_inf: jnp.ndarray
    adjoint_residual_inf: jnp.ndarray
    adjoint_tolerance: jnp.ndarray
    shifted_support: jnp.ndarray
    corrected_support: jnp.ndarray
    support_tolerance: jnp.ndarray
    roundoff_bound: jnp.ndarray
    bound_domain_violation: jnp.ndarray
    control_minimum: jnp.ndarray
    control_domain_valid: jnp.ndarray
    finite: jnp.ndarray


@register_pytree_node_class
@dataclass(frozen=True)
class ADMMSolveFactors:
    Q: jnp.ndarray
    q: jnp.ndarray
    R: jnp.ndarray
    r: jnp.ndarray
    M: jnp.ndarray
    A: jnp.ndarray
    B: jnp.ndarray
    c: jnp.ndarray
    C: jnp.ndarray
    D: jnp.ndarray
    rho: jnp.ndarray
    tilde_Q: jnp.ndarray
    tilde_R: jnp.ndarray
    tilde_M: jnp.ndarray
    cache: ACPScanCache
    BRinv: jnp.ndarray
    MRinv: jnp.ndarray
    P: jnp.ndarray
    K: jnp.ndarray

    def tree_flatten(self):
        children = (
            self.Q, self.q, self.R, self.r, self.M,
            self.A, self.B, self.c, self.C, self.D, self.rho,
            self.tilde_Q, self.tilde_R, self.tilde_M,
            self.cache, self.BRinv, self.MRinv, self.P, self.K,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@register_pytree_node_class
@dataclass(frozen=True)
class MetricFactor:
    """Rho-fixed LQR/PAS factors built from an explicit trajectory metric.

    Unlike ``ADMMSolveFactors``, this container deliberately has no inequality
    operator.  MAPS-RSS shares it across nodes whose active ``C`` and ``D``
    rows differ but are dominated by the same metric blocks.
    """

    Q: jnp.ndarray
    q: jnp.ndarray
    R: jnp.ndarray
    r: jnp.ndarray
    M: jnp.ndarray
    A: jnp.ndarray
    B: jnp.ndarray
    c: jnp.ndarray
    Exx: jnp.ndarray
    Euu: jnp.ndarray
    Exu: jnp.ndarray
    rho: jnp.ndarray
    tilde_Q: jnp.ndarray
    tilde_R: jnp.ndarray
    tilde_M: jnp.ndarray
    cache: ACPScanCache
    BRinv: jnp.ndarray
    MRinv: jnp.ndarray
    P: jnp.ndarray
    K: jnp.ndarray
    control_cholesky: jnp.ndarray
    jitter: jnp.ndarray

    def tree_flatten(self):
        children = (
            self.Q, self.q, self.R, self.r, self.M,
            self.A, self.B, self.c,
            self.Exx, self.Euu, self.Exu, self.rho,
            self.tilde_Q, self.tilde_R, self.tilde_M,
            self.cache, self.BRinv, self.MRinv, self.P, self.K,
            self.control_cholesky, self.jitter,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

# -----------------------------
# Helpers (static-shape masking)
# -----------------------------
def _shift_down(x, step):
    pad = jnp.zeros((step,) + x.shape[1:], dtype=x.dtype)
    return jnp.concatenate([pad, x[:-step]], axis=0)

def _mask_upsweep(T, step):
    t = jnp.arange(T)
    period = 2 * step
    return (t % period) == (period - 1)

def _mask_downsweep(T, step):
    t = jnp.arange(T)
    period = 2 * step
    return (t >= (3 * step - 1)) & ((t % period) == (step - 1))

def _masked_write_level(cache, level, vals, mask):
    # cache[level, t] = vals[t] if mask[t] else 0
    m = mask.astype(vals.dtype)[:, None, None]
    return cache.at[level].set(vals * m)

def _combine_acp_all(next_block, prev_block, n):
    """
    next_block, prev_block: (T, 3n, n)
    Returns:
      combined: (T, 3n, n)
      Ar, Al, ArC, AlP, C_new, P_new: (T, n, n)
    """
    dtype = prev_block.dtype
    I = jnp.eye(n, dtype=dtype)[None, :, :]  # (1,n,n) for broadcasting

    A_l = prev_block[:, 0:n, :]
    C_l = prev_block[:, n:2*n, :]
    P_l = prev_block[:, 2*n:3*n, :]

    A_r = next_block[:, 0:n, :]
    C_r = next_block[:, n:2*n, :]
    P_r = next_block[:, 2*n:3*n, :]

    # inv1 = jnp.linalg.inv(I + C_l @ P_r)
    # inv2 = jnp.linalg.inv(I + P_r @ C_l)

    # Ar = A_r @ inv1
    # Al = jnp.swapaxes(A_l, -1, -2) @ inv2
    M1 = I + C_l @ P_r              # (T,n,n)
    M2 = I + P_r @ C_l              # (T,n,n)
    Ar = jnp.swapaxes(jnp.linalg.solve(jnp.swapaxes(M1, -1, -2),
                                  jnp.swapaxes(A_r, -1, -2)), -1, -2)

    # Al = A_l^T @ inv(M2) -> Al^T = solve(M2^T, A_l)
    Al = jnp.swapaxes(jnp.linalg.solve(jnp.swapaxes(M2, -1, -2), A_l), -1, -2)

    ArC = Ar @ C_l
    AlP = Al @ P_r

    A_new = Ar @ A_l
    C_new = ArC @ jnp.swapaxes(A_r, -1, -2) + C_r
    P_new = AlP @ A_l + P_l

    combined = jnp.concatenate([A_new, C_new, P_new], axis=1)
    return combined, Ar, Al, ArC, AlP, C_new, P_new


# -----------------------------
# JAX: cache-producing scan over (A,C,P)
# -----------------------------
@partial(jax.jit, static_argnums=(1, 2, 3))
def associative_scan_cache_acp_jax(elems_acp, T: int, n: int, reverse: bool = False):
    dtype = elems_acp.dtype
    L = int(math.ceil(math.log2(max(T, 1))))

    Ar  = jnp.zeros((2 * L, T, n, n), dtype=dtype)
    Al  = jnp.zeros((2 * L, T, n, n), dtype=dtype)
    ArC = jnp.zeros((2 * L, T, n, n), dtype=dtype)
    AlP = jnp.zeros((2 * L, T, n, n), dtype=dtype)
    Cn  = jnp.zeros((2 * L, T, n, n), dtype=dtype)
    Pn  = jnp.zeros((2 * L, T, n, n), dtype=dtype)

    x = elems_acp[::-1] if reverse else elems_acp
    out = x

    # Upsweep
    step = 1
    level = 0
    while step < T and level < L:
        mask = _mask_upsweep(T, step)
        next_block = _shift_down(out, step)
        prev_block = out

        combined, aR, aL, aRC, aLP, cN, pN = _combine_acp_all(next_block, prev_block, n)

        m = mask[:, None, None]
        out = jnp.where(m, combined, out)

        Ar  = _masked_write_level(Ar,  level, aR,  mask)
        Al  = _masked_write_level(Al,  level, aL,  mask)
        ArC = _masked_write_level(ArC, level, aRC, mask)
        AlP = _masked_write_level(AlP, level, aLP, mask)
        Cn  = _masked_write_level(Cn,  level, cN,  mask)
        Pn  = _masked_write_level(Pn,  level, pN,  mask)

        step *= 2
        level += 1

    # Downsweep-style fill
    step //= 4
    level2 = 0
    while step >= 1 and level2 < L:
        mask = _mask_downsweep(T, step)
        next_block = _shift_down(out, step)
        prev_block = out

        combined, aR, aL, aRC, aLP, cN, pN = _combine_acp_all(next_block, prev_block, n)

        m = mask[:, None, None]
        out = jnp.where(m, combined, out)

        lvl = L + level2
        Ar  = _masked_write_level(Ar,  lvl, aR,  mask)
        Al  = _masked_write_level(Al,  lvl, aL,  mask)
        ArC = _masked_write_level(ArC, lvl, aRC, mask)
        AlP = _masked_write_level(AlP, lvl, aLP, mask)
        Cn  = _masked_write_level(Cn,  lvl, cN,  mask)
        Pn  = _masked_write_level(Pn,  lvl, pN,  mask)

        step //= 2
        level2 += 1

    if reverse:
        out = out[::-1]

    return out, ACPScanCache(Ar=Ar, Al=Al, ArC=ArC, AlP=AlP, Cn=Cn, Pn=Pn)


# -----------------------------
# JAX: propagate (c,p) using caches (no inverses)
# -----------------------------
@partial(jax.jit, static_argnums=(2, 4))
def associative_scan_use_cache_cp_jax(c, p, T: int, cache: ACPScanCache, reverse: bool = False):
    Ar, Al, ArC, AlP = cache.Ar, cache.Al, cache.ArC, cache.AlP
    L = Ar.shape[0] // 2

    c_out = c[::-1] if reverse else c
    p_out = p[::-1] if reverse else p

    # Upsweep
    step = 1
    level = 0
    while step < T and level < L:
        mask = _mask_upsweep(T, step)
        m = mask.astype(c_out.dtype)[:, None]

        c_l = c_out
        p_l = p_out
        c_r = _shift_down(c_out, step)
        p_r = _shift_down(p_out, step)

        c_new = (Ar[level]  @ c_l[..., None]).squeeze(-1) - (ArC[level] @ p_r[..., None]).squeeze(-1) + c_r
        p_new = (Al[level]  @ p_r[..., None]).squeeze(-1) + (AlP[level] @ c_l[..., None]).squeeze(-1) + p_l

        c_out = c_out + m * (c_new - c_out)
        p_out = p_out + m * (p_new - p_out)

        step *= 2
        level += 1

    # Downsweep
    step //= 4
    level2 = 0
    while step >= 1 and level2 < L:
        mask = _mask_downsweep(T, step)
        m = mask.astype(c_out.dtype)[:, None]
        lvl = L + level2

        c_l = c_out
        p_l = p_out
        c_r = _shift_down(c_out, step)
        p_r = _shift_down(p_out, step)

        c_new = (Ar[lvl]  @ c_l[..., None]).squeeze(-1) - (ArC[lvl] @ p_r[..., None]).squeeze(-1) + c_r
        p_new = (Al[lvl]  @ p_r[..., None]).squeeze(-1) + (AlP[lvl] @ c_l[..., None]).squeeze(-1) + p_l

        c_out = c_out + m * (c_new - c_out)
        p_out = p_out + m * (p_new - p_out)

        step //= 2
        level2 += 1

    if reverse:
        c_out = c_out[::-1]
        p_out = p_out[::-1]

    return c_out, p_out

@jit
def dual_lqr(X, P, p):
    """Dual LQR solve.

    Args:
      P: [T+1, n, n]   numpy array.
      p: [T+1, n]      numpy array.
      X: [T+1, n]      numpy array.

    Returns:
      V: [T+1, n] numpy array.
    """
    Tp1 = X.shape[0]
    return vmap(lambda t: P[t] @ X[t] + p[t])(jnp.arange(Tp1))

@jit
def rollout_gpu(K, k, x0, A, B, c):
    """Rolls-out time-varying linear policy u[t] = K[t] x[t] + k[t]."""
    T, _, n = K.shape

    def fn(prev, next):
        F = prev[:-1]
        f = prev[-1]
        G = next[:-1]
        g = next[-1]
        return jnp.concatenate([G @ F, (g + G @ f).reshape([1, n])])

    get_elem = lambda t: jnp.concatenate(
        [A[t] + B[t] @ K[t], (c[t] + B[t] @ k[t]).reshape([1, n])]
    )
    elems = vmap(get_elem)(jnp.arange(T))
    comp = lax.associative_scan(lambda l, r: vmap(fn)(l, r), elems)
    X = jnp.concatenate(
        [
            x0.reshape(1, n),
            vmap(lambda t: comp[t, :-1, :] @ x0 + comp[t, -1, :])(jnp.arange(T)),
        ]
    )

    U = vmap(lambda t: K[t] @ X[t] + k[t])(jnp.arange(T))

    return X, U

def admm_augment_xu(Q, q, R, r, M, C, D, w_bar, y_bar, rho):
    s_bar = w_bar - y_bar   
    # CtC: (T, nx, nx)
    CtC = jnp.einsum('tmi,tmj->tij', C, C)
    # DtD: (T, nu, nu)
    DtD = jnp.einsum('tmi,tmj->tij', D, D)
    # CtD: (T, nx, nu)
    CtD = jnp.einsum('tmi,tmj->tij', C, D)

    # C^T sbar: (T, nx)
    Ct_s = jnp.einsum('tmi,tm->ti', C, s_bar)
    # D^T sbar: (T, nu)
    Dt_s = jnp.einsum('tmi,tm->ti', D, s_bar)

    tilde_Q = Q + rho * CtC
    tilde_q = q - rho * Ct_s

    tilde_R = R + rho * DtD
    tilde_r = r - rho * Dt_s

    tilde_M = M + rho * CtD

    return tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M

# def admm_residuals(z, w, w_prev, y, rho, eps_abs=1e-2, eps_rel=1e-2):
#     """
#     z, w, w_prev, y: (T+1, m)
#     Returns scalar norms and (optional) thresholds.
#     """
#     r = z - w                          # primal residual
#     s = rho * (w - w_prev)             # dual residual (A=I)

#     # Norms over all time/constraints
#     r_norm = jnp.linalg.norm(r.reshape(-1), ord=2)
#     s_norm = jnp.linalg.norm(s.reshape(-1), ord=2)

#     # Stopping thresholds (Boyd et al., scaled form)
#     n = r.size
#     z_norm = jnp.linalg.norm(z.reshape(-1), ord=2)
#     w_norm = jnp.linalg.norm(w.reshape(-1), ord=2)
#     y_norm = jnp.linalg.norm(y.reshape(-1), ord=2)

#     eps_pri = jnp.sqrt(n) * eps_abs + eps_rel * z_norm
#     eps_dual = jnp.sqrt(n) * eps_abs + eps_rel * (rho * y_norm)

#     return r_norm, s_norm, eps_pri, eps_dual

def admm_residuals(z, w, w_prev, y, rho, eps_abs=1e-2, eps_rel=1e-2):
    """
    z, w, w_prev, y: (T+1, m)
    Returns infinity-norm residuals and thresholds.
    """
    # Residuals
    r = z - w                  # primal residual
    s = rho * (w - w_prev)     # dual residual (A = I)

    # Infinity norms over all time/constraints
    r_norm = jnp.linalg.norm(r.reshape(-1), ord=jnp.inf)
    s_norm = jnp.linalg.norm(s.reshape(-1), ord=jnp.inf)

    # Infinity norms of variables
    z_norm = jnp.linalg.norm(z.reshape(-1), ord=jnp.inf)
    w_norm = jnp.linalg.norm(w.reshape(-1), ord=jnp.inf)
    y_norm = jnp.linalg.norm(y.reshape(-1), ord=jnp.inf)

    # Stopping thresholds (∞-norm version)
    eps_pri = eps_abs + eps_rel * jnp.maximum(z_norm, w_norm)
    eps_dual = eps_abs + eps_rel * (rho * y_norm)

    return r_norm, s_norm, eps_pri, eps_dual


def _constraint_control_adjoint(A, B, C, D, cert):
    """Apply H^T for the dynamics-condensed constraint operator H."""
    lambda_T = jnp.einsum("mi,m->i", C[-1], cert[-1])

    def step(lambda_next, elems):
        At, Bt, Ct, Dt, cert_t = elems
        grad_u = jnp.einsum("mi,m->i", Dt, cert_t) + Bt.T @ lambda_next
        lambda_t = jnp.einsum("mi,m->i", Ct, cert_t) + At.T @ lambda_next
        return lambda_t, grad_u

    _, grad_u = lax.scan(
        step,
        lambda_T,
        (A, B, C[:-1], D[:-1], cert[:-1]),
        reverse=True,
    )
    return grad_u


def _constraint_control_adjoint_inf_norm(A, B, C, D, cert):
    return jnp.max(jnp.abs(_constraint_control_adjoint(A, B, C, D, cert)))


def zero_control_constraint_offset(A, C, c):
    """Predicate values generated by the initial state and affine dynamics alone."""

    def step(x, elems):
        At, ct = elems
        x_next = At @ x + ct
        return x_next, x_next

    _, x_tail = lax.scan(step, c[0], (A, c[1:]))
    x_affine = jnp.concatenate((c[0][None], x_tail), axis=0)
    return jnp.einsum("tmi,ti->tm", C, x_affine)


def verify_box_farkas_ray(
    A,
    B,
    C,
    D,
    c,
    lb_w,
    ub_w,
    ray,
    *,
    atol,
    rtol,
    control_lower=None,
    control_upper=None,
) -> FarkasCertificate:
    """Validate a normalized infeasibility ray by bounded-domain separation.

    The underlying feasibility system is obtained after eliminating affine
    dynamics: ``lb <= H u + d <= ub``.  Infinite bounds are allowed, but their
    corresponding ray signs are checked exactly.  A nonzero ``H.T @ ray`` is
    accepted only when explicit finite control bounds make its worst-case
    contribution smaller than the negative separation margin.  Without such
    bounds, the condensed control operator must be structurally zero.
    """
    dtype = ray.dtype
    ray_norm = jnp.linalg.norm(ray.reshape(-1), ord=jnp.inf)
    normalized = ray / jnp.maximum(ray_norm, jnp.finfo(dtype).tiny)
    pos = jnp.maximum(normalized, 0.0)
    neg = jnp.minimum(normalized, 0.0)

    ub_finite = jnp.isfinite(ub_w)
    lb_finite = jnp.isfinite(lb_w)
    free_upper_violation = jnp.max(jnp.where(ub_finite, 0.0, pos))
    free_lower_violation = jnp.max(jnp.where(lb_finite, 0.0, -neg))
    bound_violation = jnp.maximum(free_upper_violation, free_lower_violation)

    affine_offset = zero_control_constraint_offset(A, C, c)
    affine_scale = zero_control_constraint_offset(
        jnp.abs(A),
        jnp.abs(C),
        jnp.abs(c),
    )
    upper_terms = jnp.where(
        ub_finite,
        (ub_w - affine_offset) * pos,
        0.0,
    )
    lower_terms = jnp.where(
        lb_finite,
        (lb_w - affine_offset) * neg,
        0.0,
    )
    support = jnp.sum(upper_terms) + jnp.sum(lower_terms)
    control_adjoint = _constraint_control_adjoint(
        A,
        B,
        C,
        D,
        normalized,
    )
    adjoint = jnp.max(jnp.abs(control_adjoint))
    adjoint_scale = _constraint_control_adjoint_inf_norm(
        jnp.abs(A),
        jnp.abs(B),
        jnp.abs(C),
        jnp.abs(D),
        jnp.abs(normalized),
    )
    control_adjoint_scale = _constraint_control_adjoint(
        jnp.abs(A),
        jnp.abs(B),
        jnp.abs(C),
        jnp.abs(D),
        jnp.abs(normalized),
    )
    adjoint_tolerance = (
        jnp.asarray(atol, dtype=dtype)
        + jnp.asarray(rtol, dtype=dtype) * jnp.maximum(1.0, adjoint_scale)
    )

    if (control_lower is None) != (control_upper is None):
        raise ValueError("control_lower and control_upper must be provided together")
    if control_lower is None:
        structurally_zero = jnp.all(B == 0.0) & jnp.all(D == 0.0)
        control_minimum = jnp.asarray(0.0, dtype=dtype)
        control_domain_valid = structurally_zero
        control_scale = jnp.asarray(0.0, dtype=dtype)
    else:
        expected_control_shape = (A.shape[0], B.shape[-1])
        if control_lower.shape != expected_control_shape:
            raise ValueError(
                f"control_lower must have shape {expected_control_shape}"
            )
        if control_upper.shape != expected_control_shape:
            raise ValueError(
                f"control_upper must have shape {expected_control_shape}"
            )
        control_terms = jnp.where(
            control_adjoint >= 0.0,
            control_adjoint * control_lower,
            control_adjoint * control_upper,
        )
        control_minimum = jnp.sum(control_terms)
        control_scale = jnp.sum(jnp.abs(control_terms))
        control_domain_valid = (
            jnp.all(jnp.isfinite(control_lower))
            & jnp.all(jnp.isfinite(control_upper))
            & jnp.all(control_lower <= control_upper)
        )

    corrected_support = support - control_minimum
    support_scale = jnp.maximum(
        1.0,
        jnp.sum(jnp.abs(upper_terms))
        + jnp.sum(jnp.abs(lower_terms))
        + control_scale,
    )
    support_tolerance = (
        jnp.asarray(atol, dtype=dtype)
        + jnp.asarray(rtol, dtype=dtype) * support_scale
    )

    operation_count = float(
        8
        * (A.shape[0] + 1)
        * (A.shape[-1] + B.shape[-1] + C.shape[1] + 1)
    )
    unit_roundoff = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    gamma_numerator = operation_count * unit_roundoff
    roundoff_valid = gamma_numerator < 0.25
    gamma = gamma_numerator / jnp.maximum(1.0 - gamma_numerator, 0.5)
    inflation = 4.0 * gamma

    affine_error = inflation * affine_scale
    ray_abs = pos - neg
    support_arithmetic_error = inflation * support_scale
    support_offset_error = jnp.sum(ray_abs * affine_error)
    if control_lower is None:
        control_residual_error = jnp.asarray(0.0, dtype=dtype)
    else:
        control_abs_bound = jnp.maximum(
            jnp.abs(control_lower),
            jnp.abs(control_upper),
        )
        adjoint_error = inflation * control_adjoint_scale
        control_residual_error = (
            jnp.sum(adjoint_error * control_abs_bound)
            + inflation * control_scale
        )
    roundoff_bound = jnp.nextafter(
        support_arithmetic_error
        + support_offset_error
        + control_residual_error,
        jnp.asarray(jnp.inf, dtype=dtype),
    )

    matrix_finite = (
        jnp.all(jnp.isfinite(A))
        & jnp.all(jnp.isfinite(B))
        & jnp.all(jnp.isfinite(C))
        & jnp.all(jnp.isfinite(D))
        & jnp.all(jnp.isfinite(c))
    )
    bounds_valid = (
        jnp.all(~jnp.isnan(lb_w))
        & jnp.all(~jnp.isnan(ub_w))
        & jnp.all(lb_w <= ub_w)
        & jnp.all(lb_w != jnp.inf)
        & jnp.all(ub_w != -jnp.inf)
    )
    precision_valid = jnp.asarray(jnp.finfo(dtype).bits >= 64)
    finite = (
        matrix_finite
        & bounds_valid
        & jnp.all(jnp.isfinite(ray))
        & precision_valid
        & roundoff_valid
        & jnp.isfinite(roundoff_bound)
    )
    nonzero = ray_norm > jnp.finfo(dtype).tiny
    certified = (
        finite
        & nonzero
        & control_domain_valid
        & (bound_violation == 0.0)
        & (corrected_support < -(support_tolerance + roundoff_bound))
    )
    return FarkasCertificate(
        ray=normalized,
        certified=certified,
        ray_norm_inf=ray_norm,
        adjoint_residual_inf=adjoint,
        adjoint_tolerance=adjoint_tolerance,
        shifted_support=support,
        corrected_support=corrected_support,
        support_tolerance=support_tolerance,
        roundoff_bound=roundoff_bound,
        bound_domain_violation=bound_violation,
        control_minimum=control_minimum,
        control_domain_valid=control_domain_valid,
        finite=finite,
    )


def _check_primal_infeasibility_certificate(
    A,
    B,
    C,
    D,
    c,
    lb_w,
    ub_w,
    delta_mu,
    eps_infeas,
):
    """Validate a numerical Farkas ray for the condensed affine constraints."""
    certificate = verify_box_farkas_ray(
        A,
        B,
        C,
        D,
        c,
        lb_w,
        ub_w,
        delta_mu,
        atol=eps_infeas,
        rtol=eps_infeas,
    )
    return (
        certificate.certified,
        certificate.ray_norm_inf,
        certificate.adjoint_residual_inf,
        certificate.shifted_support,
        certificate.bound_domain_violation,
    )


def _should_run_infeasibility_check(cfg: ADMMConfig, iteration: jnp.ndarray) -> jnp.ndarray:
    freq = jnp.asarray(cfg.infeasibility_check_frequency, dtype=iteration.dtype)
    warmup = jnp.asarray(cfg.infeasibility_check_warmup, dtype=iteration.dtype)
    return jnp.logical_and(
        freq > 0,
        jnp.logical_and(
            iteration >= warmup,
            jnp.equal(jnp.mod(iteration - warmup, freq), 0),
        ),
    )


def adaptive_rho_update(rp_norm, rd_norm, rho,
                        clip_min=0.2, clip_max=5,
                        rho_min=1e-4, rho_max=1e5,
                        eps=1e-12):
    """
    Adaptive rho update using residual ratio directly as scaling,
    clipped to a bounded range.
    """

    # Residual ratio as scaling factor
    # scale = rp_norm / (rd_norm + eps)

    # # Clip scaling factor
    # scale = jnp.clip(scale, clip_min, clip_max)

    # # Update rho with hard bounds
    # rho_new = jnp.clip(rho * scale, rho_min, rho_max)


    rd_eff = jnp.maximum(rd_norm, 1e-10)
    # scale = jnp.sqrt(rp_norm / rd_eff)
    scale = jnp.sqrt(rp_norm / rd_eff)
    # scale = (rp_norm / rd_eff) ** 0.5
    scale = jnp.clip(scale, 0.5, 2.0)
    rho_new = jnp.clip(rho * scale, rho_min, rho_max)
    updated = rho_new != rho
    return rho_new, updated
    
    
# def adaptive_rho_update(rp, rd, rho,
#                         mu=10.0, tau=5.0,
#                         rho_min=1e-3, rho_max=1e5):
#     inc = rp > mu * rd
#     dec = rd > mu * rp
#     rho_new = jnp.where(inc, rho * tau, rho)
#     rho_new = jnp.where(dec, rho / tau, rho_new)
#     rho_new = jnp.clip(rho_new, rho_min, rho_max)
#     updated = rho_new != rho
#     return rho_new, updated


def rho_update_y(rp_norm, rd_norm, rho, y, rho_max):
    rho_new, updated = adaptive_rho_update(rp_norm, rd_norm, rho, rho_max=rho_max)
    y_new = lax.cond(
        updated,
        lambda _: (rho / rho_new) * y,
        lambda _: y,
        operand=None
    )
    return rho_new, y_new, updated

def generate_leaf(tilde_Q, tilde_R, tilde_M, A, B, reg=1e-8):
    T = tilde_Q.shape[0] - 1
    n = tilde_Q.shape[1]
    nu = tilde_R.shape[-1]
    # def chol_inv(t):
    #     Rt = 0.5 * (tilde_R[t] + tilde_R[t].T)
    #     Rt = Rt + 1e-8 * jnp.eye(Rt.shape[0], dtype=Rt.dtype)
    #     I = jnp.eye(tilde_R[t].shape[0])
    #     Rinv = jnp.linalg.solve(Rt, I)
    #     return Rinv
    #     # f = scipy.linalg.cho_factor(tilde_R[t])
    #     # m = tilde_R[t].shape[0]
    #     # return scipy.linalg.cho_solve(f, jnp.eye(m))

    # Rinv = vmap(chol_inv)(jnp.arange(T))
    # BRinv = vmap(lambda t: B[t] @ Rinv[t])(jnp.arange(T))
    # MRinv = vmap(lambda t: tilde_M[t] @ Rinv[t])(jnp.arange(T))

    def make_R(t):
        Rt = 0.5 * (tilde_R[t] + tilde_R[t].T)
        Rt = Rt + reg * jnp.eye(nu, dtype=Rt.dtype)
        return Rt

    def solve_right(Rt, X):
        return jnp.linalg.solve(Rt.T, X.T).T

    def one(t):
        Rt = make_R(t)

        # BRinv[t] = B[t] @ inv(Rt)
        BR = solve_right(Rt, B[t])            # (n, nu)

        # MRinv[t] = tilde_M[t] @ inv(Rt)
        MR = solve_right(Rt, tilde_M[t])      # (n, nu)

        return BR, MR

    BRinv, MRinv = vmap(one)(jnp.arange(T))

    elems = jnp.concatenate(
        [
            # The A matrices.
            jnp.concatenate(
                [
                    A - vmap(lambda t: BRinv[t] @ tilde_M[t].T)(jnp.arange(T)),
                    jnp.zeros((1, n, n), dtype=A.dtype),
                ]
            ),
            # The C matrices.
            jnp.concatenate(
                [
                    vmap(lambda t: BRinv[t] @ B[t].T)(jnp.arange(T)),
                    jnp.zeros((1, n, n), dtype=A.dtype),
                ]
            ),
            # The P matrices (J, in the notation of https://ieeexplore.ieee.org/document/9697418).
            tilde_Q
            - jnp.concatenate(
                [
                    vmap(lambda t: MRinv[t] @ tilde_M[t].T)(jnp.arange(T)),
                    jnp.zeros((1, n, n), dtype=A.dtype),
                ]
            ),
        ],
        axis=1,
    )

    return elems, BRinv, MRinv

def generate_leaf_bp(c, BRinv, MRinv, tilde_r, tilde_q, T, n):
    # c: (T, n)   where this is c[1:] in your caller
    # tilde_q: (T+1, n)
    # tilde_r: (T+1, nu) but only first T matter here

    c_stage = c - vmap(lambda t: BRinv[t] @ tilde_r[t])(jnp.arange(T))  # (T, n)
    c0 = jnp.concatenate([c_stage, jnp.zeros((1, n), dtype=c.dtype)], axis=0)  # (T+1, n)

    p_stage = vmap(lambda t: MRinv[t] @ tilde_r[t])(jnp.arange(T))  # (T, n)
    p0 = tilde_q - jnp.concatenate([p_stage, jnp.zeros((1, n), dtype=tilde_q.dtype)], axis=0)  # (T+1, n)

    return c0, p0

def get_k(tilde_R, tilde_r, B, P, p, b):
    T = B.shape[0]
    def one(t):
        BtP = B[t].T @ P[t + 1]
        G = tilde_R[t] + BtP @ B[t]
        h = B[t].T @ p[t + 1] + BtP @ b[t] + tilde_r[t]
        return scipy.linalg.solve(G, -h)
    return vmap(one)(jnp.arange(T))

def get_K(tilde_R, tilde_M, A, B, P):
    T = B.shape[0]  # NOT tilde_R.shape[0]
    def one(t):
        BtP = B[t].T @ P[t + 1]
        H  = BtP @ A[t] + tilde_M[t].T
        G  = tilde_R[t] + BtP @ B[t]
        return scipy.linalg.solve(G, -H)
    return vmap(one)(jnp.arange(T))


def _solve_from_cholesky(cholesky, rhs):
    intermediate = scipy.linalg.solve_triangular(cholesky, rhs, lower=True)
    return scipy.linalg.solve_triangular(
        cholesky.T, intermediate, lower=False
    )


def get_k_from_cholesky(control_cholesky, tilde_r, B, P, p, b):
    """Compute the affine policy with a cached control Schur Cholesky."""
    T = B.shape[0]

    def one(t):
        BtP = B[t].T @ P[t + 1]
        h = B[t].T @ p[t + 1] + BtP @ b[t] + tilde_r[t]
        return _solve_from_cholesky(control_cholesky[t], -h)

    return vmap(one)(jnp.arange(T))


def get_K_from_cholesky(control_cholesky, tilde_M, A, B, P):
    """Compute feedback gains with a cached control Schur Cholesky."""
    T = B.shape[0]

    def one(t):
        BtP = B[t].T @ P[t + 1]
        H = BtP @ A[t] + tilde_M[t].T
        return _solve_from_cholesky(control_cholesky[t], -H)

    return vmap(one)(jnp.arange(T))

def _pad_admm_inputs(Q, R, r, M):
    nx = Q.shape[-1]
    nu = R.shape[-1]
    R_pad = jnp.concatenate([R, jnp.zeros((1, nu, nu), dtype=R.dtype)], axis=0)
    r_pad = jnp.concatenate([r, jnp.zeros((1, nu), dtype=r.dtype)], axis=0)
    M_pad = jnp.concatenate([M, jnp.zeros((1, nx, nu), dtype=M.dtype)], axis=0)
    return R_pad, r_pad, M_pad

def _admm_linear_terms(q, r, C, D, w_bar, y_bar, rho):
    s_bar = w_bar - y_bar
    Ct_s = jnp.einsum('tmi,tm->ti', C, s_bar)
    Dt_s = jnp.einsum('tmi,tm->ti', D, s_bar)
    tilde_q = q - rho * Ct_s
    tilde_r = r - rho * Dt_s
    return tilde_q, tilde_r

def precompute_factors(Q, q, R, r, M, A, B, c, C, D, rho):
    """Precompute rho-fixed factors shared across many bound projections."""
    n = Q.shape[1]
    T = A.shape[0]
    R_pad, r_pad, M_pad = _pad_admm_inputs(Q, R, r, M)

    CtC = jnp.einsum('tmi,tmj->tij', C, C)
    DtD = jnp.einsum('tmi,tmj->tij', D, D)
    CtD = jnp.einsum('tmi,tmj->tij', C, D)

    tilde_Q = Q + rho * CtC
    tilde_R = R_pad + rho * DtD
    tilde_M = M_pad + rho * CtD

    elems_acp, BRinv, MRinv = generate_leaf(tilde_Q, tilde_R, tilde_M, A, B)
    out_acp, cache = associative_scan_cache_acp_jax(elems_acp, T + 1, n, reverse=True)
    P = out_acp[:, -n:, :]
    K = get_K(tilde_R, tilde_M, A, B, P)

    return ADMMSolveFactors(
        Q=Q, q=q, R=R_pad, r=r_pad, M=M_pad,
        A=A, B=B, c=c, C=C, D=D, rho=jnp.asarray(rho, dtype=Q.dtype),
        tilde_Q=tilde_Q, tilde_R=tilde_R, tilde_M=tilde_M,
        cache=cache, BRinv=BRinv, MRinv=MRinv, P=P, K=K,
    )


def precompute_metric_factors(
    Q,
    q,
    R,
    r,
    M,
    A,
    B,
    c,
    Exx,
    Euu,
    Exu,
    rho,
    *,
    jitter=0.0,
):
    """Precompute shared factors from explicit stagewise metric blocks.

    ``Euu`` and ``Exu`` include a zero terminal-control block and therefore
    have length ``T + 1``.  ``jitter`` is explicit and becomes part of the
    numerical factor; callers are responsible for bounding and recording it.
    """
    n = Q.shape[1]
    nu = R.shape[-1]
    T = A.shape[0]
    expected_exx = (T + 1, n, n)
    expected_euu = (T + 1, nu, nu)
    expected_exu = (T + 1, n, nu)
    if Exx.shape != expected_exx:
        raise ValueError(f"Exx must have shape {expected_exx}, got {Exx.shape}")
    if Euu.shape != expected_euu:
        raise ValueError(f"Euu must have shape {expected_euu}, got {Euu.shape}")
    if Exu.shape != expected_exu:
        raise ValueError(f"Exu must have shape {expected_exu}, got {Exu.shape}")

    R_pad, r_pad, M_pad = _pad_admm_inputs(Q, R, r, M)
    rho = jnp.asarray(rho, dtype=Q.dtype)
    jitter = jnp.asarray(jitter, dtype=Q.dtype)
    eye_u = jnp.eye(nu, dtype=R.dtype)

    tilde_Q = Q + rho * Exx
    tilde_Q = 0.5 * (tilde_Q + jnp.swapaxes(tilde_Q, -1, -2))
    tilde_R = R_pad + rho * Euu + jitter * eye_u[None, :, :]
    tilde_R = 0.5 * (tilde_R + jnp.swapaxes(tilde_R, -1, -2))
    tilde_M = M_pad + rho * Exu

    elems_acp, BRinv, MRinv = generate_leaf(
        tilde_Q, tilde_R, tilde_M, A, B, reg=0.0
    )
    out_acp, cache = associative_scan_cache_acp_jax(
        elems_acp, T + 1, n, reverse=True
    )
    P = out_acp[:, -n:, :]
    P = 0.5 * (P + jnp.swapaxes(P, -1, -2))

    def control_schur(t):
        BtP = B[t].T @ P[t + 1]
        G = tilde_R[t] + BtP @ B[t]
        return 0.5 * (G + G.T)

    control_schur_blocks = vmap(control_schur)(jnp.arange(T))
    control_cholesky = jnp.linalg.cholesky(control_schur_blocks)
    K = get_K_from_cholesky(control_cholesky, tilde_M, A, B, P)

    return MetricFactor(
        Q=Q,
        q=q,
        R=R_pad,
        r=r_pad,
        M=M_pad,
        A=A,
        B=B,
        c=c,
        Exx=Exx,
        Euu=Euu,
        Exu=Exu,
        rho=rho,
        tilde_Q=tilde_Q,
        tilde_R=tilde_R,
        tilde_M=tilde_M,
        cache=cache,
        BRinv=BRinv,
        MRinv=MRinv,
        P=P,
        K=K,
        control_cholesky=control_cholesky,
        jitter=jitter,
    )


def solve_affine_with_metric_factors(
    factors: MetricFactor,
    q_linear,
    r_linear,
):
    """Solve one dynamics-constrained affine LQR RHS with shared factors.

    Returns state, terminal-padded control, and the affine costate term used by
    the cached PAS solve.
    """
    T = factors.A.shape[0]
    if q_linear.shape != factors.q.shape:
        raise ValueError(
            f"q_linear must have shape {factors.q.shape}, got {q_linear.shape}"
        )
    if r_linear.shape == factors.r[:-1].shape:
        r_linear = jnp.pad(r_linear, ((0, 1), (0, 0)))
    if r_linear.shape != factors.r.shape:
        raise ValueError(
            f"r_linear must have shape {factors.r.shape}, got {r_linear.shape}"
        )

    c0, p0 = generate_leaf_bp(
        factors.c[1:],
        factors.BRinv,
        factors.MRinv,
        r_linear,
        q_linear,
        T,
        factors.Q.shape[1],
    )
    _, p = associative_scan_use_cache_cp_jax(
        c0, p0, T + 1, factors.cache, reverse=True
    )
    k = get_k_from_cholesky(
        factors.control_cholesky,
        r_linear,
        factors.B,
        factors.P,
        p,
        factors.c[1:],
    )
    x, u_stage = rollout_gpu(
        factors.K,
        k,
        factors.c[0],
        factors.A,
        factors.B,
        factors.c[1:],
    )
    u = jnp.pad(u_stage, ((0, 1), (0, 0)))
    return x, u, p

def admm_solve_with_cached_factors(cfg: ADMMConfig,
                                   factors: ADMMSolveFactors,
                                   lb_w,
                                   ub_w,
                                   y_init,
                                   w_init):
    """ADMM iterations with fixed rho and precomputed scan/factor caches."""
    T = factors.A.shape[0]
    rho = factors.rho

    def one_iter(carry):
        it, x_bar, u_bar, y_bar, w_prev, p_prev, rp_prev, rd_prev, ep_prev, ed_prev, converged, infeasible = carry
        tilde_q, tilde_r = _admm_linear_terms(
            factors.q, factors.r, factors.C, factors.D, w_prev, y_bar, rho
        )

        c0, p0 = generate_leaf_bp(
            factors.c[1:],
            factors.BRinv,
            factors.MRinv,
            tilde_r,
            tilde_q,
            T,
            factors.Q.shape[1],
        )
        b, p = associative_scan_use_cache_cp_jax(c0, p0, T + 1, factors.cache, reverse=True)
        k = get_k(factors.tilde_R, tilde_r, factors.B, factors.P, p, factors.c[1:])

        x_bar, u_stage = rollout_gpu(factors.K, k, factors.c[0], factors.A, factors.B, factors.c[1:])
        u_bar = jnp.pad(u_stage, ((0, 1), (0, 0)))

        z_bar = (
            jnp.einsum('tmi,ti->tm', factors.C, x_bar) +
            jnp.einsum('tmi,ti->tm', factors.D, u_bar)
        )
        w_new = jnp.clip(z_bar + y_bar, lb_w, ub_w)
        y_new = y_bar + (z_bar - w_new)

        rp_norm, rd_norm, eps_pri, eps_dual = admm_residuals(
            z_bar, w_new, w_prev, y_new, rho,
            eps_abs=cfg.eps_abs, eps_rel=cfg.eps_rel,
        )
        converged = jnp.logical_and(rp_norm <= eps_pri, rd_norm <= eps_dual)

        do_infeas_check = _should_run_infeasibility_check(cfg, it)

        def run_infeasibility_check(_):
            delta_mu = rho * (y_new - y_bar)
            detected, *_ = _check_primal_infeasibility_certificate(
                factors.A,
                factors.B,
                factors.C,
                factors.D,
                factors.c,
                lb_w,
                ub_w,
                delta_mu,
                cfg.eps_infeas,
            )
            return detected

        infeasible = lax.cond(
            do_infeas_check,
            run_infeasibility_check,
            lambda _: jnp.array(False),
            operand=None,
        )
        return (
            it + 1, x_bar, u_bar, y_new, w_new, p,
            rp_norm, rd_norm, eps_pri, eps_dual, converged, infeasible,
        )

    def cond_fun(carry):
        it = carry[0]
        converged = carry[-2]
        infeasible = carry[-1]
        return jnp.logical_and(
            it < cfg.max_iterations,
            jnp.logical_and(jnp.logical_not(converged), jnp.logical_not(infeasible)),
        )

    nx = factors.Q.shape[-1]
    nu = factors.R.shape[-1]
    init = (
        jnp.array(1, dtype=jnp.int32),
        jnp.zeros((T + 1, nx), dtype=factors.Q.dtype),
        jnp.zeros((T + 1, nu), dtype=factors.Q.dtype),
        y_init,
        w_init,
        jnp.zeros((T + 1, nx), dtype=factors.Q.dtype),
        jnp.array(jnp.inf, dtype=factors.Q.dtype),
        jnp.array(jnp.inf, dtype=factors.Q.dtype),
        jnp.array(jnp.inf, dtype=factors.Q.dtype),
        jnp.array(jnp.inf, dtype=factors.Q.dtype),
        jnp.array(False),
        jnp.array(False),
    )

    out = jax.lax.while_loop(cond_fun, one_iter, init)
    it, x_bar, u_bar, y_bar, w_bar, p_final, rp_norm, rd_norm, eps_pri, eps_dual, converged, infeasible = out
    v = dual_lqr(x_bar, factors.P, p_final)
    mu = rho * y_bar
    num_iters = it - 1
    return x_bar, u_bar[:-1], v, w_bar, y_bar, rho, mu, converged, infeasible, num_iters, rp_norm, rd_norm


def admm_solve_box_adaptive(cfg: ADMMConfig,
                            Q,
                            q,
                            R,
                            r,
                            M,
                            A,
                            B,
                            c,
                            C,
                            D,
                            lb_w,
                            ub_w,
                            y_init,
                            w_init,
                            rho0):
    """Single-instance box ADMM with adaptive rho and factor refresh.

    Implemented with JAX control flow so it can be jitted/vmapped for
    batched GPU execution while still supporting per-node rho evolution.
    """
    Q = jnp.asarray(Q)
    q = jnp.asarray(q)
    R = jnp.asarray(R)
    r = jnp.asarray(r)
    M = jnp.asarray(M)
    A = jnp.asarray(A)
    B = jnp.asarray(B)
    c = jnp.asarray(c)
    C = jnp.asarray(C)
    D = jnp.asarray(D)
    lb_w = jnp.asarray(lb_w, dtype=Q.dtype)
    ub_w = jnp.asarray(ub_w, dtype=Q.dtype)
    y_bar = jnp.asarray(y_init, dtype=Q.dtype)
    w_bar = jnp.asarray(w_init, dtype=Q.dtype)
    rho = jnp.asarray(rho0, dtype=Q.dtype)

    T = A.shape[0]
    nx = Q.shape[-1]
    nu = R.shape[-1]
    factors0 = precompute_factors(Q, q, R, r, M, A, B, c, C, D, rho)

    def one_iter(carry):
        it, factors, x_bar, u_bar, y_prev, w_prev, p_prev, rho, rp_prev, rd_prev, ep_prev, ed_prev, converged, infeasible = carry
        tilde_q, tilde_r = _admm_linear_terms(
            factors.q, factors.r, factors.C, factors.D, w_prev, y_prev, rho
        )

        c0, p0 = generate_leaf_bp(
            factors.c[1:],
            factors.BRinv,
            factors.MRinv,
            tilde_r,
            tilde_q,
            T,
            factors.Q.shape[1],
        )
        _, p = associative_scan_use_cache_cp_jax(c0, p0, T + 1, factors.cache, reverse=True)
        k = get_k(factors.tilde_R, tilde_r, factors.B, factors.P, p, factors.c[1:])

        x_new, u_stage = rollout_gpu(factors.K, k, factors.c[0], factors.A, factors.B, factors.c[1:])
        u_new = jnp.pad(u_stage, ((0, 1), (0, 0)))

        z_bar = (
            jnp.einsum("tmi,ti->tm", factors.C, x_new) +
            jnp.einsum("tmi,ti->tm", factors.D, u_new)
        )
        w_new = jnp.clip(z_bar + y_prev, lb_w, ub_w)
        y_mid = y_prev + (z_bar - w_new)

        rp_norm, rd_norm, eps_pri, eps_dual = admm_residuals(
            z_bar, w_new, w_prev, y_mid, rho,
            eps_abs=cfg.eps_abs, eps_rel=cfg.eps_rel,
        )
        converged_new = jnp.logical_and(rp_norm <= eps_pri, rd_norm <= eps_dual)

        do_infeas_check = _should_run_infeasibility_check(cfg, it)

        def run_infeasibility_check(_):
            delta_mu = rho * (y_mid - y_prev)
            detected, *_ = _check_primal_infeasibility_certificate(
                A,
                B,
                C,
                D,
                c,
                lb_w,
                ub_w,
                delta_mu,
                cfg.eps_infeas,
            )
            return detected

        infeasible_new = lax.cond(
            do_infeas_check,
            run_infeasibility_check,
            lambda _: jnp.array(False),
            operand=None,
        )

        freq = jnp.asarray(cfg.rho_update_frequency, dtype=it.dtype)
        do_rho_update = jnp.logical_and(
            freq > 0,
            jnp.equal(jnp.mod(it, jnp.maximum(freq, 1)), 0),
        )

        def update_rho(_):
            rho_new, y_new, rho_updated = rho_update_y(rp_norm, rd_norm, rho, y_mid, cfg.rho_max)
            factors_new = lax.cond(
                rho_updated,
                lambda _: precompute_factors(Q, q, R, r, M, A, B, c, C, D, rho_new),
                lambda _: factors,
                operand=None,
            )
            return rho_new, y_new, factors_new

        rho_next, y_next, factors_next = lax.cond(
            do_rho_update,
            update_rho,
            lambda _: (rho, y_mid, factors),
            operand=None,
        )

        return (
            it + 1,
            factors_next,
            x_new,
            u_new,
            y_next,
            w_new,
            p,
            rho_next,
            rp_norm,
            rd_norm,
            eps_pri,
            eps_dual,
            converged_new,
            infeasible_new,
        )

    def cond_fun(carry):
        it = carry[0]
        converged = carry[-2]
        infeasible = carry[-1]
        return jnp.logical_and(
            it <= cfg.max_iterations,
            jnp.logical_and(jnp.logical_not(converged), jnp.logical_not(infeasible)),
        )

    init = (
        jnp.array(1, dtype=jnp.int32),
        factors0,
        jnp.zeros((T + 1, nx), dtype=Q.dtype),
        jnp.zeros((T + 1, nu), dtype=Q.dtype),
        y_bar,
        w_bar,
        jnp.zeros((T + 1, nx), dtype=Q.dtype),
        rho,
        jnp.array(jnp.inf, dtype=Q.dtype),
        jnp.array(jnp.inf, dtype=Q.dtype),
        jnp.array(jnp.inf, dtype=Q.dtype),
        jnp.array(jnp.inf, dtype=Q.dtype),
        jnp.array(False),
        jnp.array(False),
    )

    out = jax.lax.while_loop(cond_fun, one_iter, init)
    it, factors, x_bar, u_bar, y_bar, w_bar, p_final, rho, rp_norm, rd_norm, _eps_pri, _eps_dual, converged, infeasible = out
    v = dual_lqr(x_bar, factors.P, p_final)
    mu = rho * y_bar
    num_iters = it - 1
    return (
        x_bar,
        u_bar[:-1],
        v,
        w_bar,
        y_bar,
        rho,
        mu,
        jnp.asarray(converged),
        jnp.asarray(infeasible),
        num_iters,
        rp_norm,
        rd_norm,
    )

def constrained_solve_with_cached_factors(cfg: ADMMConfig,
                                          factors: ADMMSolveFactors,
                                          f,
                                          w,
                                          y):
    lb_w = jnp.full_like(f, -jnp.inf)
    x, u, v, w_bar, y_bar, rho, mu, converged, _infeasible, num_iters, _rp_norm, _rd_norm = admm_solve_with_cached_factors(
        cfg, factors, lb_w, f, y, w
    )
    return x, u, v, w_bar, y_bar, rho, mu, converged, num_iters

def constrained_solve(cfg: ADMMConfig, Q, q, R, r, M, A, B, c, C, D, f, w, y, rho):
    # --- one ADMM iteration ---
    rho_max = cfg.rho_max
    def one_iter(carry):
        (it, tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M, 
         x_bar, u_bar, y_bar, w_prev, rho, cache, BRinv, MRinv, P, _, K,
         _, _, _, _, _) = carry


        # -------- Solve unconstrained LQR subproblem --------
        T = Q.shape[0] - 1
        n = Q.shape[1]
        c0, p0 = generate_leaf_bp(c[1:], BRinv, MRinv, tilde_r, tilde_q, T, n)
        b, p = associative_scan_use_cache_cp_jax(c0, p0, T + 1, cache, reverse=True)
        k = get_k(tilde_R, tilde_r, B, P, p, c[1:])

        x_bar, u_stage = rollout_gpu(K, k, c[0], A, B, c[1:])
        u_bar = jnp.pad(u_stage, ((0, 1), (0, 0)))  # (T+1, nu)

        # z = Cx + Du
        z_bar = (
            jnp.einsum('tmi,ti->tm', C, x_bar) +
            jnp.einsum('tmi,ti->tm', D, u_bar)
        )
        # -------- Project onto constraint set -------- 
        w_new = jnp.minimum(z_bar + y_bar, f)

        # # -------- Dual update (scaled form) -------- 
        y_new = y_bar + (z_bar - w_new)


        # -------- Termination + Rho/Cache Update -------- 
        # Residual norms and tolerances
        rp_norm, rd_norm, eps_pri, eps_dual = admm_residuals(
            z_bar, w_new, w_prev, y_new, rho,
            eps_abs=cfg.eps_abs, eps_rel=cfg.eps_rel
        )

        # Convergence check
        converged = jnp.logical_and(rp_norm <= eps_pri, rd_norm <= eps_dual)
        # Adaptive rho (gated)
        do_rho_update = (it % cfg.rho_update_frequency) == 0

        def update_fn(_):
            rho_upd, y_upd, updated = rho_update_y(
                rp_norm, rd_norm,
                rho, y_new, rho_max
            )
            return rho_upd, y_upd, updated

        def no_update_fn(_):
            return rho, y_new, jnp.array(False)

        def cache_update(_):
            tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M = admm_augment_xu(
                Q, q, R, r, M, C, D, w_new, y_new, rho_new
            )
            Tp1 = Q.shape[0]   # = T+1
            T   = Tp1 - 1
            n   = Q.shape[1]

            elems_acp, BRinv, MRinv = generate_leaf(tilde_Q, tilde_R, tilde_M, A, B)
            out_acp, cache = associative_scan_cache_acp_jax(elems_acp, Tp1, n, reverse=True)

            P = out_acp[:, -n:, :]
            K = get_K(tilde_R, tilde_M, A, B, P)
            return tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M, cache, BRinv, MRinv, P, K

        def no_cache_update(_):
            return tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M, cache, BRinv, MRinv, P, K

        # jax.debug.print(
        #     "ADMM: it={} rho={:.3e} rp={:.3e} (<= {:.3e}) rd={:.3e} (<= {:.3e})",
        #     it, rho, rp_norm, eps_pri, rd_norm, eps_dual
        # )
        rho_new, y_new, rho_updated = lax.cond(do_rho_update, update_fn, no_update_fn, operand=None)
        tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M, cache_new, BRinv, MRinv, P, K = lax.cond(rho_updated, cache_update, no_cache_update, operand=None)

        return (it + 1, tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M, x_bar, u_bar, y_new, w_new,
                rho_new, cache_new, BRinv, MRinv, P, p, K,
                rp_norm, rd_norm, eps_pri, eps_dual, converged)

    # --- loop condition: keep going until max_iters OR converged ---
    def cond_fun(carry):
        it = carry[0]
        converged = carry[-1]
        return jnp.logical_and(it < cfg.max_iterations, jnp.logical_not(converged))
    T = A.shape[0]
    n = Q.shape[1]
    nx = Q.shape[-1]
    nu = R.shape[-1]
    # f = f - cfg.eps_abs
    # Pad terminal for consistency with x_{T} term
    R = jnp.concatenate([R, jnp.zeros((1, nu, nu), dtype=R.dtype)], axis=0)
    r = jnp.concatenate([r, jnp.zeros((1, nu), dtype=r.dtype)], axis=0)
    M = jnp.concatenate([M, jnp.zeros((1, nx, nu), dtype=M.dtype)], axis=0)
    init_x = jnp.zeros((T + 1, nx), dtype=Q.dtype)
    init_u = jnp.zeros((T + 1, nu), dtype=Q.dtype)
    init_w = w
    init_y = y
    rho0 = rho
    p_init = jnp.zeros((T + 1, nx), dtype=Q.dtype)
    tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M = admm_augment_xu(
        Q, q, R, r, M, C, D, init_w, init_y, rho0
    )
    elems_acp, BRinv, MRinv = generate_leaf(tilde_Q, tilde_R, tilde_M, A, B)
    out_acp, cache = associative_scan_cache_acp_jax(elems_acp, T + 1, n, reverse=True)
    P = out_acp[:, -n:, :]
    K = get_K(tilde_R, tilde_M, A, B, P)
    init = (
        jnp.array(1, dtype=jnp.int32),  # it
        tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M,
        init_x, init_u, init_y, init_w,                          
        jnp.array(rho0, dtype=Q.dtype),  # rho
        cache, BRinv, MRinv, P, p_init, K,
        jnp.array(jnp.inf, dtype=Q.dtype),  # rp_norm
        jnp.array(jnp.inf, dtype=Q.dtype),  # rd_norm
        jnp.array(jnp.inf, dtype=Q.dtype),  # eps_pri
        jnp.array(jnp.inf, dtype=Q.dtype),  # eps_dual
        jnp.array(False)                    # converged
    )

    out = jax.lax.while_loop(cond_fun, one_iter, init)

    it, _, _, _, _, _, x_bar, u_bar, y_bar, w_bar, rho_final, _, _, _, P_final, p_final, K, rp_norm, rd_norm, eps_pri, eps_dual, converged = out
    v = dual_lqr(x_bar, P_final, p_final)
    # jax.debug.print(
    #     "ADMM done: Total Iterations={} converged={} rho={:.3e} rp={:.3e} (<= {:.3e}) rd={:.3e} (<= {:.3e}) Rho0 {:.3e}",
    #     it - 1, converged, rho_final, rp_norm, eps_pri, rd_norm, eps_dual, rho0
    # )
    mu = rho_final * y_bar
    return x_bar, u_bar[:-1], v, w_bar, y_bar, rho_final, mu, converged
