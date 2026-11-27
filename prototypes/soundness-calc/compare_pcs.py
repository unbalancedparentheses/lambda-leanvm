#!/usr/bin/env python3
"""
Soundness, Query Count, Proof Size & Prover Cost Calculator for Track 2 PCS Designs.

Implements:
1. Exact arbitrary-precision Python port of leanVM's Affine-Combiner WHIR soundness solver
   (CWYZ26 ePrint 2026/2863 Theorem 4.10 + Johnson bound), validated against leanVM's
   hardcoded WHIR_QUERIES table.
2. Exact expected pruned Merkle opening size model (binary tree with Keccak-256 / Keccak-384).
3. Candidate 2A: Multiplicity WHIR (s = 4, 8, 16, 32, 64) & Folded-RS WHIR at:
   - Proven Johnson bound (char-2 Frobenius isometry -> CWYZ26 affine combiners)
   - Proven finite-s Chen-Zhang (STOC 2025, arXiv:2408.15925) relaxed generalized Singleton bound
     (valid for large-char UM codes and arbitrary-char FRS codes; NOT valid for char-2 UM codes)
   - Capacity-level 1 - rho - eps (Goyal-Guruswami 2025/2054, Li et al. 2026/2133)
4. Candidate 2B: QROM-hardened configurations targeting 100-bit and 128-bit QROM soundness
   under Chiesa-Manohar-Spooner (2019/834) & Chiesa-Di-Hu-Zheng (2025/2166) BCS QROM bounds,
   comparing GF(2^128), GF(2^192), and GF(2^256) with Keccak-256 vs Keccak-384 digests.
5. Algebraic & computational verification of the characteristic-2 Frobenius Hasse-derivative
   identity and exact Hamming isometry Mult_{2^k}(F_{2^m}, D, 2^k k0) ~= RS[F_{2^m}, D^{2^k}, k0]^{x 2^k}
   over GF(2^8) and leanVM's GF(2^64) = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple


# =============================================================================
# 1. Exact Affine-Combiner MCA & Johnson List Bound (CWYZ26, Theorem 4.10)
#    Faithful arbitrary-precision port of leanVM's whir_config/affine_mca.rs
# =============================================================================

MAX_MULTIPLICITY = 1 << 16


@dataclass(frozen=True)
class AffineWitness:
    m: int
    big_d: int
    b: int


def johnson_list(n: int, agree: int, inter: int) -> Optional[int]:
    """Johnson bound: floor(n * (agree - inter) / (agree^2 - n * inter))."""
    if agree <= inter:
        return None
    den = agree * agree - n * inter
    if den <= 0:
        return None
    return (n * (agree - inter)) // den


def interpolation_m(d: int, a: int, m: int, big_d: int) -> Optional[int]:
    c = m * a - big_d - 1
    if c <= 0:
        return None
    big_m = min(big_d, c // d)
    return big_m if big_m >= 1 else None


def power_sums(j: int) -> Tuple[int, int, int]:
    return (j + 1, j * (j + 1) // 2, j * (j + 1) * (2 * j + 1) // 6)


def interpolation_holds(n: int, d: int, a: int, m: int, big_d: int) -> Optional[int]:
    """Exact integer check of CWYZ26 Lemma 4.2 inequality (4.5)."""
    big_m = interpolation_m(d, a, m, big_d)
    if big_m is None:
        return None
    c = m * a - big_d
    e = big_d + 1
    s0, s1, s2 = power_sums(big_m)
    unknowns = c * e * s0 + d * s2 - (c + d * e) * s1
    t0, t1, t2 = power_sums(min(m - 1, big_m))
    equations = n * (m * e * t0 + t2 - (m + e) * t1)
    return big_m if unknowns > equations else None


def interpolation_ratio(n: float, d: float, a: float, m: float, big_d: float) -> float:
    big_m = min(big_d, math.floor((m * a - big_d - 1.0) / d))
    if big_m < 1.0:
        return 0.0
    c = m * a - big_d
    e = big_d + 1.0
    s0 = big_m + 1.0
    s1 = big_m * (big_m + 1.0) / 2.0
    s2 = big_m * (big_m + 1.0) * (2.0 * big_m + 1.0) / 6.0
    tm = min(m - 1.0, big_m)
    t0 = tm + 1.0
    t1 = tm * (tm + 1.0) / 2.0
    t2 = tm * (tm + 1.0) * (2.0 * tm + 1.0) / 6.0
    denom = n * (m * e * t0 + t2 - (m + e) * t1)
    if denom <= 0.0:
        return 0.0
    return (c * e * s0 + d * s2 - (c + d * e) * s1) / denom


def smallest_big_d(n: int, d: int, a: int, m: int) -> Optional[int]:
    lo = max(1, (m * a - 1) // d)
    hi = (m * a) // 2
    if lo >= hi:
        return None
    nf, df, af, mf = float(n), float(d), float(a), float(m)
    x, y = lo, hi
    while y - x > 3:
        x1 = x + (y - x) // 3
        y1 = y - (y - x) // 3
        if interpolation_ratio(nf, df, af, mf, float(x1)) < interpolation_ratio(nf, df, af, mf, float(y1)):
            x = x1 + 1
        else:
            y = y1
    peak = None
    for cand in range(x, y + 1):
        if interpolation_holds(n, d, a, m, cand) is not None:
            peak = cand
            break
    if peak is None:
        return None
    x, y = lo, peak
    while x < y:
        mid = (x + y) // 2
        if interpolation_holds(n, d, a, m, mid) is not None:
            y = mid
        else:
            x = mid + 1
    return x


def find_interpolation(n: int, d: int, a: int) -> Optional[Tuple[int, int]]:
    gap = a * a - n * d
    if gap <= 0:
        return None
    lo = max(1, (n * d) // gap)
    hi = lo
    while smallest_big_d(n, d, a, hi) is None:
        lo = hi + 1
        hi *= 2
        if hi > MAX_MULTIPLICITY:
            return None
    while lo < hi:
        mid = (lo + hi) // 2
        if smallest_big_d(n, d, a, mid) is not None:
            hi = mid
        else:
            lo = mid + 1
    bd = smallest_big_d(n, d, a, hi)
    if bd is None:
        return None
    return (hi, bd)


def hypotheses(n: int, d: int, a: int, w: AffineWitness) -> Optional[Tuple[int, int]]:
    if a > n or not (d + 1 < w.b < a):
        return None
    big_m = interpolation_holds(n, d, a, w.m, w.big_d)
    if big_m is None:
        return None
    ell_b = johnson_list(n, w.b, d + 1)
    if ell_b is None:
        return None
    return (big_m, ell_b)


def affine_error_log2(n: int, d: int, a: int, w: AffineWitness, log_q: int) -> Optional[float]:
    hyp = hypotheses(n, d, a, w)
    if hyp is None:
        return None
    big_m, ell_b = hyp
    q = 1 << log_q
    pairs = n * (n - 1) // 2
    gap = a - w.b
    term1 = float(w.big_d * w.big_d)
    term2 = float(ell_b) * float(max(q, pairs))
    term3 = 4.0 * float(d) ** 2 * float(big_m) ** 2 * float(w.big_d) ** 3 * (float(n) / float(gap)) ** 2
    total = term1 + term2 + term3
    return math.log2(total) - 2.0 * log_q


def combiner_within(n: int, d: int, a: int, w: AffineWitness, budget: int, log_q: int) -> Optional[bool]:
    """Exact arbitrary-precision check of eps_aff + 2 * ell(a - 1, d) / q <= budget / q."""
    hyp = hypotheses(n, d, a, w)
    if hyp is None:
        return None
    big_m, ell_b = hyp
    ell = johnson_list(n, a - 1, d)
    if ell is None:
        return None
    q = 1 << log_q
    pairs = n * (n - 1) // 2
    assert pairs < q, "C(n, 2) must be < q"
    slack = budget - 2 * ell - ell_b
    if slack < 0:
        return False
    gap2 = (a - w.b) * (a - w.b)
    lhs = (w.big_d * w.big_d) * gap2 + 4 * d * d * big_m * big_m * (w.big_d ** 3) * (n * n)
    rhs = slack * q * gap2
    return lhs <= rhs


def find_witness(n: int, d: int, a: int, log_q: int) -> Optional[Tuple[AffineWitness, float]]:
    interp = find_interpolation(n, d, a)
    if interp is None:
        return None
    m, big_d = interp
    best: Optional[Tuple[AffineWitness, float]] = None
    for i in range(0, 64):
        step = 1 << i
        if step >= a:
            break
        b = a - step
        w = AffineWitness(m=m, big_d=big_d, b=b)
        err = affine_error_log2(n, d, a, w, log_q)
        if err is not None:
            if best is None or err < best[1]:
                best = (w, err)
        else:
            if b <= d + 1 or johnson_list(n, b, d + 1) is None:
                break
    return best


# =============================================================================
# 2. Exact leanVM WHIR Config Solver (Generalized to Arbitrary Field & Target)
# =============================================================================

@dataclass(frozen=True)
class Grinding:
    fold: int
    batch: int
    ood: int
    query: int


LEANVM_GRINDING = Grinding(fold=7, batch=13, ood=15, query=17)
MAX_STACKED_CLAIMS = 512
RING_SWITCH_ERROR_NUMERATOR = 2
MAX_LIST_0 = 166


def error_budget(grind: int, target: int, log_q: int) -> int:
    """Largest integer c with c / 2^log_q <= 2^-(target - grind). Returns 0 if impossible."""
    eff_target = max(0, target - grind)
    if eff_target > log_q:
        return 0
    return 1 << (log_q - eff_target)


def check_list_terms(
    n: int,
    d: int,
    a0: int,
    mu: int,
    is_first: bool,
    g: Grinding,
    target: int,
    log_q: int,
    ood_samples: int = 1,
    max_list_0: Optional[int] = MAX_LIST_0,
) -> Optional[int]:
    ell = johnson_list(n, a0, d)
    if ell is None:
        return None
    if is_first:
        if max_list_0 is not None and ell > max_list_0:
            return None
        claims = MAX_STACKED_CLAIMS + RING_SWITCH_ERROR_NUMERATOR
        if (claims - 1) * ell > error_budget(g.batch, target, log_q):
            return None
    pairs = ell * (ell - 1) // 2
    eff_target = max(0, target - g.ood)
    if pairs * (mu ** ood_samples) * (1 << eff_target) > (1 << (ood_samples * log_q)):
        return None
    return ell


def query_count_exact(
    log_block_len: int,
    t_end: int,
    next_list: int,
    grind: int,
    target: int,
    log_q: int,
) -> Optional[int]:
    """Fewest queries omega s.t. ((t_end - 1)/n)^omega + (omega + 1)*next_list/q <= 2^-(target - grind)."""
    eff_target = max(0, target - grind)
    if next_list > 0 and eff_target > log_q:
        return None
    n = 1 << log_block_len
    if t_end <= 1:
        return 1
    power = 1
    n_pow = 1
    for omega in range(1, min(n, 2000) + 1):
        power *= (t_end - 1)
        n_pow *= n
        if next_list == 0:
            if (power << eff_target) <= n_pow:
                return omega
        else:
            room = (1 << (log_q - eff_target)) - (omega + 1) * next_list
            if room <= 0:
                return None
            if (power << log_q) <= room * n_pow:
                return omega
    return None


@dataclass
class LevelResult:
    log_inv_rate: int
    log_msg_cols: int
    k: int
    block_len: int
    agreement: int
    eta: float
    list_bound: int
    queries: int


def derive_ladder_shape(
    log_n: int,
    initial_k: int = 6,
    subsequent_k: int = 4,
    log_inv_rate: int = 1,
    init_red: int = 3,
    sub_red: int = 1,
    residual_max_log: int = 5,
) -> Tuple[List[int], List[int], List[int], int]:
    rates = [log_inv_rate]
    cols = [log_n - initial_k]
    ks = [initial_k]
    n_running = log_n - initial_k
    rate_running = log_inv_rate
    fold_running = initial_k
    dom_red = init_red
    while n_running > residual_max_log:
        k = min(subsequent_k, n_running)
        cols_next = n_running - k
        rate_next = rate_running + (fold_running - dom_red)
        dom_red = sub_red
        rates.append(rate_next)
        cols.append(cols_next)
        ks.append(k)
        n_running -= k
        rate_running = rate_next
        fold_running = k
    return rates, cols, ks, n_running


def solve_leanvm_whir(
    log_n: int,
    log_inv_rate: int,
    target_bits: int = 125,
    log_q: int = 128,
    grinding: Grinding = LEANVM_GRINDING,
    initial_k: int = 6,
    subsequent_k: int = 4,
    init_red: int = 3,
    sub_red: int = 1,
    ood_samples: int = 1,
    max_list_0: Optional[int] = MAX_LIST_0,
) -> Optional[Tuple[List[LevelResult], int]]:
    rates, cols, ks, yr_log_n = derive_ladder_shape(
        log_n, initial_k, subsequent_k, log_inv_rate, init_red, sub_red
    )
    fold_budget = error_budget(grinding.fold, target_bits, log_q)
    if fold_budget == 0:
        return None
    searched = []
    for i, (rate, col, k) in enumerate(zip(rates, cols, ks)):
        n = 1 << (col + rate)
        d = (1 << col) - 1 + k
        mu = col + k
        is_first = (i == 0)

        def feasible(t_end: int) -> Optional[int]:
            a0 = t_end - k
            ell = check_list_terms(
                n, d, a0, mu, is_first, grinding, target_bits, log_q, ood_samples, max_list_0
            )
            if ell is None:
                return None
            for j in range(1, k + 1):
                a = t_end - (k - j)
                res = find_witness(n, d, a, log_q)
                if res is None:
                    return None
                w, _ = res
                if combiner_within(n, d, a, w, fold_budget, log_q) is not True:
                    return None
            return ell

        lo = math.isqrt(n * d) + 1 + k
        hi = n
        if feasible(hi) is None:
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if feasible(mid) is not None:
                hi = mid
            else:
                lo = mid + 1
        ell = feasible(hi)
        assert ell is not None
        searched.append((rate, col, k, n, d, hi, ell))

    levels: List[LevelResult] = []
    for i, (rate, col, k, n, d, agreement, ell) in enumerate(searched):
        next_list = searched[i + 1][6] if i + 1 < len(searched) else 0
        q_cnt = query_count_exact(col + rate, agreement, next_list, grinding.query, target_bits, log_q)
        if q_cnt is None:
            return None
        eta = agreement / n - math.sqrt(d / n)
        levels.append(LevelResult(rate, col, k, n, agreement, eta, ell, q_cnt))
    return levels, yr_log_n


# =============================================================================
# 3. Merkle Proof Size & Prover Cost Estimator
# =============================================================================

def expected_pruned_merkle_nodes(num_leaves: int, queries: int) -> Tuple[float, float]:
    """
    Exact expected (distinct_leaves, pruned_sibling_hashes) for `queries` i.i.d. openings
    in a binary Merkle tree with `num_leaves` = 2^h leaves.
    """
    h = int(math.log2(num_leaves))
    assert (1 << h) == num_leaves
    distinct_leaves = num_leaves * (1.0 - (1.0 - 1.0 / num_leaves) ** queries)
    siblings = 0.0
    for depth in range(1, h + 1):
        p_this = 2.0 ** (-depth)
        p_pair = 2.0 ** (-(depth - 1))
        prob_sibling_needed = ((1.0 - p_this) ** queries) - ((1.0 - p_pair) ** queries)
        siblings += (1 << depth) * prob_sibling_needed
    return distinct_leaves, siblings


@dataclass
class ProofBreakdown:
    queries: List[int]
    merkle_path_bytes: float
    leaf_payload_bytes: float
    scalar_and_misc_bytes: float
    total_bytes: float
    l0_leaves: int
    l0_keccak_leaf_perms: int
    l0_keccak_tree_perms: int
    l0_total_keccak_perms: int
    rom_bits: int
    qrom_bits_query: int
    qrom_bits_bht_coll: int
    qrom_bits_effective: int


def estimate_whir_proof(
    levels: List[LevelResult],
    yr_log_n: int,
    base_elem_bytes: int = 8,
    ext_elem_bytes: int = 16,
    digest_bytes: int = 32,
    keccak_rate_bytes: int = 136,
    l0_leaf_elems: Optional[int] = None,
    subsequent_leaf_mult: int = 1,
    ood_samples: int = 1,
    rom_bits: int = 125,
) -> ProofBreakdown:
    """
    Estimate exact WHIR PCS opening size (with Merkle pruning) and L0 Keccak-f[1600] hashing work.
    """
    merkle_path_bytes = 0.0
    leaf_payload_bytes = 0.0
    pcs_scalar_bytes = 0.0

    # Commitment roots + OOD answers
    pcs_scalar_bytes += len(levels) * (digest_bytes + ood_samples * ext_elem_bytes)

    for i, lv in enumerate(levels):
        dist_leaves, sibs = expected_pruned_merkle_nodes(lv.block_len, lv.queries)
        merkle_path_bytes += sibs * digest_bytes
        if i == 0:
            leaf_bytes = (l0_leaf_elems if l0_leaf_elems is not None else (1 << lv.k)) * base_elem_bytes
        else:
            leaf_bytes = (1 << lv.k) * subsequent_leaf_mult * ext_elem_bytes
        leaf_payload_bytes += dist_leaves * leaf_bytes
        # Query indices stored for standalone unpruning (~4 bytes/query)
        pcs_scalar_bytes += lv.queries * 4
        # Fold rounds: 4 ext scalars per fold round + high-part scalars
        pcs_scalar_bytes += lv.k * 4 * ext_elem_bytes
        if i < len(levels) - 1:
            pcs_scalar_bytes += lv.k * ext_elem_bytes
        else:
            pcs_scalar_bytes += ((1 << yr_log_n) + lv.k) * ext_elem_bytes
            pcs_scalar_bytes += yr_log_n * 2 * ext_elem_bytes

    l0 = levels[0]
    l0_leaf_bytes = (l0_leaf_elems if l0_leaf_elems is not None else (1 << l0.k)) * base_elem_bytes
    perms_per_leaf = math.ceil(l0_leaf_bytes / keccak_rate_bytes)
    l0_leaf_perms = l0.block_len * perms_per_leaf
    perms_per_node = math.ceil((2 * digest_bytes) / keccak_rate_bytes)
    l0_tree_perms = (l0.block_len - 1) * perms_per_node

    # QROM security bits (Chiesa-Manohar-Spooner 2019/834 & Chiesa-Di-Hu-Zheng 2025/2166)
    qrom_query = rom_bits // 2
    qrom_coll = (digest_bytes * 8) // 3  # BHT query-only collision bound T^3 / 2^(8*digest_bytes)
    qrom_eff = min(qrom_query, qrom_coll)

    total = merkle_path_bytes + leaf_payload_bytes + pcs_scalar_bytes
    return ProofBreakdown(
        queries=[lv.queries for lv in levels],
        merkle_path_bytes=merkle_path_bytes,
        leaf_payload_bytes=leaf_payload_bytes,
        scalar_and_misc_bytes=pcs_scalar_bytes,
        total_bytes=total,
        l0_leaves=l0.block_len,
        l0_keccak_leaf_perms=l0_leaf_perms,
        l0_keccak_tree_perms=l0_tree_perms,
        l0_total_keccak_perms=l0_leaf_perms + l0_tree_perms,
        rom_bits=rom_bits,
        qrom_bits_query=qrom_query,
        qrom_bits_bht_coll=qrom_coll,
        qrom_bits_effective=qrom_eff,
    )


# =============================================================================
# 4. Candidate 2A: Multiplicity / Folded-RS Decoding Radii & WHIR Query Models
# =============================================================================

def chen_zhang_best_radius(s: int, rho: float) -> Tuple[float, int]:
    """
    Chen & Zhang (STOC 2025, arXiv:2408.15925) relaxed generalized Singleton bound:
      delta(s, rho, L) = (L / (L + 1)) * (1 - s * rho / (s - L + 1))  for 1 <= L <= s.
    Valid for:
      - Folded Reed-Solomon (FRS) codes over arbitrary characteristic
      - Univariate Multiplicity (UM) codes over large characteristic (char(F) > d)
    NOT valid for char-2 Hasse-derivative multiplicity codes!
    """
    best_delta = 0.0
    best_L = 1
    for L in range(1, s + 1):
        denom = s - L + 1
        if denom <= 0:
            continue
        inner = 1.0 - (s * rho) / denom
        if inner <= 0.0:
            continue
        delta = (L / (L + 1.0)) * inner
        if delta > best_delta:
            best_delta = delta
            best_L = L
    return best_delta, best_L


def solve_capacity_whir(
    log_n: int,
    log_inv_rate: int,
    s: int,
    regime: str,  # "johnson", "chen_zhang", "capacity_eps"
    target_bits: int = 125,
    log_q: int = 128,
    query_grind: int = 17,
    eps_rel: float = 0.05,
    initial_k: int = 6,
    subsequent_k: int = 4,
    init_red: int = 3,
    sub_red: int = 1,
    digest_bytes: int = 32,
    keccak_rate_bytes: int = 136,
    ext_elem_bytes: int = 16,
    base_elem_bytes: int = 8,
    ood_samples: int = 1,
    single_block_leaf: bool = True,
) -> Tuple[List[LevelResult], int, ProofBreakdown]:
    """
    Model Multiplicity / Folded-RS WHIR with folding/multiplicity order `s`.
    - When `single_block_leaf=True` (s in {4, 8, 16}): L0 leaf holds `s` base-field elements
      (32, 64, 128 bytes <= 136B Keccak-256 block), so initial_k = log2(s).
      To keep rate progression fair, set init_red = max(0, initial_k - 3) so rate_1 rises
      by up to 3 bits (or initial_k bits when initial_k < 3).
    - When `single_block_leaf=False`: keep leanVM's 64-element L0 leaf (initial_k = 6, 512 bytes,
      1.00x Keccak cost), packing s derivatives/FRS-coordinates x (64/s) interleaved lanes per leaf!
    """
    log_s = int(math.log2(s))
    assert (1 << log_s) == s

    if single_block_leaf:
        eff_init_k = log_s
        eff_init_red = max(0, eff_init_k - 3)
        leaf_elems = s
    else:
        eff_init_k = initial_k
        eff_init_red = init_red
        leaf_elems = 1 << initial_k

    rates, cols, ks, yr_log_n = derive_ladder_shape(
        log_n,
        initial_k=eff_init_k,
        subsequent_k=subsequent_k,
        log_inv_rate=log_inv_rate,
        init_red=eff_init_red,
        sub_red=sub_red,
    )

    eff_query_target = max(1, target_bits - query_grind)
    levels: List[LevelResult] = []
    for i, (rate, col, k) in enumerate(zip(rates, cols, ks)):
        rho = 2.0 ** (-rate)
        n = 1 << (col + rate)
        j_delta = max(0.01, (1.0 - math.sqrt(rho)) - 0.004)
        j_L = int(math.ceil(1.0 / (2.0 * 0.004)))
        if regime == "johnson":
            delta = j_delta
            L_bound = j_L
        elif regime == "chen_zhang":
            cz_delta, cz_L = chen_zhang_best_radius(s, rho)
            if cz_delta > j_delta:
                delta = cz_delta
                L_bound = cz_L
            else:
                delta = j_delta
                L_bound = j_L
        elif regime == "capacity_eps":
            # Scale slack conservatively: eps = min(eps_rel, 0.25 * rho) so low-rate levels stay tight
            eps = min(eps_rel, 0.25 * rho)
            cap_delta = max(0.01, (1.0 - rho) - eps)
            delta = max(cap_delta, j_delta)
            L_bound = int(math.ceil((1.0 - rho) / eps))
        else:
            raise ValueError(f"Unknown regime: {regime}")

        agree_frac = 1.0 - delta
        q_cnt = math.ceil(eff_query_target / (-math.log2(agree_frac)))
        agreement = int(math.floor(agree_frac * n))
        levels.append(LevelResult(rate, col, k, n, agreement, 0.0, L_bound, q_cnt))

    bd = estimate_whir_proof(
        levels=levels,
        yr_log_n=yr_log_n,
        base_elem_bytes=base_elem_bytes,
        ext_elem_bytes=ext_elem_bytes,
        digest_bytes=digest_bytes,
        keccak_rate_bytes=keccak_rate_bytes,
        l0_leaf_elems=leaf_elems,
        ood_samples=ood_samples,
        rom_bits=target_bits,
    )
    return levels, yr_log_n, bd


# =============================================================================
# 5. Characteristic-2 Frobenius Hasse-Derivative Algebraic & Unit Tests
# =============================================================================

class GF2Field:
    """GF(2^m) defined by irreducible polynomial `mod_poly` (as integer bitmask)."""

    def __init__(self, m: int, mod_poly: int):
        self.m = m
        self.mod_poly = mod_poly
        self.mask = (1 << m) - 1

    def mul(self, a: int, b: int) -> int:
        res = 0
        while b:
            if b & 1:
                res ^= a
            a <<= 1
            if a >> self.m:
                a ^= self.mod_poly
            b >>= 1
        return res

    def pow(self, a: int, e: int) -> int:
        res = 1
        base = a
        while e > 0:
            if e & 1:
                res = self.mul(res, base)
            base = self.mul(base, base)
            e >>= 1
        return res

    def poly_eval(self, coeffs: List[int], x: int) -> int:
        acc = 0
        for c in reversed(coeffs):
            acc = self.mul(acc, x) ^ c
        return acc

    def poly_mul_mod_ys(self, p: List[int], q: List[int], s: int) -> List[int]:
        out = [0] * s
        for i, a in enumerate(p[:s]):
            if a == 0:
                continue
            for j, b in enumerate(q[: s - i]):
                if b:
                    out[i + j] ^= self.mul(a, b)
        return out


def hasse_derivatives_direct(F: GF2Field, coeffs: List[int], alpha: int, s: int) -> List[int]:
    """Compute f(Y + alpha) mod Y^s directly via Horner's method in F[Y]/(Y^s)."""
    y_plus_a = [alpha, 1] + [0] * (s - 2)
    acc = [0] * s
    for c in reversed(coeffs):
        acc = F.poly_mul_mod_ys(acc, y_plus_a, s)
        acc[0] ^= c
    return acc


def hasse_derivatives_frobenius(F: GF2Field, coeffs: List[int], alpha: int, s: int) -> List[int]:
    """
    Compute sum_{r=0}^{s-1} g_r(alpha^s) * (Y + alpha)^r mod Y^s,
    where f(X) = sum_{r=0}^{s-1} g_r(X^s) * X^r and s = 2^k.
    """
    alpha_s = F.pow(alpha, s)
    g_vals = [F.poly_eval(coeffs[r::s], alpha_s) for r in range(s)]
    alpha_pows = [1] * s
    for k in range(1, s):
        alpha_pows[k] = F.mul(alpha_pows[k - 1], alpha)
    out = [0] * s
    for i in range(s):
        acc = 0
        for r in range(i, s):
            if (i & r) == i:  # Lucas's theorem mod 2: binom(r, i) mod 2 == 1
                acc ^= F.mul(g_vals[r], alpha_pows[r - i])
        out[i] = acc
    return out


def apply_pascal_matrix(F: GF2Field, vec: List[int], alpha: int, s: int) -> List[int]:
    """Apply M(alpha) where M_{i,r} = binom(r, i)_2 * alpha^{r-i}. Involutory in char 2: M(alpha)^2 = I."""
    alpha_pows = [1] * s
    for k in range(1, s):
        alpha_pows[k] = F.mul(alpha_pows[k - 1], alpha)
    out = [0] * s
    for i in range(s):
        acc = 0
        for r in range(i, s):
            if (i & r) == i:
                acc ^= F.mul(vec[r], alpha_pows[r - i])
        out[i] = acc
    return out


def run_char2_frobenius_tests() -> None:
    print("=" * 100)
    print("UNIT TEST: Char-2 Frobenius Hasse-Derivative Identity & Interleaved-RS Hamming Isometry")
    print("=" * 100)
    gf8 = GF2Field(8, 0x11B)
    gf64 = GF2Field(64, (1 << 64) | 0x1B)

    rng = random.Random(20261127)
    for name, F, deg in [("GF(2^8)", gf8, 63), ("leanVM GF(2^64)", gf64, 127)]:
        for s in (4, 8, 16):
            for _ in range(10):
                coeffs = [rng.getrandbits(F.m) for _ in range(deg + 1)]
                alpha = rng.getrandbits(F.m)
                lhs = hasse_derivatives_direct(F, coeffs, alpha, s)
                rhs = hasse_derivatives_frobenius(F, coeffs, alpha, s)
                assert lhs == rhs, f"Identity failed for {name}, s={s}!"
                # Verify M(alpha) is involutory (M(alpha)^2 = I) and recovers g_r(alpha^s) exactly!
                recovered = apply_pascal_matrix(F, lhs, alpha, s)
                alpha_s = F.pow(alpha, s)
                expected_g = [F.poly_eval(coeffs[r::s], alpha_s) for r in range(s)]
                assert recovered == expected_g, f"Isometry inverse failed for {name}, s={s}!"

            # Counterexample test: RS codeword g_0(X) lifts to f(X) = g_0(X^s) with ZERO higher derivatives
            g0 = [rng.getrandbits(F.m) for _ in range((deg + 1) // s)]
            f_lift = [0] * (len(g0) * s)
            for j, c in enumerate(g0):
                f_lift[j * s] = c
            alpha = rng.getrandbits(F.m)
            derivs = hasse_derivatives_direct(F, f_lift, alpha, s)
            assert derivs[0] == F.poly_eval(g0, F.pow(alpha, s))
            assert all(d == 0 for d in derivs[1:])
        print(
            f"  [PASS] {name:16s}: identity f(Y+a) mod Y^s == sum g_r(a^s)(Y+a)^r, M(a)^2 = I, "
            f"and RS-lift counterexample verified for s in {{4, 8, 16}}."
        )


# =============================================================================
# 6. Validation Against leanVM Hardcoded WHIR_QUERIES
# =============================================================================

LEANVM_REF_QUERIES = {
    (20, 1): [219, 55, 33, 27],
    (20, 2): [109, 44, 29, 24],
    (24, 1): [218, 55, 32, 23, 20],
    (24, 2): [109, 44, 28, 21, 18],
    (26, 1): [218, 55, 32, 23, 18],
    (26, 2): [109, 44, 28, 21, 17],
}


def validate_against_leanvm() -> None:
    print("\n" + "=" * 100)
    print("VALIDATION: Exact Match vs. leanVM Hardcoded WHIR_QUERIES (crates/verifier/src/whir.rs)")
    print("=" * 100)
    for (log_n, rate), expected in LEANVM_REF_QUERIES.items():
        res = solve_leanvm_whir(log_n=log_n, log_inv_rate=rate, target_bits=125, log_q=128)
        assert res is not None
        levels, yr = res
        got = [lv.queries for lv in levels]
        assert got == expected, f"Mismatch at log_n={log_n}, rate=1/{1<<rate}: got {got}, expected {expected}"
        bd = estimate_whir_proof(levels, yr)
        print(
            f"  [EXACT MATCH] log_n={log_n}, rate=1/{1<<rate}: queries={got} | "
            f"Merkle paths={bd.merkle_path_bytes/1024:6.1f} KiB, Leaves={bd.leaf_payload_bytes/1024:6.1f} KiB, "
            f"PCS Total={bd.total_bytes/1024:6.1f} KiB"
        )


# =============================================================================
# 7. Main Comparison Suite
# =============================================================================

def format_row(label: str, bd: ProofBreakdown, baseline_keccak: int, note: str = "") -> str:
    q_str = str(bd.queries)
    keccak_ratio = bd.l0_total_keccak_perms / baseline_keccak
    return (
        f"| {label:<46s} | {q_str:<26s} | {bd.merkle_path_bytes/1024:6.1f} | "
        f"{bd.leaf_payload_bytes/1024:5.1f} | {bd.total_bytes/1024:6.1f} | "
        f"{keccak_ratio:5.2f}x | {bd.rom_bits:3d} / {bd.qrom_bits_effective:3d} | {note} |"
    )


def main() -> None:
    run_char2_frobenius_tests()
    validate_against_leanvm()

    LOG_N = 24  # 2^24 GF(2^64) witness words = 128 MiB committed stack

    print("\n" + "=" * 100)
    print(f"BENCHMARK COMPARISON AT log_n = {LOG_N} (2^{LOG_N} GF(2^64) witness elements = 128 MiB)")
    print("=" * 100)

    base_r2_lv, base_r2_yr = solve_leanvm_whir(LOG_N, 1, 125, 128)
    base_r2 = estimate_whir_proof(base_r2_lv, base_r2_yr, rom_bits=125)
    base_r4_lv, base_r4_yr = solve_leanvm_whir(LOG_N, 2, 125, 128)
    base_r4 = estimate_whir_proof(base_r4_lv, base_r4_yr, rom_bits=125)

    header = (
        "| Configuration                                  | Queries (L0..Lr)           | PathK  | LeafK | TotKiB | Hash* | ROM/QROM  | Notes |"
    )
    sep = (
        "|------------------------------------------------|----------------------------|--------|-------|--------|-------|-----------|-------|"
    )

    print("\n### Table 1A: Baseline vs. Candidate 2A — Single-Keccak-Block Leaves (s = 4, 8, 16; 32–128 B/leaf)")
    print(header)
    print(sep)
    print(format_row("Baseline leanVM WHIR (rate 1/2, k0=6, 512B)", base_r2, base_r2.l0_total_keccak_perms, "PROVEN (CWYZ26)"))
    print(format_row("Baseline leanVM WHIR (rate 1/4, k0=6, 512B)", base_r4, base_r2.l0_total_keccak_perms, "PROVEN (CWYZ26)"))
    for rate_exp in (1, 2):
        rate_str = f"1/{1<<rate_exp}"
        for s in (4, 8, 16):
            _, _, bd_j = solve_capacity_whir(
                LOG_N, rate_exp, s, "johnson", target_bits=125, log_q=128, query_grind=17, single_block_leaf=True
            )
            print(format_row(
                f"2A Char-2 Mult (s={s:2d}, {rate_str}, {8*s:3d}B) Johnson",
                bd_j, base_r2.l0_total_keccak_perms, "PROVEN (Frob~=IRS)"
            ))

    print("\n### Table 1B: Candidate 2A — 64-Element Leaves (512 B/leaf, 1.00x/2.00x Hash) — Proven Finite-s CZ vs. Capacity")
    print("    (Valid ONLY for FRS [any char] or Large-Char UM [char > d]; FALSE for char-2 Hasse UM!)")
    print(header)
    print(sep)
    print(format_row("Baseline leanVM WHIR (rate 1/2, k0=6, 512B)", base_r2, base_r2.l0_total_keccak_perms, "PROVEN (Johnson)"))
    print(format_row("Baseline leanVM WHIR (rate 1/4, k0=6, 512B)", base_r4, base_r2.l0_total_keccak_perms, "PROVEN (Johnson)"))
    for rate_exp in (1, 2):
        rate_str = f"1/{1<<rate_exp}"
        for s in (4, 8, 16, 32, 64):
            cz_d, cz_L = chen_zhang_best_radius(s, 2.0 ** (-rate_exp))
            j_d = 1.0 - math.sqrt(2.0 ** (-rate_exp))
            _, _, bd_cz = solve_capacity_whir(
                LOG_N, rate_exp, s, "chen_zhang", target_bits=125, log_q=128, query_grind=17, single_block_leaf=False
            )
            tag = f"CZ d={cz_d:.3f} (L={cz_L})" if cz_d > j_d - 0.004 else f"CZ<=J ({cz_d:.3f})"
            print(format_row(
                f"2A FRS/Prime-UM (s={s:2d}, {rate_str}, 512B) CZ",
                bd_cz, base_r2.l0_total_keccak_perms, tag
            ))
        _, _, bd_cap = solve_capacity_whir(
            LOG_N, rate_exp, 64, "capacity_eps", target_bits=125, log_q=128, query_grind=17,
            eps_rel=0.05, single_block_leaf=False
        )
        print(format_row(
            f"2A FRS/Prime-UM (k0=6, {rate_str}, 512B) Cap-.05",
            bd_cap, base_r2.l0_total_keccak_perms, "Asymp. (2025/2054)"
        ))

    print("\n### Table 2: Candidate 2B — QROM-Hardened WHIR (100-bit & 128-bit QROM, log_n = 24)")
    print(header)
    print(sep)
    print(format_row("Baseline leanVM (GF128, K256, r=1/2)", base_r2, base_r2.l0_total_keccak_perms, "62b QROM (125/2)"))
    print(format_row("Baseline leanVM (GF128, K256, r=1/4)", base_r4, base_r2.l0_total_keccak_perms, "62b QROM (125/2)"))

    # GF(2^128) @ 200-bit RBR is impossible without >72b grinding or 2x field extension
    res_128_200 = solve_leanvm_whir(
        LOG_N, 1, target_bits=200, log_q=128, grinding=Grinding(20, 20, 20, 20), ood_samples=2
    )
    assert res_128_200 is None
    print("| 2B GF(2^128) single-fold @ 200b RBR            | INFEASIBLE                 |    N/A |   N/A |    N/A |   N/A | 200 /  85 | Needs >72b grind! |")

    # GF(2^192) + Keccak-384 (48B digest -> 128b BHT collision) @ 200-bit RBR -> 100-bit QROM
    # Note: GF(2^192) needs >= 22-25b grinding on batch/query/fold to bridge 192 -> 200+ bits!
    g_192_200 = Grinding(fold=16, batch=25, ood=0, query=24)
    for rate_exp, rlabel in [(1, "1/2"), (2, "1/4")]:
        res = solve_leanvm_whir(
            LOG_N, rate_exp, target_bits=200, log_q=192, grinding=g_192_200, ood_samples=2, max_list_0=166
        )
        assert res is not None, f"GF(2^192) 200-bit failed for rate {rlabel}"
        lvs, yr = res
        bd = estimate_whir_proof(
            lvs, yr, base_elem_bytes=8, ext_elem_bytes=24, digest_bytes=48,
            keccak_rate_bytes=104, ood_samples=2, rom_bits=200
        )
        print(format_row(
            f"2B GF192 + K384 (r={rlabel}, 200b, g=16/25/0/24)",
            bd, base_r2.l0_total_keccak_perms, "100b QROM PROVEN"
        ))

    # GF(2^256) + Keccak-256 (32B digest: 100b Grover, 85b BHT collision!) @ 200-bit RBR
    g_256_200 = Grinding(fold=0, batch=0, ood=0, query=20)
    for rate_exp, rlabel in [(1, "1/2"), (2, "1/4")]:
        res = solve_leanvm_whir(
            LOG_N, rate_exp, target_bits=200, log_q=256, grinding=g_256_200, ood_samples=1, max_list_0=166
        )
        assert res is not None
        lvs, yr = res
        bd_k256 = estimate_whir_proof(
            lvs, yr, base_elem_bytes=8, ext_elem_bytes=32, digest_bytes=32,
            keccak_rate_bytes=136, ood_samples=1, rom_bits=200
        )
        print(format_row(
            f"2B GF256 + K256 (r={rlabel}, 200b, g=0/0/0/20)",
            bd_k256, base_r2.l0_total_keccak_perms, "100b Grv / 85b BHT"
        ))
        bd_k384 = estimate_whir_proof(
            lvs, yr, base_elem_bytes=8, ext_elem_bytes=32, digest_bytes=48,
            keccak_rate_bytes=104, ood_samples=1, rom_bits=200
        )
        print(format_row(
            f"2B GF256 + K384 (r={rlabel}, 200b, g=0/0/0/20)",
            bd_k384, base_r2.l0_total_keccak_perms, "100b QROM PROVEN"
        ))

    # GF(2^256) + Keccak-384 (48B digest -> 128b BHT collision!) @ 256-bit RBR -> 128-bit QROM
    g_256_256 = Grinding(fold=10, batch=17, ood=0, query=20)
    for rate_exp, rlabel in [(1, "1/2"), (2, "1/4")]:
        res = solve_leanvm_whir(
            LOG_N, rate_exp, target_bits=256, log_q=256, grinding=g_256_256, ood_samples=2, max_list_0=166
        )
        assert res is not None
        lvs, yr = res
        bd = estimate_whir_proof(
            lvs, yr, base_elem_bytes=8, ext_elem_bytes=32, digest_bytes=48,
            keccak_rate_bytes=104, ood_samples=2, rom_bits=256
        )
        print(format_row(
            f"2B GF256 + K384 (r={rlabel}, 256b, g=10/17/0/20)",
            bd, base_r2.l0_total_keccak_perms, "128b QROM PROVEN"
        ))

    # Combined 2A+2B: Capacity-level FRS/Prime-UM + GF(2^256) + Keccak-384 at 100-bit & 128-bit QROM
    print(sep)
    for target_rbr, qrom_lbl in [(200, "100b QROM"), (256, "128b QROM")]:
        for rate_exp, rlabel in [(1, "1/2"), (2, "1/4")]:
            _, _, bd_cap_q = solve_capacity_whir(
                LOG_N, rate_exp, 64, "capacity_eps", target_bits=target_rbr, log_q=256, query_grind=20,
                eps_rel=0.05, digest_bytes=48, keccak_rate_bytes=104, ext_elem_bytes=32,
                base_elem_bytes=8, ood_samples=2, single_block_leaf=False
            )
            print(format_row(
                f"2A+2B Cap-FRS + K384 (r={rlabel}, {target_rbr}b RBR)",
                bd_cap_q, base_r2.l0_total_keccak_perms, f"{qrom_lbl} (Asymp)"
            ))
            _, _, bd_cz_q = solve_capacity_whir(
                LOG_N, rate_exp, 64, "chen_zhang", target_bits=target_rbr, log_q=256, query_grind=20,
                digest_bytes=48, keccak_rate_bytes=104, ext_elem_bytes=32,
                base_elem_bytes=8, ood_samples=2, single_block_leaf=False
            )
            print(format_row(
                f"2A+2B CZ64-FRS + K384 (r={rlabel}, {target_rbr}b RBR)",
                bd_cz_q, base_r2.l0_total_keccak_perms, f"{qrom_lbl} (CZ s=64)"
            ))

    print("\n### Table 3: Exact Chen-Zhang (STOC 2025) Finite-s Radius vs. Johnson & Capacity")
    print("| Rate rho | Unique (1-rho)/2 | Johnson 1-sqrt(rho) | Capacity 1-rho | s=4 (L*) | s=8 (L*) | s=16 (L*) | s=32 (L*) | s=64 (L*) |")
    print("|----------|------------------|---------------------|----------------|----------|----------|-----------|-----------|-----------|")
    for rate_exp in (1, 2, 3, 4):
        rho = 2.0 ** (-rate_exp)
        u = (1.0 - rho) / 2.0
        j = 1.0 - math.sqrt(rho)
        c = 1.0 - rho
        cols_s = []
        for s in (4, 8, 16, 32, 64):
            d_cz, L_cz = chen_zhang_best_radius(s, rho)
            cols_s.append(f"{d_cz:.3f} ({L_cz})")
        print(f"| 1/{1<<rate_exp:<6d} | {u:16.4f} | {j:19.4f} | {c:14.4f} | " + " | ".join(f"{x:<8s}" for x in cols_s) + " |")


if __name__ == "__main__":
    main()
