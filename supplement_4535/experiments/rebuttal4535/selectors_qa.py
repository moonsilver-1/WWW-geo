"""Six-unit support selectors for a fixed, model-generated draft.

Runtime dependency: NumPy. No learned parameters or gold answers are needed.
Query the draft's mean token log-probability at train_states() only, holding
the exact encoded draft and its token count fixed. Example for a single page:

    ids = train_states(32, seed=0)
    support = {i: score_draft(state_bits(i)) for i in ids}
    choices = select_evidence(support, n_tokens, budget=32, seed=0)
    keep = choices["pairwise"]["top2"]  # zero-based unit indices

State 0 is empty, 63 is full, and state 32 keeps only the first unit.
The full-state choice is a ranking of predicted single-unit removal effects.
Keeping two units takes the top two of that ranking, without a second fit.
This is distinct from predicting which two-unit subset maximizes support.

evaluate_cube() separately measures held-out removal-effect agreement for
complete 64-state cubes. Full-state labels, eligibility and tie-averaged
retention are never used to train or choose the QA selectors.
"""
from collections.abc import Mapping
from functools import lru_cache
from itertools import combinations
from math import comb
from operator import index

import numpy as np


_ALPHAS = np.array([0.01, 0.1, 1.0, 10.0])
_LASSO_ALPHA = 0.01
_TOL = 1e-10
_IDS = np.arange(64)
_WEIGHTS = 1 << np.arange(5, -1, -1)
_BITS = ((_IDS[:, None] & _WEIGHTS) > 0).astype(float)
_X = 2 * _BITS - 1
_I, _J = np.array(list(combinations(range(6), 2))).T
_DESIGN = np.column_stack((_X, _X[:, _I] * _X[:, _J]))
_PAIR_IDS = _WEIGHTS[_I] + _WEIGHTS[_J]
_PLUS = _IDS[:, None] | _WEIGHTS
_MINUS = _IDS[:, None] & ~_WEIGHTS


def state_bits(i):
    """Return the six 0/1 entries of state i, first unit most significant."""
    i = index(i)
    if not 0 <= i < 64:
        raise ValueError("state index must be in 0..63")
    return _BITS[i].astype(int).tolist()


def train_states(budget=32, seed=0):
    """Return sorted state IDs with both endpoints and B-2 distinct interiors."""
    budget, seed = index(budget), index(seed)
    if not 4 <= budget <= 63:
        raise ValueError("four folds and a held-out set require budget in 4..63")
    interior = np.random.default_rng(seed).choice(_IDS[1:63], budget-2, replace=False)
    return [0, *np.sort(interior).tolist(), 63]


def _read(support, ids):
    # Read only requested scores, including for a mapping with lazy values.
    if isinstance(support, Mapping):
        scores = [support[i] if i in support else support[str(i)] for i in ids]
    elif len(support) == 64:
        scores = [support[i] for i in ids]
    elif len(support) == len(ids):
        scores = support
    else:
        raise ValueError(f"expected {len(ids)} scores in training order or a full 64-state cube")
    y = np.asarray(scores, dtype=float)
    if y.shape != (len(ids),) or not np.isfinite(y).all() or np.any(y > 0):
        raise ValueError("expected finite, nonpositive mean token log-probabilities")
    return y


def _effects(y):
    return (y[_PLUS] - y[_MINUS]) / 2


def _ridge_operators(design, tr, va):
    """Linear maps from training responses to predictions, with a free intercept."""
    z = design[tr]
    center = z.mean(axis=0)
    u, s, vt = np.linalg.svd(z-center, full_matrices=False)
    scale = s / (s*s + _ALPHAS[:, None])
    return (((design[va] - center) @ vt.T) * scale[:, None, :]) @ u.T + 1 / len(tr)


@lru_cache(maxsize=128)
def _ridge_plan(ids, degree):
    # Match sklearn KFold(4, shuffle=True, random_state=20261008), including
    # sorting the fold indices and allocating surplus rows to the first folds.
    train = np.array(ids)
    design = _X if degree == 1 else _DESIGN
    shuffled = np.random.RandomState(20261008).permutation(len(train))
    folds = []
    for va in np.array_split(shuffled, 4):
        va = np.sort(va)
        tr = np.setdiff1d(np.arange(len(train)), va)
        folds.append((tr, va, _ridge_operators(design, train[tr], train[va])))
    return folds, _ridge_operators(design, train, _IDS)


def _ridge(y, ids, degree):
    folds, full = _ridge_plan(ids, degree)
    # A fixed shift improves numerical stability without using held-out data.
    centered = y - y[0]
    losses = np.zeros(len(_ALPHAS))
    for tr, va, ops in folds:
        losses += np.square(ops @ centered[tr] - centered[va]).mean(axis=1)
    best = int(losses.argmin())
    pred = full[best] @ centered + y[0]
    return _effects(pred), pred, float(_ALPHAS[best])


def _contextcite(y, train, n_tokens):
    """Lasso on logit P(sequence), alpha=.01 and unpenalized intercept.

    Cyclic coordinate descent uses the six-column centered Gram matrix.
    Exact zero log probabilities are capped at one machine epsilon below
    probability one to handle a saturated reader's finite-precision score.
    """
    n_tokens = index(n_tokens)
    if n_tokens <= 0:
        raise ValueError("n_tokens must be a positive integer")
    lp = np.minimum(y * n_tokens, -np.finfo(float).eps)
    tau = lp - np.log(-np.expm1(lp))
    coef = np.zeros(6)
    if np.ptp(tau) == 0:
        return coef, np.full(64, y[0]), _LASSO_ALPHA
    design = _BITS[train]
    center = design.mean(axis=0)
    z, t = design-center, tau-tau.mean()
    gram, rhs = z.T @ z, z.T @ t
    penalty = _LASSO_ALPHA * len(train)
    for _ in range(20000):
        max_change = 0.
        for j in range(6):
            old = coef[j]
            r = rhs[j] - gram[j] @ coef + gram[j, j] * old
            coef[j] = (max(r-penalty, 0.) + min(r+penalty, 0.)) / gram[j, j]
            max_change = max(max_change, abs(old-coef[j]))
        if max_change == 0. or max_change < 1e-8 * np.max(np.abs(coef)):
            residual = t - z @ coef
            dual_norm = np.max(np.abs(z.T @ residual))
            scale = penalty / dual_norm if dual_norm > penalty else 1.
            gap = (0.5 * (1 + scale**2) * (residual @ residual)
                   + penalty * np.abs(coef).sum() - scale * (t @ residual))
            if gap <= 1e-8 * (t @ t):
                break
    else:
        raise ArithmeticError("ContextCite Lasso failed to converge")
    logits = tau.mean() + (_BITS - center) @ coef
    return coef, -np.logaddexp(0., -logits) / n_tokens, _LASSO_ALPHA


def _kernelshap(y, train):
    """Weighted interior coalitions with exact empty and full constraints."""
    z = _BITS[train[1:-1]]
    weights = np.array([5 / (comb(6, k) * k * (6-k))
                        for k in z.sum(axis=1).astype(int)])
    gram = z.T @ (weights[:, None] * z)
    rhs = z.T @ (weights * (y[1:-1] - y[0]))
    kkt = np.block([[gram, np.ones((6, 1))], [np.ones((1, 6)), np.zeros((1, 1))]])
    coef = np.linalg.lstsq(kkt, np.r_[rhs, y[-1]-y[0]], rcond=None)[0][:6]
    return coef, y[0] + _BITS @ coef, None


def _fits(y, n_tokens, ids):
    """Input y contains exactly the training vector, even in offline evaluation."""
    train = np.asarray(ids)
    return {
        "contextcite": _contextcite(y, train, n_tokens),
        "additive": _ridge(y, ids, 1),
        "pairwise": _ridge(y, ids, 2),
        "kernelshap": _kernelshap(y, train),
        "random": (np.zeros(6), None, None),
    }


def select_evidence(support, n_tokens, budget=32, seed=0, *, tie_seed=None):
    """Rank all six units using only the shared training states.

    support is a B-vector in train_states order, a 64-vector, or an ID→score
    mapping (integer or decimal-string keys). Values are mean log-probs in
    natural units, not logits or sums. n_tokens counts the same scored span.
    Returns JSON-ready entries keyed by method. top1 and top2 contain zero-
    based unit indices, in rank order. Scores are in method-native units:
    logit coefficients for ContextCite, Shapley contributions for KernelSHAP,
    half-differences for ridge, and zero for the uniform baseline. A seeded
    uniform permutation breaks ties without relying on unit position. Pass a
    fixed page-specific integer tie_seed when reusing the same split seed
    across pages. This changes only the random baseline and tied choices.
    """
    ids = tuple(train_states(budget, seed))
    fits = _fits(_read(support, ids), n_tokens, ids)
    tie_seed = seed if tie_seed is None else tie_seed
    permutation = np.random.default_rng([index(tie_seed), 4535]).permutation(6)
    results = {}
    for method, (scores, _, alpha) in fits.items():
        full = scores[63] if scores.ndim == 2 else scores
        order, remaining = [], permutation
        for _ in range(2):
            tied = full[remaining] >= full[remaining].max() - _TOL
            pick = remaining[tied][0]
            order.append(int(pick))
            remaining = remaining[remaining != pick]
        results[method] = dict(scores=full.tolist(), top1=order[:1], top2=order, alpha=alpha)
    return results


def _metrics(y, effects, test, eligible, scores, pred):
    """Average tied winners and tied top-two sets analytically on held-out states."""
    count = int(len(eligible))
    result = dict(selection_accuracy=None, normalized_regret=None, top2_support=None,
                  n_test_states=len(test), n_eligible_states=count, n_valid_decisions=count,
                  n_abstentions=0, decision_coverage=1. if count else None)
    var = float(y.var())
    if pred is not None:
        result["prediction_nmse"] = (
            float(np.square(y[test] - pred[test]).mean() / var) if var > 1e-12 else None)
    if not count:
        return result
    present = _BITS[eligible] > 0
    ranks = np.where(present, np.broadcast_to(scores, (64, 6))[eligible], -np.inf)
    chosen = ranks >= ranks.max(axis=1, keepdims=True) - _TOL
    weights = chosen / chosen.sum(axis=1, keepdims=True)
    target = effects[eligible]
    best = np.where(present, target, -np.inf).max(axis=1)
    correct = target >= best[:, None] - _TOL
    result["selection_accuracy"] = float((weights * correct).sum(axis=1).mean())
    sd = np.sqrt(var)
    result["normalized_regret"] = float(((best[:, None] - target) * weights).sum(axis=1).mean() / sd)
    sums = ranks[:, _I] + ranks[:, _J]
    pairs = sums >= sums.max(axis=1, keepdims=True) - _TOL
    retained = (pairs / pairs.sum(axis=1, keepdims=True)) @ y[_PAIR_IDS]
    result["top2_support"] = float((retained.mean() - y[0]) / sd)
    return result


def evaluate_cube(support, n_tokens, budgets=(16, 32, 48), seeds=range(20)):
    """Return one legacy-style record per (budget, seed) on a complete cube.

    The split is shared across methods. Scoring uses held-out states with at
    least two present units and a positive best half-effect (>1e-12). Missing
    eligible states yield None. Random selection and predicted ties receive
    exact expected credit. The optional comparator named affine is the
    original least-squares baseline, distinct from additive ridge. Both ridge
    methods always use a free intercept (the five later readers' convention).
    Average defined seeds within each page before aggregating across pages.
    """
    y = _read(support, range(64))
    truth = _effects(y)
    valid = ((_BITS.sum(axis=1) >= 2) &
             (np.where(_BITS > 0, truth, -np.inf).max(axis=1) > 1e-12))
    rows = []
    seeds = tuple(seeds)
    for budget in budgets:
        for seed in seeds:
            ids = tuple(train_states(budget, seed))
            train = np.array(ids)
            test = np.setdiff1d(_IDS, train)
            fits = _fits(y[train], n_tokens, ids)
            affine = np.column_stack((np.ones(64), _X))
            coef = np.linalg.lstsq(affine[train], y[train], rcond=None)[0]
            fits["affine"] = (coef[1:], affine @ coef, None)
            eligible = test[valid[test]]
            methods = {m: _metrics(y, truth, test, eligible, s, pred)
                       for m, (s, pred, _) in fits.items()}
            rows.append(dict(budget=int(budget), seed=int(seed), train_states=list(ids),
                             test_states=test.tolist(), ridge_alpha=fits["pairwise"][2],
                             additive_alpha=fits["additive"][2], methods=methods))
    return rows
