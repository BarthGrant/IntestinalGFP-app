"""Band-independent reference spectra and small exact non-negative unmixing.

Why this exists
---------------
A lambda scan on the LSM 800 does not record narrow bands.  At each step the
emission is split at one wavelength: detector Ch1 collects everything from the start
of the detection range up to the split, Ch2 everything from the split to the end
(the CZI metadata gives each channel's exact range, e.g. 400-537.5 and 537.5-650).
A reference spectrum stored as one number per such band only fits images taken with
exactly the same split points and range.

Here a component's spectrum is instead described by a smooth emission density on a
fine wavelength grid, fitted to the band values it was measured with.  The value it
would give in any other band is then the integral of that density over the band's
range, times the gain of the detector that recorded it.  The two detectors' gains
differ (and change with their voltage), so their ratio is fitted too: once for a
reference set, and again for an image whose detector gains differ from it.

Bands of an image that reach outside the wavelengths the reference was measured over
cannot be predicted and are left out of the unmixing (never extrapolated).
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import nnls

GRID_STEP_NM = 2.0
SMOOTH = 0.05          # weight of the second-difference smoothness penalty
RATIO_GRID = np.exp(np.linspace(np.log(0.2), np.log(5.0), 41))   # Ch2/Ch1 gain ratios
COVER_TOL_NM = 3.0     # a band may overhang the measured range by this much


# --------------------------------------------------------------------------- #
# Small exact NNLS for whole images
# --------------------------------------------------------------------------- #

def nnls_pixels(X: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Exact non-negative least squares for every column of X (n_bands, n_pixels).

    For up to 5 components every subset of active components is solved in closed
    form for all pixels at once; each pixel keeps the best feasible solution.  This
    is the same answer as scipy's nnls() pixel by pixel, much faster.
    """
    n_comp = refs.shape[0]
    if n_comp > 5:
        A = np.zeros((n_comp, X.shape[1]), np.float32)
        for j in np.flatnonzero(X.any(axis=0)):
            A[:, j] = nnls(refs.T, X[:, j])[0]
        return A
    R = refs.astype(np.float64)
    Xd = X.astype(np.float64)
    best = np.zeros((n_comp, X.shape[1]))
    best_err = np.einsum("ij,ij->j", Xd, Xd)            # all-zero solution
    G_all = R @ R.T
    B_all = R @ Xd                                      # (n_comp, n_pix)
    for k in range(1, n_comp + 1):
        for S in itertools.combinations(range(n_comp), k):
            S = list(S)
            G = G_all[np.ix_(S, S)]
            if np.linalg.cond(G) > 1e12:
                continue
            coef = np.linalg.solve(G, B_all[S])          # (k, n_pix)
            feas = (coef >= 0).all(axis=0)
            if not feas.any():
                continue
            # ||x - R_S^T c||^2 = x.x - 2 c.b + c G c
            err = best_err.copy()
            e = (np.einsum("ij,ij->j", Xd, Xd) - 2 * np.einsum("ij,ij->j", coef, B_all[S])
                 + np.einsum("ij,ik,kj->j", coef, G, coef))
            upd = feas & (e < best_err - 1e-12)
            if upd.any():
                best[:, upd] = 0.0
                best[np.ix_(S, np.flatnonzero(upd))] = coef[:, upd]
                best_err = np.where(upd, e, best_err)
    return best.astype(np.float32)


# --------------------------------------------------------------------------- #
# Band geometry
# --------------------------------------------------------------------------- #

def band_matrix(ranges, grid_edges: np.ndarray) -> np.ndarray:
    """(n_bands, n_cells): fraction of each grid cell inside each band's range."""
    lo, hi = grid_edges[:-1], grid_edges[1:]
    M = np.zeros((len(ranges), len(lo)))
    for i, (a, b) in enumerate(ranges):
        a, b = float(a), float(b)
        if b <= a:
            continue
        M[i] = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0, None) / (hi - lo)
    return M


def _detector_gains(detectors, ratio) -> np.ndarray:
    """Per-band gain: 1 for the first detector, ``ratio`` for the second.
    (Bands of any further detector are scaled like the second.)"""
    dets = list(detectors)
    first = min(dets) if dets else 1
    return np.array([1.0 if d == first else float(ratio) for d in dets])


def _second_difference(n: int) -> np.ndarray:
    D = np.zeros((max(n - 2, 0), n))
    for i in range(n - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    return D


# --------------------------------------------------------------------------- #
# Fitting and predicting
# --------------------------------------------------------------------------- #

class SpectralModel:
    """Smooth emission densities for several components, fitted to band values
    measured over known wavelength ranges, with the detectors' gain ratio."""

    def __init__(self, names, densities, grid_edges, ratio, coverage, fit_error=None):
        self.names = list(names)
        self.densities = np.asarray(densities, float)     # (n_comp, n_cells)
        self.grid_edges = np.asarray(grid_edges, float)
        self.ratio = float(ratio)                           # Ch2/Ch1 gain at the reference
        self.coverage = tuple(float(x) for x in coverage)   # (lo, hi) nm
        self.fit_error = fit_error or {}

    # ------------------------------------------------------------------ #
    @classmethod
    def fit(cls, names, values, ranges, detectors, ratio=None):
        """Fit densities to band ``values`` (n_comp, n_bands) measured over ``ranges``.

        The gain ratio is shared by all components; it is chosen (from 0.2 to 5) to
        give the best joint fit unless ``ratio`` is given.
        """
        values = np.atleast_2d(np.asarray(values, float))
        ranges = [(float(a), float(b)) for a, b in ranges]
        lo = min(a for a, _ in ranges)
        hi = max(b for _, b in ranges)
        edges = np.arange(lo, hi + GRID_STEP_NM, GRID_STEP_NM)
        if edges[-1] < hi:
            edges = np.append(edges, hi)
        M = band_matrix(ranges, edges)
        D = _second_difference(M.shape[1])
        best = None
        for r in ([ratio] if ratio is not None else RATIO_GRID):
            A = _detector_gains(detectors, r)[:, None] * M
            dens, err = [], 0.0
            for v in values:
                scale = np.abs(v).sum() or 1.0
                lam = SMOOTH * np.linalg.norm(A) / max(np.linalg.norm(D), 1e-12)
                Aa = np.vstack([A, lam * D])
                ba = np.concatenate([v / scale, np.zeros(D.shape[0])])
                s, _ = nnls(Aa, ba, maxiter=5000)
                dens.append(s * scale)
                err += float(np.sum((A @ s - v / scale) ** 2))
            if best is None or err < best[0] - 1e-15:
                best = (err, r, np.array(dens))
        err, r, dens = best
        if ratio is None and len(set(detectors)) > 1:
            # refine the gain ratio continuously around the best grid value
            from scipy.optimize import minimize_scalar
            gi = int(np.argmin(np.abs(np.log(RATIO_GRID) - np.log(r))))
            rlo = np.log(RATIO_GRID[max(gi - 1, 0)])
            rhi = np.log(RATIO_GRID[min(gi + 1, len(RATIO_GRID) - 1)])

            def cost(logr):
                return cls.fit(names, values, ranges, detectors, ratio=float(np.exp(logr)))._err

            res = minimize_scalar(cost, bounds=(rlo, rhi), method="bounded",
                                  options={"xatol": 1e-4})
            if res.fun < err:
                return cls.fit(names, values, ranges, detectors, ratio=float(np.exp(res.x)))
        A = _detector_gains(detectors, r)[:, None] * M
        rel = {n: float(np.linalg.norm(A @ d - v) / max(np.linalg.norm(v), 1e-12))
               for n, d, v in zip(names, dens, values)}
        obj = cls(names, dens, edges, r, (lo, hi), rel)
        obj._err = err
        return obj

    # ------------------------------------------------------------------ #
    def covered(self, ranges) -> np.ndarray:
        lo, hi = self.coverage
        return np.array([(a >= lo - COVER_TOL_NM) and (b <= hi + COVER_TOL_NM) and (b > a)
                         for a, b in ranges], bool)

    def predict(self, ranges, detectors, ratio=None) -> np.ndarray:
        """Band values (n_comp, n_bands) each component would give in these bands,
        each row normalised to sum 1 over the bands given."""
        M = band_matrix(ranges, self.grid_edges)
        A = _detector_gains(detectors, self.ratio if ratio is None else ratio)[:, None] * M
        P = self.densities @ A.T
        s = P.sum(axis=1, keepdims=True)
        return P / np.where(s > 0, s, 1.0)

    def fit_ratio_to_image(self, stack, ranges, detectors, n_pixels=20000, seed=0):
        """Detector gain ratio that best explains an image's brightest pixels.

        Unmixing is sensitive to this ratio (a few per cent off biases the
        abundances), so a coarse search is refined by a bounded continuous search on
        the total squared residual.  Returns (ratio, relative residual)."""
        from scipy.optimize import minimize_scalar
        X = stack.reshape(stack.shape[0], -1)
        tot = X.sum(axis=0)
        k = min(n_pixels, tot.size)
        idx = np.argpartition(tot, -k)[-k:]
        Xs = X[:, idx].astype(np.float64)
        norm = float(np.sum(Xs * Xs)) or 1.0

        def cost(logr):
            R = self.predict(ranges, detectors, ratio=float(np.exp(logr)))
            A = nnls_pixels(Xs, R)
            E = Xs - R.T @ A
            return float(np.sum(E * E)) / norm

        grid = np.log(RATIO_GRID)
        costs = [cost(g) for g in grid]
        i = int(np.argmin(costs))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        if hi > lo:
            res = minimize_scalar(cost, bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-4})
            best = (float(np.exp(res.x)), float(np.sqrt(res.fun)))
        else:
            best = (float(np.exp(grid[i])), float(np.sqrt(costs[i])))
        return best

    # ------------------------------------------------------------------ #
    def to_json(self) -> dict:
        return {"names": self.names, "grid_edges_nm": [round(x, 3) for x in self.grid_edges],
                "densities": [[float(x) for x in d] for d in self.densities],
                "detector_ratio": self.ratio, "coverage_nm": list(self.coverage),
                "fit_error": self.fit_error}

    @classmethod
    def from_json(cls, d: dict) -> "SpectralModel":
        return cls(d["names"], d["densities"], d["grid_edges_nm"], d["detector_ratio"],
                   d["coverage_nm"], d.get("fit_error", {}))
