"""Counterfactual explanations (CFEs) for kernel k-means.

Given a factual point ``y`` assigned to a source cluster, find the closest point
(in feature space) that gets reassigned to a chosen target cluster. Two knobs:

    eps  in [0, 1]  plausibility: 0 sits on the decision boundary (max proximity),
                    1 pushes fully toward the target cluster (max plausibility).
    mask in {0,1}^d actionability: 1 = feature may change, 0 = frozen at y.

The constraint set, the constant c_eps, cluster assignment, the SLSQP solve and
the multi-cluster search are shared in the base class. Each kernel subclass only
supplies its kernel function plus whatever simplification it admits:

    Linear, Cosine   -> closed form (override ``_solve_pair``)
    RBF, Laplacian   -> distance objective + log-domain constraint
    Polynomial       -> nothing extra; the generic objective/constraint suffice
"""

import numpy as np
from scipy.optimize import minimize


class KernelKMeansCFE:
    """Base CFE generator. Subclass and implement ``_pair``."""

    def __init__(self, X, labels):
        self.X = np.asarray(X, dtype=float)
        self.labels = np.asarray(labels)
        self.clusters = {c: np.where(self.labels == c)[0]
                         for c in np.unique(self.labels)}
        self._within_cache = {}

    # --- kernel: override this ------------------------------------------
    def _pair(self, A, B):
        """Kernel matrix between rows of A and rows of B -> (len(A), len(B))."""
        raise NotImplementedError

    def k(self, a, b):
        return float(self._pair(a[None, :], b[None, :])[0, 0])

    # --- constraint-set building blocks ---------------------------------
    def _kbar(self, z, c):
        """Mean kernel similarity between z and cluster c (Eq. kbar)."""
        return self._pair(z[None, :], self.X[self.clusters[c]]).mean()

    def _within(self, c):
        """Mean within-cluster similarity (1/|C|^2) sum k(x_j, x_l), cached."""
        if c not in self._within_cache:
            idx = self.clusters[c]
            self._within_cache[c] = self._pair(self.X[idx], self.X[idx]).mean()
        return self._within_cache[c]

    def _center_dist_sq(self, s, t):
        """||m_s - m_t||^2 in feature space (Eq. center_distance)."""
        cross = self._pair(self.X[self.clusters[s]],
                           self.X[self.clusters[t]]).mean()
        return self._within(s) + self._within(t) - 2 * cross

    def _c_eps(self, s, t, eps):
        d_eps = eps * self._center_dist_sq(s, t)
        return 0.5 * (self._within(s) - self._within(t) - d_eps)

    # --- objective & constraint: override per kernel as needed ----------
    def _objective(self, z, y):
        """Generic J(z) = k(z, z) - 2 k(y, z) (Eq. kernel_objective)."""
        return self.k(z, z) - 2 * self.k(y, z)

    def _constraint(self, z, s, t, c_eps):
        """Generic g(z) = kbar_t(z) - kbar_s(z) + c_eps = 0."""
        return self._kbar(z, t) - self._kbar(z, s) + c_eps

    # --- log-domain constraint (only for exponential kernels) -----------
    def _E(self, z, Xc):
        """Exponent of an exp-kernel between z and rows of Xc. Override."""
        raise NotImplementedError

    def _log_kbar(self, z, c):
        """log kbar_C(z) via the log-sum-exp trick (numerically stable)."""
        E = self._E(z, self.X[self.clusters[c]])
        m = E.max()
        return m + np.log(np.exp(E - m).sum()) - np.log(len(E))

    def _log_constraint(self, z, s, t, c_eps):
        ls, lt = self._log_kbar(z, s), self._log_kbar(z, t)
        if c_eps >= 0:
            log_c = np.log(c_eps) if c_eps > 0 else -np.inf
            return ls - np.logaddexp(lt, log_c)
        return lt - np.logaddexp(ls, np.log(-c_eps))

    # --- cluster assignment ---------------------------------------------
    def assign(self, z, exclude=()):
        """Nearest cluster in feature space; ``exclude`` skips clusters."""
        cands = [c for c in self.clusters if c not in exclude]
        kzz = self.k(z, z)
        dists = {c: kzz - 2 * self._kbar(z, c) + self._within(c) for c in cands}
        return min(dists, key=dists.get)

    # --- single source->target solve (override for closed form) ---------
    def _solve_pair(self, y, s, t, eps, mask):
        c_eps = self._c_eps(s, t, eps)
        act = np.where(mask == 1)[0]

        def expand(zf):                 # scatter actionable coords back into y
            z = y.copy()
            z[act] = zf
            return z

        res = minimize(
            fun=lambda zf: self._objective(expand(zf), y),
            x0=y[act].copy(),
            method="SLSQP",
            constraints=[{"type": "eq",
                          "fun": lambda zf: self._constraint(expand(zf), s, t, c_eps)}],
        )
        return expand(res.x)


    def _summary(self, y, z, source, target, eps):
        """Package a CFE and its quality metrics into a dict."""
        feat_sq = self.k(y, y) + self.k(z, z) - 2 * self.k(y, z)   # ||phi(y)-phi(z)||^2
        c_eps = self._c_eps(source, target, eps)
        violation = self._kbar(z, target) - self._kbar(z, source) + c_eps  # generic g(z)
        return {
            "original": y.copy(),
            "counterfactual": z,
            "input_distance": float(np.linalg.norm(y - z)),
            "feature_space_distance": float(np.sqrt(max(0.0, feat_sq))),
            "predicted_correctly": bool(self.assign(z) == target),
            "constraint_violation": float(abs(violation)),
        }



    # --- public API: Algorithm 1 (multi-cluster search) -----------------
    def generate(self, y, target, eps=0.0, mask=None):
        """Return a CFE for factual ``y`` reassigned to ``target``.

        Handles the two-cluster case (loop runs once) and the multi-cluster
        case, hopping through intermediate clusters until ``target`` is reached.
        """
        y = np.asarray(y, dtype=float)
        mask = np.ones(y.shape[0], int) if mask is None else np.asarray(mask, int)

        z = y.copy()
        current = self.assign(z)
        visited = set()
        source = current                                # source cluster of the last solve
        while current != target:
            visited.add(current)
            source = current
            z = self._solve_pair(z, current, target, eps, mask)
            current = self.assign(z, exclude=visited)   # nearest unvisited cluster
        return self._summary(y, z, source, target, eps)
        

class LinearCFE(KernelKMeansCFE):
    """k(a, b) = a . b  (feature space = input space; closed form)."""

    def _pair(self, A, B):
        return A @ B.T

    def _center(self, c):
        return self.X[self.clusters[c]].mean(0)

    def _solve_pair(self, y, s, t, eps, mask):
        c_eps = self._c_eps(s, t, eps)
        v = self._center(s) - self._center(t)          # boundary normal m_s - m_t
        act = np.where(mask == 1)[0]
        fix = np.where(mask == 0)[0]
        v_f, y_f = v[act], y[act]
        rhs = c_eps - y[fix] @ v[fix]
        z_f = y_f - ((y_f @ v_f - rhs) / (v_f @ v_f)) * v_f   # orthogonal projection
        z = y.copy()
        z[act] = z_f
        return z


class CosineCFE(KernelKMeansCFE):
    """k(a, b) = (a . b) / (||a|| ||b||); closed form on the unit sphere."""

    def __init__(self, X, labels):
        super().__init__(self._unit(np.asarray(X, float)), labels)  # store normalised X

    @staticmethod
    def _unit(X):
        """Row-normalise, treating zero rows as-is."""
        n = np.linalg.norm(X, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return X / n

    def _pair(self, A, B):
        return self._unit(A) @ self._unit(B).T

    def _center(self, c):
        return self.X[self.clusters[c]].mean(0)

    def _solve_pair(self, y, s, t, eps, mask):
        c_eps = self._c_eps(s, t, eps)
        yn = y / np.linalg.norm(y)                     # normalised factual (tilde y)
        v = self._center(s) - self._center(t)
        act = np.where(mask == 1)[0]
        fix = np.where(mask == 0)[0]

        v_f, y_f, y_fix = v[act], yn[act], yn[fix]
        v_f_norm = np.linalg.norm(v_f)
        v_hat = v_f / v_f_norm
        R2 = 1.0 - y_fix @ y_fix                        # radius^2 of the sub-sphere

        # component along the boundary normal: fixes the constraint
        z_par = ((c_eps - y_fix @ v[fix]) / v_f_norm) * v_hat
        remaining = np.sqrt(max(0.0, R2 - z_par @ z_par))

        # orthogonal component: stay as close to the factual as the radius allows
        y_perp = y_f - (y_f @ v_hat) * v_hat
        y_perp_norm = np.linalg.norm(y_perp)
        if y_perp_norm > 0:
            perp = y_perp / y_perp_norm
        else:                                          # factual lies along v_hat
            basis = np.zeros_like(v_hat)
            basis[np.argmin(np.abs(v_hat))] = 1.0
            perp = basis - (basis @ v_hat) * v_hat
            perp /= np.linalg.norm(perp)
        z_perp = remaining * perp

        z_tilde = yn.copy()
        z_tilde[act] = z_par + z_perp
        z_tilde[fix] = y_fix
        return np.linalg.norm(y) * z_tilde             # restore factual magnitude

class RBFCFE(KernelKMeansCFE):
    """k(a, b) = exp(-gamma ||a - b||^2); objective reduces to squared L2."""

    def __init__(self, X, labels, gamma=1.0):
        super().__init__(X, labels)
        self.gamma = gamma

    def _pair(self, A, B):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-self.gamma * d2)

    def _E(self, z, Xc):
        return -self.gamma * ((Xc - z) ** 2).sum(1)

    def _objective(self, z, y):
        return np.sum((y - z) ** 2)                    # max k(y,z) <=> min ||y-z||^2

    def _constraint(self, z, s, t, c_eps):
        return self._log_constraint(z, s, t, c_eps)


class LaplacianCFE(KernelKMeansCFE):
    """k(a, b) = exp(-gamma ||a - b||_1); LogCosh surrogate for the L1 objective."""

    def __init__(self, X, labels, gamma=1.0):
        super().__init__(X, labels)
        self.gamma = gamma

    def _pair(self, A, B):
        d1 = np.abs(A[:, None, :] - B[None, :, :]).sum(-1)
        return np.exp(-self.gamma * d1)

    def _E(self, z, Xc):
        return -self.gamma * np.abs(Xc - z).sum(1)

    def _objective(self, z, y):
        d = np.abs(y - z)
        return np.sum(d + np.logaddexp(0.0, -2.0 * d) - np.log(2.0))

    def _constraint(self, z, s, t, c_eps):
        return self._log_constraint(z, s, t, c_eps)


class PolynomialCFE(KernelKMeansCFE):
    """k(a, b) = (gamma (a . b) + c0)^degree; no simplification, generic solve."""

    def __init__(self, X, labels, gamma=1.0, c0=1.0, degree=3):
        super().__init__(X, labels)
        self.gamma, self.c0, self.degree = gamma, c0, degree

    def _pair(self, A, B):
        return (self.gamma * (A @ B.T) + self.c0) ** self.degree


KERNELS = {
    "linear": LinearCFE,
    "cosine": CosineCFE,
    "rbf": RBFCFE,
    "laplacian": LaplacianCFE,
    "polynomial": PolynomialCFE,
}

class KernelCFE:
    """Public entry point: choose the kernel by name, forget the subclass.

        cfe = KernelCFE(X, labels, kernel="rbf", gamma=0.5)
        z = cfe.generate(y, target=1, eps=0.3, mask=[1, 1, 0])

    Extra keyword arguments go straight to the chosen kernel (e.g. ``gamma``
    for rbf/laplacian; ``gamma``, ``c0``, ``degree`` for polynomial). The
    underlying model is available as ``.model`` for its other methods.
    """

    def __init__(self, X, labels, kernel="rbf", **kwargs):
        if kernel not in KERNELS:
            raise ValueError(f"Unsupported kernel {kernel} \nSupported kernels from {sorted(KERNELS)}")
        self.kernel = kernel
        self.X = np.asarray(X, dtype=float)
        self.model = KERNELS[kernel](X, labels, **kwargs)

    def generate(self, y, target, eps=0.0, mask=None):
        return self.model.generate(y, target, eps=eps, mask=mask)

    def generate_cluster(self, source, target, eps=0.0, mask=None):
        """CFEs for every point in ``source``, each reassigned to ``target``."""
        idx = self.model.clusters[source]
        return [self.generate(self.X[i], target, eps=eps, mask=mask) for i in idx]
