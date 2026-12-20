"""One six-variable J04 step on the winning conformer only."""

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def refine(seed, score):
    """Rotate around the heavy-atom centroid and translate in the template frame."""
    start = seed.astype(np.float64)
    center = start.mean(0)
    centered = start - center

    def pose(x):
        if not np.any(x):
            return start
        rotation = Rotation.from_rotvec(x[:3]).as_matrix()
        return centered @ rotation.T + center + x[3:]

    initial = score(start)
    if not np.isfinite(initial):
        raise FloatingPointError("Nonfinite starting score")
    # J04 uses SciPy 1.18.1 defaults, including forward differences at 1e-8.
    fit = minimize(lambda x: -score(pose(x)), np.zeros(6), method="L-BFGS-B")
    if not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
        raise FloatingPointError("Nonfinite optimizer result")
    final = pose(fit.x)
    value = score(final)
    if not np.isfinite(value) or not np.isfinite(final).all():
        raise FloatingPointError("Nonfinite final score or coordinates")

    # Retain finite, nonconverged output with an explicit status, as in J04.
    trace = dict(status="ok" if fit.success else "nonconverged",
                 optimizer="L-BFGS-B", scipy=scipy.__version__, message=str(fit.message),
                 success=bool(fit.success), nit=int(fit.nit), nfev=int(fit.nfev),
                 S0_double=initial, S_after=value, dS=value - initial, x_opt=fit.x.tolist(),
                 rot_deg=float(np.degrees(np.linalg.norm(fit.x[:3]))),
                 trans_A=float(np.linalg.norm(fit.x[3:])),
                 displacement=float(np.sqrt(((final - start)**2).sum(1).mean())),
                 fun_equals_minus_S_after=bool(fit.fun == -value))
    return final, trace
