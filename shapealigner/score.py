"""Score a placed pose by its overlap with the template, in shape and in color.

Both halves work the same way. Put a Gaussian on each atom, or on each color feature,
and take the overlap of the two clouds relative to their combined size. That ratio is a
Tanimoto: 1 means the clouds coincide, 0 means they miss entirely.

The overlap integral of two Gaussians is a closed formula, so this is arithmetic on
distances, with no grid and no sampling. Scoring ranks poses; it never moves one.
"""
from __future__ import annotations

import numpy as np

# Gaussian widths, as the exponent coefficient. KAPPA is the constant that matches a
# Gaussian to a hard sphere of the given radius on volume. Shape uses a carbon-sized
# 1.7 A sphere; color features use a tighter 1.0 A, a pharmacophore being a point
# rather than a volume.
KAPPA = 2.41799
SHAPE_ALPHA = KAPPA / (1.7 ** 2)
COLOR_ALPHA = KAPPA / (1.0 ** 2)


def _tanimoto(P, Q, alpha):
    """Gaussian-overlap Tanimoto between two clouds of points."""
    def overlap(X, Y):
        d2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
        return float(np.exp(-0.5 * alpha * d2).sum())
    ab = overlap(P, Q)
    return ab / (overlap(P, P) + overlap(Q, Q) - ab + 1e-12)


def shape_tanimoto(X, Y):
    """Shape overlap between a posed query and the template, one bump per atom."""
    return _tanimoto(X, Y, SHAPE_ALPHA)


def feature_positions(A, channels, coords):
    """Where each color feature sits, grouped by role.

    A feature's position is the mean of the atoms that make it up, which is why A
    spreads its weight evenly over them.
    """
    if A.shape[0] == 0:
        return [np.zeros((0, 3)) for _ in range(5)]
    P = A @ coords
    return [P[channels == c] for c in range(5)]


def color_tanimoto(query_features, template_features):
    """Color overlap: the mean Tanimoto over the roles both molecules have.

    A role absent from either molecule is skipped rather than scored zero. Scoring it
    zero would penalize a molecule for lacking a group the template also lacks.
    """
    scores = []
    for c in range(5):
        if len(query_features[c]) and len(template_features[c]):
            scores.append(_tanimoto(query_features[c], template_features[c], COLOR_ALPHA))
    return float(np.mean(scores)) if scores else 0.0


def shape_and_color_score(posed_coords, template_coords,
                           query_A, query_channels, template_features,
                           color_weight=0.5):
    """The number a pose is chosen on: shape overlap plus weighted color overlap.

    Raising color_weight favors poses that put the right chemistry in the right place
    even at some cost in shape overlap; lowering it does the reverse.
    """
    shape = shape_tanimoto(posed_coords, template_coords)
    color = color_tanimoto(
        feature_positions(query_A, query_channels, posed_coords), template_features)
    return float(shape + color_weight * color)
