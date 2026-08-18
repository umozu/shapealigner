"""Superpose the query onto the template, given a set of matched atom pairs.

There is no search here and nothing to tune. Once the correspondence is fixed, the
rotation and translation that best superpose those pairs follow in closed form from the
Kabsch construction, solved through a singular value decomposition, computed once and
applied once.

The query moves as a rigid body. Its bond lengths, angles and torsions are exactly what
they were before; only its position and orientation change.
"""
from __future__ import annotations

import numpy as np
import torch


def centred_coordinates(template_mol, query_mol):
    """Coordinates of both molecules, each shifted to put its centroid at the origin.

    Working from a common origin keeps the numbers small and the superposition well
    conditioned. The shift cancels out of every distance computed here, and the caller
    adds the template centroid back to recover absolute coordinates.
    """
    t_elements = [a.GetSymbol() for a in template_mol.GetAtoms()]
    q_elements = [a.GetSymbol() for a in query_mol.GetAtoms()]
    t = np.asarray(template_mol.GetConformer(0).GetPositions(), dtype=np.float64)
    q = np.asarray(query_mol.GetConformer(0).GetPositions(), dtype=np.float64)
    t = t - t.mean(axis=0)
    q = q - q.mean(axis=0)
    return t, q, t_elements, q_elements


def kabsch(x: torch.Tensor, y: torch.Tensor, P: torch.Tensor, eps: float = 1e-9):
    """The rotation and translation that best superpose the matched pairs.

    x holds the query coordinates, y the template coordinates, and P marks the pairs:
    P[i, j] is 1 when query atom i is matched to template atom j and 0 otherwise. Every
    matched pair counts the same. The result is the rigid motion minimizing the summed
    squared distance over those pairs.

    The determinant correction on the line marked below is what keeps this a rotation.
    Without it the same formula can return a reflection, which superposes a mirror image
    of the query and is not a pose any molecule can adopt.
    """
    W = P.sum()
    if W < eps:
        R = torch.eye(3, dtype=x.dtype, device=x.device)
        return R, torch.zeros(3, dtype=x.dtype, device=x.device)
    mass_q = P.sum(dim=1)
    mass_t = P.sum(dim=0)
    mu_x = (mass_q[:, None] * x).sum(dim=0) / W
    mu_y = (mass_t[:, None] * y).sum(dim=0) / W
    xc = x - mu_x
    yc = y - mu_y
    H = xc.t() @ P @ yc
    U, S, Vh = torch.linalg.svd(H)
    V = Vh.t()
    d = torch.sign(torch.det(V @ U.t()))        # +1 keeps a rotation, -1 would mirror
    D = torch.diag(torch.stack([
        torch.ones((), dtype=x.dtype, device=x.device),
        torch.ones((), dtype=x.dtype, device=x.device),
        d,
    ]))
    R = V @ D @ U.t()
    t = mu_y - R @ mu_x
    return R, t


def apply_transform(x: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Rotate and translate a set of coordinates."""
    return x @ R.t() + t
