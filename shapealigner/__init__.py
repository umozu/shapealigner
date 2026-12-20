"""ShapeAligner: rigid ligand alignment by maximal-clique atom correspondence.

Given conformers of a query molecule and one template molecule, it returns poses of the
query placed on the template, each with a shape and color overlap score.

Conformers are an input. This package does not generate them, and it never changes a
molecule's internal geometry.
"""
from .align import AlignmentResult, Parameters, Pose, align
from .features import FeatureWeights
from .io import read_conformers, read_template, write_poses

__version__ = "1.1.0"
__all__ = ["align", "Parameters", "Pose", "AlignmentResult", "FeatureWeights",
           "read_conformers", "read_template", "write_poses"]
