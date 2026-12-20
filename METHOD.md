# ShapeAligner Clique R1

## Rigid alignment

ShapeAligner places up to ten supplied query conformers in the frame of one template. A clique specifies a set of atom correspondences. A Kabsch fit turns those correspondences into a rigid placement. The algorithm ranks the placements by Gaussian shape and pharmacophore overlap and refines only the winning pose. No reference query pose enters selection or refinement.

## Exact specification

### 1. Atom similarity and compatibility

For query atom $i$ and template atom $a$, let $d_{ia}$ be the Euclidean distance between their feature vectors. Multiply each block by the square root of its listed weight. Use RDKit's sanitized heavy-atom graph.

| Feature block | Encoding | Weight |
|---|---|---:|
| Element | One-hot over the sorted joint element set | 2.0 |
| Pharmacophore roles | Five binary memberships | 1.0 |
| Hybridization | One-hot for sp, sp², sp³ or other | 0.6 |
| Aromaticity and ring membership | Two binary flags | 0.4 |
| Degree | Heavy-atom degree divided by 4 | 0.3 |
| Formal charge | Integer charge | 0.5 |
| Partial charge | Gasteiger charge divided by 0.3 | 0.5 |
| Radius | Tabulated van der Waals radius minus 1.7 Å, divided by 0.3 Å | 0.3 |

The [implementation](clique/chemistry.py) specifies the radius table, 1.70 Å fallback, and zero replacement for failed or invalid charges. Element and radius differences vanish mathematically for admitted same-element pairs. Their columns remain in the numerical calculation to preserve rounding.

Admit only same-element pairs with $d_{ia}<1.5$. Keep query-major order unless more than 400 pairs qualify, in which case keep the 400 nearest by stable distance sort. For the retained vertices use $w_{ia}=\exp(-d_{ia}/\sigma)$, where $\sigma$ is their median distance, replaced by 1 if at most $10^{-6}$. For query positions $x_i$ and template positions $y_a$, connect vertices $(i,a)$ and $(j,b)$ exactly when

$$
i\ne j,\quad a\ne b,\quad
\left|\,\|x_i-x_j\|-\|y_a-y_b\|\,\right|\le 1\ {\rm Å}.
$$

### 2. From a clique to a rigid pose

Every clique defines a one-to-one partial matching because edges exclude reuse of either atom. A **maximal** clique cannot be extended by another compatible match. Several maximal cliques can have different sizes.

Enumerate maximal cliques with the Bron–Kerbosch algorithm. Choose the pivot from the union of candidate and excluded vertices, maximizing its number of neighbors in the candidate set. Break ties by vertex order. Each conformer has a limit of one million maximal cliques before size filtering and a five-second enumeration deadline. The trace records any limits reached. Among the enumerated cliques of size at least four, keep up to 16 in descending order of $\sum_{(i,a)\in C} w_{ia}$, preserving enumeration order on ties.

Fit each retained clique $C$ by minimizing

$$
\sum_{(i,a)\in C}\|R x_i+t-y_a\|^2,\qquad R^\mathsf{T}R=I,\quad\det R=1.
$$

For matched centroids $\bar x,\bar y$, let $U\Sigma V^\mathsf{T}$ be the SVD of $\sum_C(x_i-\bar x)(y_a-\bar y)^\mathsf{T}$. Use $R=V\,\mathrm{diag}(1,1,\det(VU^\mathsf{T}))\,U^\mathsf{T}$ and $t=\bar y-R\bar x$. All matches contribute equally to this fit.

**Why the graph and fit are separate.** If every matched atom lies within 0.5 Å of its counterpart under a rigid placement, the triangle inequality bounds each distance discrepancy by 1 Å. The converse fails. A labeled noncoplanar tetrahedron and its mirror have identical edge lengths and a complete compatibility graph, yet no proper rotation superposes them exactly. The [mirror test](tests/test_graph.py) verifies this directly. This observation explains the determinant correction without introducing a new filter.

### 3. Ranking and refinement

For two point clouds $P,Q$, use

$$
O_\alpha(P,Q)=\sum_{p\in P,q\in Q} e^{-\alpha\|p-q\|^2/2},\qquad
T_\alpha(P,Q)=\frac{O_\alpha(P,Q)}
{O_\alpha(P,P)+O_\alpha(Q,Q)-O_\alpha(P,Q)+10^{-12}}.
$$

Use $\alpha=2.41799/r^2$ with $r=1.7$ Å for heavy atoms and $r=1.0$ Å for pharmacophore centers. Each retained RDKit BaseFeatures feature contributes the centroid of its atoms. Group donors, acceptors, aromatic features, hydrophobes including lumped hydrophobes, and ionizable groups of either sign into five channels. Average only channels present on both sides. Define the color term as zero if none are shared.

Choose the first maximum of $S=T_{\rm shape}+0.5T_{\rm color}$ in conformer and clique-rank order. In the template-centroid frame, let $p_i$ denote the selected coordinates and $c$ their heavy-atom centroid. Minimize $-S$ on the transformed points

$$
p'_i=c+\mathrm{Rot}(\omega)(p_i-c)+u .
$$

Start $\omega$ in radians and $u$ in ångströms at zero. Use SciPy 1.18.1 L-BFGS-B without explicit bounds, with the default forward-difference step of $10^{-8}$. No reranking follows. This is a local refinement. Search caps, clique truncation and local optimization preclude a claim of global optimality.

## External evaluation

The historical comparison used symmetry-corrected heavy-atom RMSD in the template frame without recentering or fitting. The raw control was scored using the full coordinates in `trace.json`. The refined prediction was scored using `xyz_6dp` from `final.sdf`. Rounding the SDF coordinate block to four decimal places can change a borderline result.

Recovery requires unrounded RMSD strictly below 2 Å. A task without a pose counts as a miss in the all-task rate. Report coverage alongside that rate. The raw and refined files represent a paired comparison. Only the refined pose is the default prediction.

## Numerical details

Compute chemical distances and Kabsch fits in float32, with the pairwise intramolecular geometry test in float64. Rank the raw float32 placements against the centered float64 template. Promote only the winning placement to float64 before optimization. In `trace.json`, `S_before` is the raw ranking score, `S0_double` is the score recomputed at the same starting coordinates in double precision, and `dS` is `S_after - S0_double`.
