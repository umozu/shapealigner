# ShapeAligner

ShapeAligner places a small molecule onto a template ligand. It pairs heavy atoms whose
feature vectors are close, then builds a correspondence graph: nodes are candidate atom
pairs, edges join pairs that agree geometrically. Each maximal clique of that graph fixes
one rigid transform in closed form.

## Installation

```bash
git clone https://github.com/umozu/shapealigner
cd shapealigner
pip install -r requirements.txt   # pinned versions, CPU PyTorch wheel; install this first
pip install -e .                  # the package alone pulls the unused CUDA torch build
```

## Usage

```bash
shapealigner --conformers examples/query_conformers.sdf \
             --template examples/template.sdf --out aligned.sdf
```

The run reports 10 conformers read, 160 candidate poses, a best score of 0.594499 from
conformer 5 of 10, and 7 matched atom pairs. It writes every pose in descending score
order, each carrying its score as the SD property `shape_and_color_score`. The first
record is the selected pose.

The Python API returns the same result. `align(template, conformers)` gives `best`,
`poses`, `per_conformer` and `status`. Here `result.best.score` is 0.5944992513167898
and `result.best.conformer_index` is 4.

## Input

ShapeAligner reads conformers and never generates them. The query file holds one record
per conformer, and every record is the same molecule with the same atom ordering.
ShapeAligner uses every record, strips hydrogens on read, and works on heavy atoms.
`read_template` takes the first record of its file.

## Parameters

| CLI flag | `Parameters` field | default |
|---|---|---|
| `--distance-tolerance` | `distance_tolerance` | 1.0 Å |
| `--likeness-cutoff` | `likeness_cutoff` | 1.5 |
| `--min-clique-size` | `min_clique_size` | 4 |
| `--cliques-per-conformer` | `cliques_per_conformer` | 16 |
| `--node-cap` | `node_cap` | 400 |
| `--clique-cap` | `clique_cap` | 1000000 |
| `--time-budget` | `time_budget_s` | 5.0 s |
| `--color-weight` | `color_weight` | 0.5 |

| `FeatureWeights` field | default |
|---|---|
| `element` | 2.0 |
| `color` | 1.0 |
| `hybridization` | 0.6 |
| `aromatic_ring` | 0.4 |
| `degree` | 0.3 |
| `formal_charge` | 0.5 |
| `partial_charge` | 0.5 |
| `radius` | 0.3 |

Color is the pharmacophore component: donor, acceptor, aromatic, hydrophobe and charged
features, overlapped in the same Gaussian form as shape. The score adds the shape Tanimoto
to `color_weight` times the color Tanimoto. Each term lies in [0, 1], but the sum does not
and reaches 1.5 at the default, so the score ranks poses rather than measuring similarity.

ShapeAligner divides the partial charge and radius blocks by 0.3 before weighting, so their
effective weight on the squared distance is w/0.09, not comparable with the 0/1 blocks.

## Citation and license

See `CITATION.cff`. The MIT license (`LICENSE`) applies. Benchmark data:
https://doi.org/10.5281/zenodo.21973390
