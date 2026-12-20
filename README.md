# ShapeAligner Clique R1

[R1 software](https://doi.org/10.5281/zenodo.25439622) · [Original benchmark data](https://doi.org/10.5281/zenodo.21973390) · [Optimized R1 results](https://doi.org/10.5281/zenodo.25440486) · [How to cite](#citation)

Place a small molecule in the coordinate frame of a template ligand. Supply a 3D template and an ordered set of query conformers. ShapeAligner returns one rigid pose, its unrefined starting pose and a record of how it chose them. It needs neither a receptor nor the experimental query pose.

**R1** identifies the rigid alignment method in software version **v1.1.0**. The original [v1.0.0 interface](https://github.com/umozu/shapealigner/tree/v1.0.0) remains available.

## Run the example

Use a fresh Python 3.13 environment. These commands target Linux with CPU PyTorch. The [example molecules](examples/README.md) are included in the repository.

```bash
git clone --branch v1.1.0 https://github.com/umozu/shapealigner.git
cd shapealigner
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install .
shapealigner-clique --template examples/template.sdf \
    --conformers examples/query_conformers.sdf --out result
```

Open **`result/final.sdf`** together with `examples/template.sdf` to inspect the alignment. Use a new output directory for each run. The command also prints a JSON summary.

| Example result | Reference value |
|---|---:|
| Query conformers examined | 10 |
| Candidate poses | 160 |
| Selected conformer | 5th (index 4) |
| Matched heavy-atom pairs | 7 |
| Score before refinement | 0.594499 |
| Score after refinement | 0.598447 |

The score combines shape and pharmacophore overlap and can exceed 1. A higher score indicates greater overlap with the template. Refinement can improve this score while moving the query farther from its experimental pose.

## How it works

1. **Match atoms.** Build a graph of chemically similar, same-element atom pairs. Connect two pairs if they reuse neither atom and their intramolecular distances agree within 1 Å.
2. **Fit poses.** Enumerate maximal cliques using the pivoted Bron–Kerbosch algorithm. For each conformer, fit up to 16 of the highest-weight cliques by proper-rotation Kabsch superposition.
3. **Choose one candidate.** Rank all placements by shape Tanimoto plus half the mean color Tanimoto over shared pharmacophore channels. Keep the first maximum.
4. **Refine once.** Optimize the selected pose by L-BFGS-B over three rotations and three translations. The conformer, atom correspondence and internal geometry stay fixed.

[Method and equations](METHOD.md) · [Selection](clique/align.py) · [Graph and Kabsch](clique/graph.py) · [Features and scoring](clique/chemistry.py) · [Refinement](clique/refine.py)

## Inputs and outputs

Supply the template in the first SDF record. Provide one query conformer per record with the same heavy-atom ordering and coordinates in ångströms. The program takes the first ten usable conformers, or all available if fewer than ten. It does not generate conformers.

The loader removes hydrogens and warns when it skips an unreadable query record or one with a different heavy-atom count. The retained records must agree on indexed elements, isotopes, formal charges, hydrogen counts and bonds. Differences in stereochemical tags are flagged in `stereo_tags_vary`. The output preserves the selected conformer's atom graph.

| File | Contents |
|---|---|
| `final.sdf` | Single predicted pose in the template frame |
| `raw.sdf` | Winning Kabsch pose before optimization |
| `trace.json` | Full coordinates, scores, selected indices, atom pairs, transformations, search limits and optimizer status |

SDF coordinate blocks use four decimal places. The `xyz_6dp` property carries six. In the trace, `source_record` indexes the original SDF and `conformer` indexes the retained ensemble. Both start at zero. Check `deadline_hit` and the per-conformer flags for truncated searches.

A successful run exits with code 0. If no clique qualifies, the program writes only a trace with `status=no_clique` and exits with code 2. A finite, nonconverged optimizer result is retained with `status=nonconverged` and exit code 3. Nonfinite calculations raise an error.

## Python API

```python
import torch
from clique import align, export, load_inputs

torch.set_num_threads(1)
template, queries = load_inputs("examples/template.sdf", "examples/query_conformers.sdf")
result = align(template, queries)
if result.winner is not None:
    print(result.trace["S_before"], result.trace["S_after"])
    print(result.final)  # Query heavy atoms in the template frame
export(result, "python_result")
```

The library also accepts RDKit molecules with hydrogens removed and one coordinate set per molecule. Each entry in `result.candidates` holds a raw pose. Add `result.trace["template_centroid"]` to the candidate's `centered` coordinates to place it in the original template frame.

## Reproduction and compatibility

Use `python -m clique` as an alternative to `shapealigner-clique`. The default mode `j04` performs the refinement. Add `--mode v1` for the paired control with the same input rules and no refinement. The original `shapealigner` command and `shapealigner` Python package retain their [all-pose interface](https://github.com/umozu/shapealigner/blob/v1.0.0/README.md).

The reference environment used Python 3.13.5, NumPy 2.4.3, SciPy 1.18.1, PyTorch 2.11.0+cpu and RDKit 2026.03.1. The [unit tests](tests/) run without benchmark data. Numerical kernels and the wall-clock search limit can affect exact reproduction on other systems.

```bash
python -m unittest discover -s tests -v
```

## Citation

The software and the two datasets have separate Zenodo records. Cite each resource you use.

| Resource | Contents | Zenodo DOI |
|---|---|---|
| R1 software | Frozen [v1.1.0 release](https://github.com/umozu/shapealigner/releases/tag/v1.1.0), including source code, examples and tests | [10.5281/zenodo.25439622](https://doi.org/10.5281/zenodo.25439622) |
| Original benchmark data | Query conformers, crystal structures and results for seven methods, including ShapeAligner v1.0.0 | [10.5281/zenodo.21973390](https://doi.org/10.5281/zenodo.21973390) |
| Optimized R1 results | Results for all 68,150 tasks run with ShapeAligner v1.1.0, including 67,916 optimized poses and 234 tasks with no qualifying clique | [10.5281/zenodo.25440486](https://doi.org/10.5281/zenodo.25440486) |

### Software citation

> Ozuguzel, U. (2026). *ShapeAligner Clique R1: rigid ligand alignment by maximal cliques, Kabsch superposition and L-BFGS-B refinement* (Version 1.1.0) [Software]. Zenodo. <https://doi.org/10.5281/zenodo.25439622>

[CITATION.cff](CITATION.cff) lists the software as the primary citation and both datasets as separate references.

## License

The code is available under the [MIT license](LICENSE). See the [example notes](examples/README.md) for the source and license of the molecules.
