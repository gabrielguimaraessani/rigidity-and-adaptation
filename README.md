# Algebraic Rigidity and Adaptive Information Complexity of Rational Classifiers

**Gabriel Magalhães Nunes Guimarães** · [ORCID 0000-0001-6289-2233](https://orcid.org/0000-0001-6289-2233) · 29 December 2026

Preprint, version 1.0.0. Read [main.pdf](main.pdf) and the complete [LaTeX source](main.tex). Independent mathematical review of this preprint is pending. No priority claim or journal acceptance is asserted. This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25763421.svg)](https://doi.org/10.5281/zenodo.25763421)

- **Version DOI (v1.0.0):** [10.5281/zenodo.25763421](https://doi.org/10.5281/zenodo.25763421)
- **Concept DOI (all versions):** [10.5281/zenodo.25763420](https://doi.org/10.5281/zenodo.25763420)
- **Zenodo record:** [https://zenodo.org/records/25763421](https://zenodo.org/records/25763421)

Verify the release files with `sha256sum -c SHA256SUMS`.

## The question

For the same exact binary decision, how many independent real measurements may an adaptive algorithm need, and how wide must one comparison in a restricted sign tree be? Section 7 gives a single family in three coordinates with optimal adaptive rank three and necessary rational width n when the polynomial degree is below 4n−2. In particular the 128-profile case has cutoff 510.

Theorem 1 proves the adaptive lower bound by preserving strict winners on a nested sequence of slices. For general pole sets the proof removes a finite arrangement of real affine hyperplanes. Irreducibility above degree one guarantees a switch outside this arrangement. Theorem 2 recovers the teacher comparisons from a divisibility condition. The zero-bias case imposes explicit extra conditions at infinity for that part. A mixed-sign example in Section 7 shows why it would be unsafe to discard these conditions without a new proof.

## Relation to the previous release

The [version 1.0.0 preprint and supplement](https://github.com/gabrielguimaraessani/decision-boundaries-linear-compression/tree/v1.0.0) of *Decision boundaries under linear compression*, [DOI 10.5281/zenodo.25728913](https://doi.org/10.5281/zenodo.25728913), already contain a width bound under independence of five directions, a proportionality result subject to a width ceiling and constant polynomial parts, and the 478 mixed-case computation. Cite the prior release, including the rank checker. Its records cannot establish novelty for a second numerical study.

| Topic | In version 1.0.0 | Material in this preprint |
|---|---|---|
| Algebraic geometry | Independence of four directions for irreducibility | Independence of triples and a connected graph of indexed pole pairs |
| Comparison syntax | Proportionality under a width ceiling | No width ceiling, with a degree cutoff on polynomial parts and specified conditions at infinity |
| Input information | Previously available numerical rank evidence | Exact adaptive rank proof, including the reduction from irreducible boundaries to a separated switch for general poles |
| Computation | Frozen Digits models, classifications and crossing witnesses | Explicit geometric examples and separated segments, plus a labeled replay of the earlier evidence |

The hypotheses differ. The general zero-bias classification is still open. A counterexample to one splitting argument does not disprove the desired theorem.

## Reproduction

From this folder on Linux, run the geometry tests with Python 3.12, a POSIX shell and GNU coreutils. They need no third-party Python packages.

~~~sh
sh VERIFY.sh --theory
~~~

The theory run checks the digests of the 32 inherited files, reconstructs the 77 geometric rows, verifies the explicit separated segments for ten sizes, and checks the provided rank table. It does not regenerate classifier certificates.

For the complete finite replay and optional figure regeneration, use a clean Python 3.12 environment. Reuse an equivalent installed environment if available.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
sh VERIFY.sh
python3 -B figures.py
sh BUILD.sh
~~~

The verification creates a temporary directory and removes it on exit. It needs no network access once dependencies are installed. The manuscript builds with pdfLaTeX, Latin Modern, microtype, AMS packages, graphicx, booktabs, xcolor, fancyhdr, hyperref and geometry. The included costs.pdf permits a direct build without Matplotlib. Build scripts never publish files.

### Expected output

- 77 geometric cases over eight families and ten sizes, with B1 restricted to n ≥ 6.
- A positive separation gap of 257/33033208 for the translated Z2 segment at n = 128.
- At radius 1/128, the rank counts 35,811, 28, 25, 76 in the order 0, 32, 48, 64.
- At radius 1/64, the corresponding counts 35,591, 84, 72, 193.
- The full run compares three regenerated screen files and two rank files byte by byte. On the validation host all comparisons passed with Python 3.12.16 and the pinned dependencies, using one numerical thread. A change of platform may affect floating proposals. If a comparison fails, investigate the differing outputs before drawing conclusions.

### Source and data map

| File | Function |
|---|---|
| verification/rigidity.py | Exact checks of geometric examples and hypotheses, adapted from the rational-boundary project. Sections 3–8 of this preprint supply the argument. |
| verification/rigidity.csv | Expected 77 instances. This is the complete grid used for this preprint. |
| verification/aggregate.py | Tests the separated switches rationally and verifies consistency of all archived counts. |
| verification/previous.sha256 | Extracted original checksums for the selected 32 files of the earlier release. |
| verification/residual | Original unmodified subset of the earlier release, including the 20 frozen model arrays, split, guard, witness and rank files. |
| verification/residual/cache/GUARD.md | Inherited binary64 screen documentation. Its optional overlap test belongs to earlier work and is outside this subset. |
| verification/CC-BY-4.0.txt | License of the inherited version 1.0.0 files. |
| LICENSE | License of this entire release, CC BY 4.0. |
| figures.py and costs.pdf | Exact cost curves and an illustration of a sign switch. |

The earlier release is credited to Gabriel Magalhães Nunes Guimarães under CC BY 4.0. The new manuscript, aggregation script, second figure panel and geometric tests are distinct from those copied files and are also released under CC BY 4.0. Source images for the table are obtained locally through [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), after E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, 1998. The repeated cases are dependent. The full rank refers to a worst-case transcript on an identified continuous box, not to a per-image CPU cost.

## Citation and license

Please cite this preprint as:

> Gabriel Magalhães Nunes Guimarães. *Algebraic Rigidity and Adaptive Information Complexity of Rational Classifiers*. Preprint, version 1.0.0, 29 December 2026. https://doi.org/10.5281/zenodo.25763421

Machine-readable citations are available in [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib).

The manuscript, code and data in this release are available under [Creative Commons Attribution 4.0 International](LICENSE). The inherited material and the source dataset retain the attribution given above.
