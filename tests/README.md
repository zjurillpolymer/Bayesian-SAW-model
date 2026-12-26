# Tests and validation

The suite uses only the Python standard library `unittest` plus NumPy. Run it from the repository root:

```bash
python -m unittest discover -s tests -v
```

Current suite: **27 tests**, split by workflow stage.

| file | tests | what is protected |
|---|---:|---|
| `test_backbone.py` | 5 | bonded geometry, nonbonded hard-core, deterministic RNG replay, anchor/prior contract, stratified prior is raw proposal mass (not equal per-bin weight) |
| `test_sidechain.py` | 5 | fixed bond lengths, fixed turning-angle chain geometry, intra-chain hard-core, origin anchoring, terminal midpoint definition, proper Haar rotations, deterministic replay |
| `test_contact_repulsion.py` | 6 | contact probability bounds/seed reproducibility, trivial J=0/1 limits, topology-exemption mask, `n_clear <= n_contact <= T`, q=ratio on finite counts, **q=0 for blocked contacts vs q=NaN for zero-contact fallback** |
| `test_bayes_dag.py` | 7 | effective-L fallback semantics, posterior/evidence normalization, ESS definition, state-rate formula with multiple assignments and formed-bridge products, exact two-step branching, ESS-gated unknown mass, stalled mass, malformed DAG rejection |
| `test_pipeline.py` | 4 | full toy integration, shapes/ranges, mass conservation, same-seed reproducibility, first-bridge posterior identity, branch probabilities match state rates |

These are the chemistry-free counterparts of the important production checks:

1. **Geometry/contract checks** — shapes, dtypes/units, anchor ordering, fixed bond lengths, hard-core distances, reproducible seeds.
2. **Kernel checks** — `J` is a probability in [0,1]; `0 <= n_clear <= n_contact <= T`; `q=n_clear/n_contact` when sampled; `q=NaN` when n_contact=0 (fallback1, keep J), while q=0 means contacts existed but none passed.
3. **Bayesian identity** — first-bridge posterior normalization, state evidence `Z_s`, ESS `(sum block)^2/(block@block)`, and state rates from products of already-formed bridges.
4. **DAG checks** — exact branching probability, mass plus unknown plus stalled equals one, ESS gate only moves probability to unknown, malformed structures rejected.
5. **Reproducibility** — identical seed gives identical arrays/results through the full pipeline.

The toy numerical values themselves are not correctness targets; they are synthetic. The shipped `test_output.log` is an archived run of the complete suite. CI (`.github/workflows/tests.yml`) runs the same command on Python 3.10 and 3.12.
