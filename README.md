# polymer_workflow: a chemistry-free reference implementation of the polymer-network workflow

**English** | [中文](README.zh.md)

This is a small runnable package that separates the main production workflow into stages, without tying the core code to any particular molecule:

```
backbone sampling (hard-core acceptance + optional stratified prior)
        ↓
side-chain sampling (fixed-bond fixed-angle freely rotating SAW; intra-chain exclusion; terminal midpoint)
        ↓
contact kernel J (Monte-Carlo probability that terminal midpoints are within r_c)
        ↓
scaffold repulsion q (conditional on contact: no non-anchor side-chain bead clashes with scaffold; n_contact=0 → NaN)
        ↓
effective kernel L = Jq (q=NaN falls back to qhat=1, i.e. keep J)
        ↓
Bayesian per-state reweighting + arm-level DAG propagation
```

The package abstracts the **workflow and its mathematics**, not a chemical production model. It contains no element-specific force field, molecule names, molecule-specific topology or experimental yield fit. Those are parameters/data to be supplied by a concrete production project. The built-in example is a purely synthetic toy: its numbers are **not** production results.

## Quick start

Only NumPy is required (Python ≥3.9).

```bash
# Run directly from the directory containing polymer_workflow/
python examples/toy_pipeline.py

# Or install locally
python -m pip install -e .
python -m unittest discover -s tests -v
```

`examples/toy_pipeline.py` writes `examples/toy_results.npz` with J, q, L, n_contact/n_clear and the first-bridge posterior. `examples/toy_output.log` and `tests/test_output.log` are the verification records shipped with the package.

### Tests

The package ships a **27-test** stage-by-stage suite (see [`tests/README.md`](tests/README.md)) covering geometry/contract checks, kernel bounds and fallback semantics, Bayesian evidence and ESS identities, exact DAG branching, mass conservation and reproducibility:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the same suite on Python 3.10 and 3.12 for every push (`.github/workflows/tests.yml`).

## Layout

```
polymer_workflow/
  backbone.py    BackboneEnsemble; sample_freely_jointed_backbone; sample_uniform_backbone; stratified_backbone_prior
  sidechain.py   SidechainLibrary; sample_saw_chains; random_rotations; placed_sidechains
  contact.py     estimate_contact_matrix → J[p,n]
  repulsion.py   sequential_clearance_mask; estimate_clearance_q → q,n_contact,n_clear
  bayes.py       effective_L; posterior_after_bridge; state_rates
  dag.py         Event, Assignment, State, ReactionDAG, propagate
  pipeline.py    run_pipeline (connects all stages, two independent RNG streams)
examples/toy_pipeline.py
tests/test_{backbone,sidechain,contact_repulsion,bayes_dag,pipeline}.py
tests/README.md
```

## Stage-by-stage guide

### 1. Backbone sampling (`backbone.py`)

`BackboneEnsemble` is the data contract shared by all downstream stages:

- `coords`: `(N,B,3)` — N independent backbone conformers, B backbone sites/atoms (nm);
- `anchor_indices`: `(S,)` — which backbone positions are side-chain graft anchors;
- `.anchors`: `(N,S,3)` — anchor coordinates; `.prior`: `(N,)` — prior probability normalized to 1.

Two chemistry-free example samplers are included:

```python
rng = np.random.default_rng(seed)
anchors_at = np.array([0, 3, 6, 9])
bb = sample_uniform_backbone(n_conformers=140, n_beads=10,
                             anchor_indices=anchors_at, rng=rng,
                             bond_length=0.62, hard_core=0.30)
```

- `sample_freely_jointed_backbone`: fixed-bond-length freely jointed chains; a conformer is rejected if any nonbonded bead pair (index gap ≥2) is closer than `hard_core`. This is the generic stand-in for "local proposal × hard-core indicator".
- `stratified_backbone_prior(quotas, edges, ...)`: bins proposals by a chosen anchor-pair distance and keeps a fixed quota per bin. **The prior is the raw proposal mass in each bin (`seen/seen.sum`), not a uniform weight over the retained library.** This is the generic counterpart of stratified sampling in production.

To productionize: replace the proposal with any local conformer generator / local rotor model, keep the same hard-core acceptance rule and the `BackboneEnsemble` interface.

### 2. Side-chain sampling (`sidechain.py`)

```python
lib = sample_saw_chains(n_chains=256, n_beads=5, rng=rng,
                        bond_length=0.36, turn_angle_deg=110.0, hard_core=0.28)
```

- `SidechainLibrary.local`: `(M,L,3)` in a local graft frame; **bead 0 is the anchor at the origin**. Each chain has fixed bond lengths, a fixed turning angle, uniform torsions, and excluded volume between non-adjacent beads (index gap ≥2, distance ≥ `hard_core`).
- `library.terminal_midpoints()`: midpoint of the last two beads `(M,3)`, the generic analogue of a terminal C=C midpoint contact.
- `random_rotations(n,rng)`: Haar-uniform SO(3) matrices; `placed_sidechains(library,anchors,rng)`: draws library members, rotates them randomly and translates them to anchors.
- In this API, candidate chain pairs are placed with **isotropic random rotations**. To retain graft orientation, replace this by site-local frames / orientation weights; downstream stages only consume the placed coordinates.

To productionize: replace `SidechainLibrary.local` with the actual SAW free-chain library (e.g. 2048 chains/seed is just a sample-size choice, not a package constant); keep the `local` shape and anchor convention. If a precomputed orientation-twist-averaged 4D J table is used, simply replace the output of `estimate_contact_matrix`; the convention `J.shape == (P,N)` is unchanged.

### 3. Contact kernel J (`contact.py`)

```python
from polymer_workflow import estimate_contact_matrix
J = estimate_contact_matrix(backbone, library, site_pairs,
                            contact_radius=0.55, n_trials=256, rng=rng)
```

For every site pair `(i,j)` and backbone conformer n, draw `n_trials` random rotated side-chain pairs independently and estimate

\[
J_{p,n}=\Pr\!\left(\left\|\tfrac12(r_{i,L-1}+r_{i,L-2})-\tfrac12(r_{j,L-1}+r_{j,L-2})\right\|\le r_c\right).
\]

Interface: `site_pairs` is an ordered list of integer pairs (P entries); returns `J` of shape `(P,N)`, float64, values in [0,1]. Site pair 0 can be designated as the first bridge; later candidate pairs are specified by DAG assignments rather than hard-coded.

### 4. Scaffold repulsion q (`repulsion.py`)

```python
from polymer_workflow import estimate_clearance_q
out = estimate_clearance_q(backbone, library, site_pairs,
                          contact_radius=0.55, scaffold_radius=0.30,
                          n_trials=320, rng=rng)
q = out["q"]             # (P,N); NaN = no contact observed in this draw set
```

One trial: draw two side chains, rotate and translate them; a trial is a contact if terminal midpoints are within r_c; only contact trials are checked for clashes between **non-anchor side-chain beads (indices 1..L−1)** and scaffold atoms. Which side-chain–scaffold atom pairs are checked is controlled by `clearance_mask` (`sequential_clearance_mask` is a generic sequential-chain topology exemption: check only if graph-step distance from the anchor plus side-chain bead step is ≥4). Then q = n_clear/n_contact. **If n_contact=0, q is NaN; this differs from contacts observed but all blocked (q=0).**

To productionize: replace the mask with the real topology mask, set `scaffold_radius` to the target hard-sphere distance, and set `n_trials` to T. Preserve the NaN-vs-zero semantics.

### 5. Bayesian weights and effective kernel (`bayes.py`)

```python
from polymer_workflow import effective_L, posterior_after_bridge, state_rates
L = effective_L(J, q)                 # finite q → J*q; q=NaN → J (fallback1)
w, Z, ess = posterior_after_bridge(backbone.prior, L[0])
```

- First-bridge posterior: `Z = prior @ L[0]`, `w_i = prior_i L[0]_i / Z`, `ESS = (Σw)^2/(w⋅w)`.
- `effective_L`: if q is NaN (no contact sampled — not a measured q=0), keep `L=J`; if q=0, `L=0`.
- `state_rates(state,prior,L)`: for a state, sum `w=prior∏L_formed` over all assignments to obtain the state block/evidence `Z_s`; for every outgoing event e and candidate set c in each assignment:

\[
\text{rate}_{s,e}=
\frac{\sum_A\sum_n \text{prior}_n
\prod_{p\in formed(A)} L_{p,n}
\sum_{c\in candidates_e(A)}L_{c,n}}
{\sum_A\sum_n \text{prior}_n \prod_{p\in formed(A)}L_{p,n}},
\qquad
ESS_s=\frac{(\sum_n block_n)^2}{\sum_n block_n^2}.
\]

Returns unnormalized event rates, ESS and evidence `Z_s`; actual branch probabilities are obtained in `propagate` as `rate/Σrates`. Units/conventions: prior, q and ESS are dimensionless; J, L and rates have the same dimension as a contact probability (or kernel); if a point-contact density is used as J, only relative scale is identifiable. By default J in this package is a probability.

### 6. Arm-level DAG propagation (`dag.py`)

```python
from polymer_workflow import Event, Assignment, State, ReactionDAG, propagate
dag = ReactionDAG(("closed", "extended"), [
    State(0, (Event("first", 1),), (Assignment((), ((0,),)),)),
    State(1, (Event("close", 2), Event("extend", 3)),
          (Assignment((0,), ((1,), (2,))),)),
    State(2, terminal_mass_fractions=(1.0, 0.0)),
    State(3, terminal_mass_fractions=(0.0, 1.0)),
])
out = propagate(dag, backbone.prior, L, ess_cut=30.0)
```

- Each `Assignment` in `State.assignments`: `formed` is the tuple of already formed site-pair indices; `candidates` is a tuple with the same length as `state.events`, giving candidate site-pair indices per outgoing event.
- If `State.terminal_mass_fractions` is not None the state is terminal: its mass vector is weighted by the probability reaching the state and accumulated into `categories`. Otherwise normalized event rates advance probability along `Event.child`.
- `ess_cut`: for states with multiple outgoing events, if `ESS < ess_cut`, the probability current is recorded as `unknown_probability` (mass conserved); terminal states are not gated. `stalled_probability` is the remaining probability from zero-total-rate / no-outgoing-event states.
- `mass_fractions` are 0–1; multiply by 100 for percentages. States/categories/candidate pairs are all defined by the caller; no molecule is embedded.

### 7. One-call pipeline (`pipeline.py`)

```python
out = run_pipeline(backbone, library, site_pairs, dag,
                  contact_radius=0.55, scaffold_radius=0.30,
                  n_contact_trials=256, n_clearance_trials=320,
                  seed=7101, first_pair_index=0, ess_cut=30.0)
```

`run_pipeline` uses `SeedSequence(seed).spawn(2)` to give J and q independent random streams. It returns `J,q,L,n_contact,n_clear,first_bridge_posterior,first_bridge_evidence,first_bridge_posterior_ESS` and the propagation results `mass_fractions, unknown_probability, stalled_probability, ess_by_state, rates_by_state`.

## Included / not included

Included: staged functions, array conventions, implementations of sampling / Bayesian reweighting / DAG propagation with explicit mathematics, an end-to-end toy example and a 27-test stage-by-stage suite (plus CI).  
Not included: real molecular chemistry, chemical force-field parameters, production-scale atomistic / SAW free-chain generators, a precomputed orientation-averaged 4D J table, the full symmetry group / assignment enumeration of a real multi-arm network, or any fit or numeric result of a particular production project. Those are domain parameters/data, not the workflow itself.

For production scale, only three substitutions are normally needed: (i) the backbone proposal/density profiles; (ii) the side-chain local library and orientations; (iii) the J/q estimators (precomputed interpolation table or high-statistics T). The `BackboneEnsemble` and `SidechainLibrary` interfaces, the `(P,N)` array convention, and the Bayesian/DAG propagation formulas remain unchanged.
