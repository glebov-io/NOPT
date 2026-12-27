# Spin projection in the determinant CI

The determinant CI (`cisolver=aldet`) works in the space of determinants with Ms = (n_alp - n_bet)/2 and does not
force the total spin by itself: that space holds every S from |Ms| up to min(n_alp + n_bet, 2 n_act - n_alp - n_bet)/2.
The Davidson guess vectors are spin-adapted, but in larger active spaces states of another spin would still enter the
calculation, and a singlet state-averaged CAS-SCF could end up averaging over triplets.

The CI vectors are therefore projected onto the spin of `mult` in `$act_space`. The projection is always on for
`mult` != 0; `mult=0` turns it off and gives the lowest states of all spins. There is no keyword for it: `spin_proj=1`
in the `$dav` group of the inputs here is ignored. If `mult` is a list, each block of states is projected onto its own
spin (see "Averaging over states of different spin").

## What it does

Every Davidson expansion vector is projected onto the spin S = (mult-1)/2, for any n_alp, n_bet; the roots are
combinations of these vectors and of the spin-adapted guess. The projector is that of Lowdin,

```
P_S = prod_{S' != S} (S^2 - S'(S'+1)) / (S(S+1) - S'(S'+1)),
```

over the spins S' that the determinant space holds. S^2 = S+ S- + Sz^2 - Sz is applied to the CI vectors directly;
one application costs about N_det * n_act operations per vector, far less than the product with H. For n_alp = n_bet
the alpha-beta exchange parity C[b,a] = (-1)^S C[a,b] is applied first and removes every S' of the other parity at no
cost, so only S' = S +- 2, +- 4, ... are left for the product. H commutes with S^2, so the projected roots are exact
eigenvectors of H: the energies are those of the states of spin S, nothing else changes.

The spin is chosen by `mult`, the spin component by n_alp - n_bet. A triplet can be computed as Ms = 1
(n_alp = n_bet + 2) or as Ms = 0 (n_alp = n_bet, mult=3); both give the same energies, as far as the CI is
converged. With the default Davidson thresholds the guanine triplet roots of the two Ms differ by about 1e-5 Eh, with
`$dav dE=1e-14 dR=1e-16 $end` by less than 1e-8 Eh (dR bounds the squared residual norm). Without the
projection the Ms = S component is free of the lower spins only; with it, of the higher ones as well.

A `mult` that the space does not hold (S < |Ms|, S above the maximum, or S - Ms not an integer) stops the run with an
error, and so does an `n_s` larger than the number of states of spin S in the active space (the number of CSFs). In a
list this holds for every entry:

```
ERROR: mult=2 does not exist for n_alp=5, n_bet=5 in 10 orbitals
ERROR: n_s=2 for mult=11; the active space holds 1 such states
```

## Averaging over states of different spin

One set of orbitals can be optimized for the average over states of several spins. `mult` in `$act_space` and `n_s` in
`$CAS` are then lists of the same length, with one `n_s` for each `mult`:

```
$act_space n_alp=3 n_bet=3 n_val=6 mult=1 3 $end
$CAS n_s=3 2 w_state=1 1 1 1 1; $END
```

These are the three lowest singlets and the two lowest triplets. With `mult=0` the energies decide how many states of
each spin are in the average; here the input does. Both CI solvers accept the lists; for `cisolver=dmrg` see also
`examples/dmrg/DMRG_README.md`.

- **Lists.** The numbers are separated by spaces, tabs or commas. Anything else ends the list, such as a `;` or the next
  keyword.
- **Active space.** All states have the same Ms = (n_alp - n_bet)/2, so |Ms| must not be larger than the smallest S of
  the list: n_alp = n_bet for singlets and triplets, n_alp = n_bet + 1 for doublets and quartets.
- **State numbers.** The states are stored block after block in the order of the list, and by energy inside a block.
  Above, states 0-2 are the singlets and 3-4 the triplets. The eV column of the energy summary is relative to state 0,
  the lowest state of the first `mult`; it is negative for a state of another spin that lies below it.
- **Weights.** `w_state` has one weight per state in the same order, separated in the same way, and must end with a
  `;`. The weights are normalized over all states, and there is no factor 2S+1: a triplet state with weight 1 counts
  as much as a singlet state with weight 1. A weight can be 0; the state is then computed but not in the average.
  Weights left out at the end are 0. `w_state=all_1` sets all weights equal. Without `w_state` the determinant CI puts
  all weight on state 0.
- **Missed states.** The determinant CI runs one Davidson per spin, each for a few roots only, and as in a run with one
  `mult` it can miss a state and give the next one. If in doubt, raise `n_bf` in `$dav` (default 300) or ask for one more
  state of that spin with weight 0.

### PT methods

The reference is the average over all spins, with the weights of the CAS-SCF; only DSRG-PT2 with `sa=0` takes one state.

- **CDAS and DSRG-PT2** build one effective Hamiltonian from the reference and solve it for each spin (DSRG-PT2 with
  `relax=once`). The states keep the block order, except in relativistic CDAS (`SO=1`), where spin-orbit coupling
  mixes the spins and the states are sorted by energy. `root` in `$DSRG` counts through all blocks: above, `root=3`
  is the lowest triplet.
- **XMCQDPT2** (only with `cisolver=aldet`) diagonalizes over all states at once and sorts them by energy, whatever
  their spin; S^2 is printed for each final state. The table "Dipole CAS" has the order of `E(CAS)`, the tables "XMC(0)"
  and "XMC(0+1)" that of `E(MP2)`, and the eV columns are relative to the lowest state of all. The matrices and
  eigenvectors in the basis of the initial states keep the block order for these states. The line above "Dipole CAS"
  connects the two orders; here state 0 of `E(CAS)` is initial state 3, a triplet:

```
Initial states in the order of E(CAS):  3 0 1 2 4
```

### Optimization and Hessian

`run_optimization` follows state 0, the lowest state of the first `mult`, even if a state of another spin is lower. Put
the spin of interest first in the list. After XMCQDPT2 it follows the lowest state of all spins, after DSRG-PT2 with
`sa=0` the `root` of `$DSRG`, with `sa=1 relax=none` the average energy of the ensemble.

`run_hessian` gives one Hessian per state in the order of the printed energies; after DSRG-PT2 with `sa=0` only that of
`root`, with `sa=1 relax=none` only that of the average energy. With XMCQDPT2 the order can change from one displaced
geometry to the next. If a singlet and a triplet cross there, the numerical derivative mixes the two states without a
message, as it does with `mult=0`.

### What is refused

```
ERROR: mult in $ACT_SPACE has 2 value(s), n_s in $CAS has 1; give one n_s per mult
ERROR: mult=1 is listed twice
ERROR: w_state has 6 weights for 5 states
ERROR: a list of mult is not supported for group=LINEAR; use mult=0 and the $W_STATE group
ERROR: a list of mult is not supported for N_MOL>1
ERROR: D_ONLY=1 is not supported with a list of mult
```

`D_ONLY=1` is the option of `$XMC` that reads H(2) from a file. With `cisolver=dmrg`, unequal weights inside one spin
and separate minimization (`SM`) are refused as well:

```
ERROR: DMRG state averaging requires equal weights for the states of one mult
ERROR: DMRG supports state-averaged CAS-SCF only (method=1); separate minimization needs the per-state 2-RDMs
```

## Example

`guanine_sa4.inp` is guanine with SA-4 CAS(10,10)/cc-pVDZ, RI, at the geometry from J. Chem. Theory Comput. 2026, 22, 8767 (SI Table S3).

| | S^2 of the four SA roots | CAS-SCF energies (Eh) |
|---|---|---|
| without the projection | 0.00 2.00 2.00 2.00 (S0 and three triplets) | -539.5212, -539.3702, -539.3288, -539.3168 |
| with it (`guanine_sa4.log`) | 0.00 0.00 0.00 0.00 | -539.5144, -539.3081, -539.3031, -539.2615 |

The unprojected numbers here and below are from the code before the projection was added; the logs are from its first
version, which had the `spin_proj` keyword and printed the spins removed.

`guanine_ss4.inp` is the same molecule with the orbitals optimized for the ground state alone (`w_state=1 0 0 0`) and
four roots computed on them:

| | S^2 of the four roots | energies on the S0 orbitals (Eh) |
|---|---|---|
| without the projection | 0.00 2.00 2.00 0.00 | -539.5543, -539.3319, -539.2909, -539.2109 |
| with it (`guanine_ss4.log`) | 0.00 0.00 0.00 0.00 | -539.5543, -539.2109, -539.1528, -539.0779 |

S0 is the same in both runs and equal to a one-root CASSCF of S0 (-539.55425). Here only the excited roots change:
without the projection two of the first three excited roots are triplets.

S0 of a state-averaged CASSCF lies above this value, because the orbitals are a compromise for the whole
ensemble. How far above depends on the ensemble: 39.8 mEh with the three excited singlets (`guanine_sa4.inp`),
33.0 mEh with the three triplets that the unprojected run averages over instead. The unprojected ensemble also
depends on the Davidson thresholds: with `$dav dE=1e-14 dR=1e-16` (and other CASSCF thresholds) the unprojected SA-4
averages S0, two triplets and one singlet (S^2 = 0 2 2 0, S0 at -539.5338). With the projection the ensemble is the
four lowest singlets whatever the thresholds. The unprojected SS run with these tight thresholds stopped after 250
Davidson iterations without convergence; the projected one converges.

## Tests

`tests/spin_proj/run_tests.py` (about 6 minutes; `--quick`, without guanine, about 2) checks the algebra of the
projector with `run_spinprojtest` (`make run_spinprojtest`): for every active space up to 7 orbitals, every
n_alp >= n_bet and every S, P_S is symmetric and idempotent, its trace is the number of CSFs, and the projectors of all S
sum to 1. Then it runs NOPT and checks that

- N2 at 2.0 A, CAS(6,6) CASCI, S = 0 to 3 with Ms = 0 to 3, and N2+ CAS(5,6), S = 1/2 to 5/2 with Ms = 1/2 to 5/2, give the
  lowest states of each S of the unprojected spectrum, and the same energies for every Ms;
- SA-CASSCF of CH2 (singlets, triplets, quintets), of the allyl radical (doublets, quartets) and of guanine (triplets)
  gives the same energies for every Ms;
- every projected root has |(S^2 - S(S+1)) c| < 1e-10;
- a `mult` the space does not hold, or more roots than it has states of that spin, stops with an error.
