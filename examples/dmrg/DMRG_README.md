# DMRG-CASSCF backend (block2)

NOPT can drive the CAS-SCF active-space CI with a DMRG solver (the block2 backend)
instead of the native `aldet` full-CI. Select it per calculation with `cisolver=dmrg`
in `$CAS` plus a `$DMRG` group; the backend is opt-in at build time (off by default).

Minimal input:

```
$CAS n_s=1 w_state=all_1; cisolver=dmrg $END
$DMRG m=300 $END
```

See `examples/dmrg/{4ene,8ene,naphtalene,pBQ}` for worked RHF → CAS(aldet) → DMRG
inputs with reference logs.

## 1. Installing block2 compatible with NOPT

block2 must be built as a C++ shared library (`libblock2.so`) whose ABI matches the
flags NOPT compiles its block2 sources with. A mismatch either fails to link or
silently corrupts numerics.

### Download block2

https://github.com/block-hczhai/block2-preview


### Build `libblock2.so`

From the block2-preview root. The library's BLAS backend must match NOPT's `BLAS_LIB`, so
build the variant you need — or both, into separate prefixes.

OpenBLAS:

```
mkdir build_clib && cd build_clib
cmake .. -DBUILD_LIB=OFF -DBUILD_CLIB=ON -DUSE_MKL=OFF -DLARGE_BOND=ON \
         -DF77UNDERSCORE=ON -DUSE_OPENBLAS=ON \
         -DCMAKE_INSTALL_PREFIX=/opt/block2
make -j$(nproc) && make install
```

MKL:

```
mkdir build_clib_mkl && cd build_clib_mkl
cmake .. -DBUILD_LIB=OFF -DBUILD_CLIB=ON -DUSE_MKL=ON -DLARGE_BOND=ON \
         -DF77UNDERSCORE=OFF -DOMP_LIB=INTEL \
         -DCMAKE_INSTALL_PREFIX=/opt/block2_mkl
make -j$(nproc) && make install
```

- `BUILD_CLIB=ON` builds the C++ library + headers + CMake config (`BUILD_LIB` is the
  *python* extension — leave OFF). `cmake` configure needs a `python3` on PATH; runtime
  does not.
- `F77UNDERSCORE` is backend-dependent, not universal: block2 calls `FNAME(dgemm)`, which
  it spells `dgemm_` with the macro and `dgemm` without. OpenBLAS exports only `dgemm_`,
  while `mkl_blas.h` declares `dgemm` but no `dgemm_` — so ON for OpenBLAS, OFF for MKL.
  Either one wrong and NOPT won't link.
- `OMP_LIB=INTEL` is required for the MKL build: it is what makes block2 export
  `-D_HAS_INTEL_MKL=2`, which is what NOPT's Makefile compiles its block2 sources with.
  block2's default (`OMP_LIB=GNU`) exports `=1` instead, and the ABI will not match.
- `LARGE_BOND=ON` matches NOPT's build flags. The library is real-`double`
  (`USE_COMPLEX=OFF`), which is all CASSCF needs.
- The macros a build exports are recorded in its own
  `share/cmake/block2/block2Targets.cmake` (`INTERFACE_COMPILE_OPTIONS`) — the
  authority to check NOPT's flags against if a build misbehaves.

### Enable in NOPT

In your per-machine `Makefile.vars` (template: `Makefile_example.vars`):

```
USE_BLOCK2:=yes
BLOCK2_DIR:=/opt/block2
```

`BLOCK2_DIR` must point at the build matching `BLAS_LIB` (`/opt/block2_mkl` for
`BLAS_LIB:=mkl` above): the two are separate libraries, and pairing the wrong one is the
mismatch this section opens with.

Off (`no`) by default: a normal build links no block2, and `cisolver=dmrg` then exits.
The Makefile applies the matching ABI macros (including the by-hand
`-D_USE_GLOBAL_VARIABLE`) to the block2 sources automatically, tracking `BLAS_LIB` for the
backend-dependent ones. 

## 2. `$DMRG` group keywords

Default shown in parentheses.

### Core solve

- **m** *(required, > 0)* — MPS bond dimension; No default — must be
  set when `cisolver=dmrg`.
- **sweeps** *(40)* — maximum DMRG sweeps per CI solve.
- **sweep_tol** *(1e-8)* — sweep-to-sweep energy convergence threshold.
- **hf_occ** *(integral)* — initial MPS occupancy scheme. Only `integral` accepted.
- **schedule** *(default)* — bond-dimension / noise sweep schedule. Only `default` accepted.
- **save_dir** *(/dev/shm; /tmp on macOS)* — block2 scratch root (renormalized operators, MPS
  tensors). RAM-backed by default on Linux. In Docker, `/dev/shm` is capped at 64 MB unless the
  container gets `--shm-size` (see `dockerbuild/README.md`).
- **memory** *(1.0)* — size of block2's double stack, in GB. This is what a large active space
  or bond dimension exhausts; raise it if block2 aborts on a stack overflow.
- **low_m_opt** *(absent = auto)* — MPO simplification rule. `on` = faster MPO simplification for
  small-`m` / moderate-`K` runs: AD and the full B are stored explicitly (conj-free middle
  transform) at roughly +40% operator-stack memory. `off` = the memory-lean stock rule, deriving
  them by transpose. Absent = auto, by a threshold on `K^2*m^2` (`K` = active orbitals).
- **singlet_embedding** *(on)* — states with S > 0 are solved as a singlet: a fictitious spin S at
  the left end of the lattice is coupled to the active space. `on | off`. No effect on singlets.
- **high_s_rdm_rescale** *(off)* — scale the 1-, 2- and 3-RDMs of states with S > 0 to their exact
  traces. `on | off`. Of use only with `singlet_embedding=off` (see the hints).

### Localization & ordering

- **localize** *(off)* — localize the active orbitals before the solve. `off | pm`
  (Pipek-Mezey). `boys` parses but is not implemented.
- **loc_order** *(fiedler)* — orbital (site) ordering for the MPS lattice.
  `fiedler | gaopt | none`. `gaopt` is block2's genetic refinement of the Fiedler ordering
  (pyblock2 parameters, 64 deterministically seeded runs); it costs seconds to minutes to
  set up, growing with the active space, and can lower the mid-lattice bond dimension.
- **dump_loc_orbs** *(off)* — flag: presence writes the localized orbitals (GAMESS format)
  at iteration 0, then continues. The `=on`/`=off` value is ignored — the keyword's
  presence alone enables it.

### Warm start (reuse the converged MPS across CAS-SCF macro-iterations)

- **warm_start** *(on)* — reuse the previous macro-iteration's MPS as the next guess.
  `on | off`.
- **warm_sweeps** *(0 = auto)* — clean-sweep budget of a warm re-solve. `0` = auto = `sweeps/2`.
  Two noisy sweeps are prepended when `warm_noise_scale` is on.
- **warm_noise_scale** *(0 = off)* — noise of those two sweeps as a multiple of the last solve's
  discarded weight; below `1e-10` the re-solve stays noise-free.
- **warm_start_after** *(0)* — CI solves run cold before the localized frame is frozen
  and warm start begins.
- **warm_rotate** *(on)* — rotate the reused MPS into the new orbital basis.
  `on | off` (off = reuse tensors without rotation).
- **rot_m** *(0 = use m)* — bond dimension for the MPS-rotation time evolution.
- **rot_steps** *(1)* — time-evolution steps for the MPS rotation (dt = 1/rot_steps).

### Determinant read-out (leading CI configurations after convergence)

- **print_dets** *(on)* — report the leading determinants after convergence. `on | off`.
- **extract_m** *(0 = no compression)* — bond dimension the canonical MPS is compressed to
  before determinant enumeration. Compression is lossy (see below); the default extracts from
  the uncompressed MPS.
- **extract_cutoff** *(1e-3)* — magnitude cutoff for the determinant search; drops
  determinants below it.
- **det_rot_m** *(0 = auto)* — bond dimension for the localized→canonical rotation applied
  before read-out. auto = min(2m, 1500).
- **det_rot_steps** *(10)* — time-evolution steps for that read-out rotation.

## 3. Hints & known problems

### Hints

- **`localize=pm` is effectively required for convergence at moderate `m`.** PM-localizing
  the active space lowers MPS entanglement, so a modest bond dimension reaches FCI energy; 
- **`save_dir` defaults to `/dev/shm` (RAM).** Fast, but a large-`m` or long run can exhaust
  RAM; point it at a disk path for big active spaces.

- **CAS-SCF must be state-averaged (`method=1`, the default).** Separate minimization needs a
  2-RDM per state; the DMRG backend only forms their average. It is also not well defined here:
  block2 solves the roots of one spin in one shared renormalized basis, so the individual
  roots are not variational and minimizing orbitals against them separately is not a stationary
  point of anything. `method != 1` with `cisolver=dmrg` is rejected.
- **States of different spin (`mult=1 3`, `n_s=3 2`): each spin has its own basis of size `m`** and
  its own sweep logs, such as `dmrg/NAME_dmrg_scf_mult3_0.log`. Weights must be equal inside a spin;
  between spins they are free, 0 included. See `examples/spin_proj/SPIN_PROJ_README.md`.
- **States with S > 0 and `singlet_embedding=off`.** When `m` truncates, the density sweeps lose part
  of the norm of the state, so the RDMs miss electrons and the printed energies are too high.
  `high_s_rdm_rescale=on` restores the electron count and, for a single root, most of the energy; the
  RDMs themselves, and with them dipoles and PT energies, stay as inaccurate as before. With embedding
  the norm is kept. At equal `m` the two forms are different approximations: embedding usually gives
  the better CAS energies, PT energies at small `m` can be better or worse. They agree at large `m`.

### Known problems

- **A solve can miss a state** and give the next one instead. It starts from a random MPS, and a state lost in
  the first sweeps is often, but not always, found again later. This was seen mostly in small active spaces
  with canonical orbitals and a small `m`; there embedding can make it more frequent. `localize=pm` or a larger
  `m` helps. If in doubt, repeat the run: every run has another random start.
- **Small `extract_m` corrupts the determinant dump.** Setting `extract_m` > 0 compresses the
  converged MPS before enumerating determinants; if `extract_m` ≪ `m` the compression is lossy
  and, in certain systems, can trigger a segfault on the block2 side. The default (`0`) does not
  compress. If you do set it, watch the captured-weight table printed under the determinants —
  a note is emitted when too little of the CI vector is captured for the leading-configuration
  picture to mean anything.
