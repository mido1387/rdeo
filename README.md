# RDEO — RDKit External Optimization

```text
    ║│▓▓▓▓▓   ║│▓▓▓    ║│▓▓▓▓▓   ║│▓▓▓          
    ║│     ▓  ║│   ▓   ║│       ║│    ▓         
    ║│     ▓  ║│    ▓  ║│       ║│    ▓         
    ║│▓▓▓▓    ║│    ▓  ║│▓▓     ║│    ▓         
    ║│    ▓   ║│   ▓   ║│       ║│   ▓          
    ║│     ▓  ║│▓▓▓    ║│▓▓▓▓▓   ║│▓▓▓          
                                                
                 "YEEHAW" 
                    °o                       
        ()            {)        ()            
          \        c==//\      /              
           \      /   |_|     /               
            \   ,/,   //'    /                
             ()══════||════()                 
            /        ~'      \                
           /                  \               
          /    ╔ MOLECULE ╗    \              
()------()     ╚ WRANGLER ╝     ()            
```

A batch conformer workflow that takes a list of SMILES and returns a small set of unique, energy-sorted conformers. Structure generation is handled by RDKit, geometry optimization is handed to ORCA, and duplicate removal is handled by CREST's `cregen`. The workflow was designed around **g-xTB** to balance speed and accuracy: the resulting geometries closely resemble ωB97X-V optimized structures at a small fraction of the cost. Any ORCA-accessible method can be used instead, including machine-learned interatomic potentials (MLIPs) driven through ORCA's external optimizer (`EXTOPT`) interface.

**Status:** preliminary release / work in progress. Interfaces and defaults may still change.

---

## Installation

This is installed on the python package index. The easiest way to install rdeo is through either pipx or uv.

For pipx:

```
pipx install rdeo
```
For uv:
```
uv tool install rdeo
```

## Workflow

1. **Embed:** RDKit builds the molecule from SMILES and generates conformers with ETKDGv3, followed by an optional MMFF94 pre-optimization.
2. **Dock explicit solvent (optional):** When `--nsolv > 0`, ORCA's `%solvator` docks explicit solvent molecules onto each conformer before optimization ("conformational chaperone", see [Dooley and Vyas, 2026](https://doi.org/10.1039/d6cp01697a)).
3. **Optimize:** Every conformer is optimized by ORCA using the selected engine (`gxtb` by default). Jobs run concurrently, and only converged optimizations are retained.
4. **Remove duplicates:** The converged ensemble is passed to CREST `cregen`, which removes duplicates and sorts by energy.
5. **Extract:** The top *N* unique conformers (5 by default) are written to the results directory, along with the full unique ensemble. If `--nsolv > 0`, both the solvated complexes and the stripped solute geometries are saved.

Charge and spin multiplicity are read from the SMILES, so anions, cations, and radicals are handled without extra flags. An inconsistent electron count is flagged before the calculation runs.

The number of conformers generated per molecule scales with the rotatable-bond count (heuristic based on [Ebejer et al., 2012](https://doi.org/10.1021/ci2004658); override with `-n`):

| Rotatable bonds | Conformers |
| :--- | :--- |
| ≤ 7 | 50 |
| 8–12 | 200 |
| ≥ 13 | 300 |

---

## Requirements

* Python 3.11+ with RDKit (handled as dependency)
* ORCA with the `XTB` and `EXTOPT` interfaces
* CREST for `cregen`
* For `gxtb`: an `xtb` build that accepts `--gxtb` ([grimme-lab/g-xtb](https://github.com/grimme-lab/g-xtb)) — see the [ORCA forum setup guide](https://orcaforum.kofo.mpg.de/forum/index.php?thread/26658-how-to-use-the-new-g-xtb-in-orca/&postID=110453#post110453)
* For `uma` / `aimnet2`: the corresponding external-tool client executable — see [faccts/orca-external-tools](https://github.com/faccts/orca-external-tools)

Tested with ORCA 6.1 and 7.0, CREST 3.0.2, OET 2.1.0 and 2.2.0, and RDKit 2024.03+.

---

## Configuration

All machine-specific settings live in environment variables, with reasonable defaults for most settings. Any setting that is missing produces an explicit error before a single conformer is generated:

```text
[CONFIG ERROR] Engine "uma" needs CONFIG["uma_client"] to be set.
    Edit the USER CONFIGURATION block at the top of this file, e.g.:
        "uma_client": "/home/you/env/bin/oet_client",
    Or override it for this run with --client.
```

There are reasonable defaults for most settings, the easiest way to change many settings at the same time is in a `.env` file. An example env file (`.env.rdeo_example`) that can be generated with the `--env` flag:

```
rdeo --env nothing
```

| Key | Description |
| :--- | :--- |
| `orca_binary` | ORCA executable — a bare name works if it is on `$PATH` |
| `crest_binary` | CREST executable, used for `cregen` |
| `engine` | Default optimization engine (see below) |
| `solvent` | Default solvent for `xtb2-alpb` and `--nsolv` (default: `water`) |
| `uma_client` | Path to the UMA external-tool client |
| `uma_params` | Flags passed through `Ext_Params`, e.g. `-d cuda` |
| `aimnet2_client` | Path to the AIMNet2 external-tool client |
| `aimnet2_params` | Flags passed through `Ext_Params` |
| `custom_keywords` | ORCA simple-input line for `--engine custom` |
| `custom_blocks` | Optional extra `%blocks` for `--engine custom` |
| `omp_threads_per_job` | OpenMP threads given to each ORCA job |
| `orca_nprocs` | `%pal nprocs` value; leave at `1` for xTB and MLIP engines |
| `max_name_length` | Names longer than this fall back to `mol_NNNN` tags |

Use `--dry-run` to write the ORCA inputs and stop, which is the quickest way to confirm a new configuration before committing a long batch.

---

## Optimization engines

Select an engine with `-e`/`--engine`, or set a default in `CONFIG["engine"]`.

| Engine | ORCA input generated | Notes |
| :--- | :--- | :--- |
| `gxtb` | `! XTB Opt` + `%xtb XTBINPUTSTRING "--gxtb"` | Default. Best speed/accuracy balance |
| `gfn2` | `! XTB2 Opt` | Cheap baseline, useful as a sanity check |
| `xtb2-alpb` | `! XTB2 Opt ALPB(<solvent>)` | GFN2-xTB with ALPB implicit solvation |
| `uma` | `! EXTOPT Opt` + `%method ProgExt ...` | Meta UMA MLIP; needs `uma_client` + running OET server |
| `aimnet2` | `! EXTOPT Opt` + `%method ProgExt ...` | AIMNet2 MLIP; needs `aimnet2_client` + running OET server |
| `custom` | Whatever `custom_keywords` defines | Any ORCA method, e.g. `! r2SCAN-3c Opt` |

Because the optimization step is just an ORCA input, the workflow is not limited to these engines. Anything ORCA can optimize — a composite method, a DFT functional with a solvation model, another external tool — works by setting `custom_keywords` and `custom_blocks`, or by adding an entry to `ENGINE_SPECS`. A new MLIP normally needs only its client path:

```bash
rdeo molecules.smi --engine uma --client /home/you/uma_env/bin/oet_client
```

---

## Usage

```bash
rdeo molecules.smi
rdeo molecules.smi --engine uma --threads 16 --rename
rdeo molecules.smi --engine xtb2-alpb --nsolv 1 --solvent water
rdeo molecules.smi --engine custom --top 10 --keep-intermediates
```

### Input format

A whitespace-separated `.smi` file — SMILES first, optional name after. Blank lines and `#` comments are ignored, unparseable SMILES are reported and skipped, and unnamed entries are given automatic `mol_NNNN` tags. The xyz2smiles.py utility can be used to loop through a folder of .xyz files and generate this required .smi file. 

```text
CCO                                   ethanol
OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F   PFPeA
[O-]C(=O)C(F)(F)C(F)(F)F              PFPrA_anion
```

### Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-e`, `--engine` | from `CONFIG` | `gxtb`, `gfn2`, `xtb2-alpb`, `uma`, `aimnet2`, `custom` |
| `--client` | from `CONFIG` | Override the MLIP client path for this run |
| `--client-params` | from `CONFIG` | Override the `Ext_Params` string for this run |
| `-n`, `--conformers` | `0` (heuristic) | Conformers to generate per molecule |
| `--nsolv` | `0` | Explicit solvent molecules docked before optimization and stripped after |
| `-s`, `--solvent` | from `CONFIG` | Solvent for ALPB and SOLVATOR |
| `-c`, `--top` | `5` | Unique conformers written per molecule |
| `-t`, `--threads` | `8` | ORCA jobs run concurrently |
| `-w`, `--workspace` | `batch_results` | Scratch directory |
| `-r`, `--results-dir` | `Results` | Output directory |
| `-k`, `--keep-intermediates` | off | Keep per-conformer ORCA jobs |
| `--rename` | off | Use `mol_NNNN` job names instead of the `.smi` names |
| `--no-mmff` | off | Skip the MMFF94 pre-optimization |
| `--timeout` | `120` | Seconds allowed for RDKit embedding per molecule |
| `--dry-run` | off | Write ORCA inputs and stop |
| `--random-coords` | off | Use random coordinates for RDKit embedding |
| `--orca-timeout` | None | Seconds allowed for each individual ORCA job |
| `--ewin` | None | Energy window in kcal/mol for CREGEN to exclude conformers |

### Naming and `--rename`

By default, names from the `.smi` file are reused as job names with unsafe characters replaced. Long chemical names can exceed path limits in ORCA or the filesystem; any name over `max_name_length` characters automatically falls back to a `mol_NNNN` tag, and `--rename` applies that style to every entry. Either way, `workspace/name_mapping.txt` records the mapping:

```text
Job_Name    Original_Name    SMILES
ethanol     ethanol          CCO
mol_0006    perfluoro...     C(F)(F)...
```

---

## Output

```text
Results/
  <name>_unique_conformers.xyz   full deduplicated, energy-sorted ensemble
  <name>_c0.xyz                  lowest-energy conformer
  <name>_c1.xyz ...              subsequent conformers, up to --top
  <name>_solvated_ensemble.xyz   (only when --nsolv > 0) solvated ensemble
  <name>_solvated_c0.xyz ...     (only when --nsolv > 0) top solvated complexes

batch_results/
  name_mapping.txt               job name <-> original name <-> SMILES
  <name>/                        per-molecule scratch (ensembles, reference)
```

Energies (Hartree) are written to the comment line of each xyz block. A molecule whose `<name>_unique_conformers.xyz` already exists in the results directory is skipped, so an interrupted batch can simply be rerun.

---

## Practical notes

* **Thread oversubscription:** `--threads` controls how many ORCA jobs run at once; each job gets `omp_threads_per_job` OpenMP threads. Leave the latter at `1` unless cores are spare, otherwise parallel xTB or MLIP jobs will fight over the machine. Due to g-xTB's current parallelization behavior, it performs best with `omp_threads_per_job = 1`.
* **Failed jobs:** Unconverged or failed ORCA conformer jobs are reported and dropped from the ensemble rather than aborting the batch. The run exits non-zero if any molecule fails outright.
* **OET server (UMA / AIMNet2):** `uma` and `aimnet2` require a running OET server before launching RDEO. Run `oet_server uma` or `oet_server aimnet2` from their respective virtual environments so ORCA can access the models (see [faccts/orca-external-tools](https://github.com/faccts/orca-external-tools)). If the first molecule fails with zero converged conformers under `uma` or `aimnet2`, RDEO aborts the batch immediately and prints a reminder.


---

## Roadmap

* Restart/resume across engines for direct method comparisons.

---

## Citation

To be added.

## License

[MIT License](LICENSE) — Copyright (c) 2026 Michael Dooley
