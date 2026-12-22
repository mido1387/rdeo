#!/usr/bin/env python3
"""
RDEO - RDKit External Optimization

Batch conformer generation and refinement:

    SMILES -> RDKit ETKDGv3 embedding -> (MMFF94 pre-optimization)
           -> (optional: ORCA SOLVATOR docks explicit solvent)
           -> ORCA geometry optimization (g-xTB, an MLIP, or any ORCA method)
           -> CREST cregen deduplication and energy sorting
           -> (optional: explicit solvent stripped back off)
           -> top-N unique conformers written to the results directory

Usage:
    rdeo molecules.smi
    rdeo molecules.smi --engine uma --threads 16 --rename
    rdeo molecules.smi --engine xtb2-alpb --nsolv 1
    rdeo molecules.smi --dry-run --random-coords --orca-timeout 600 --ewin 12.0

Before the first run, edit the USER CONFIGURATION block below.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import multiprocessing
import os
import queue
import shutil
import signal
import subprocess
import sys
import traceback
from dataclasses import dataclass
from dotenv import load_dotenv

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

__version__ = "0.2.1"


# =============================================================================
# USER CONFIGURATION
# -----------------------------------------------------------------------------
# Everything that depends on your machine lives here. Nothing below this block
# needs to be edited for normal use. Paths may be bare command names (resolved
# through $PATH) or absolute paths. Anything required but unset produces an
# explicit error before any calculation starts.
# =============================================================================
load_dotenv()
CONFIG = {
    # --- External programs -------------------------------------------------
    # Both are required. "orca" / "crest" work if they are already on $PATH.
    "orca_binary": os.environ.get("orca_binary", "orca"),
    "crest_binary": os.environ.get("crest_binary", "crest"),
    # --- Default optimization engine ---------------------------------------
    # One of: gxtb, gfn2, xtb2-alpb, uma, aimnet2, custom.
    # Override per run with --engine.
    "engine": os.environ.get("engine", "gxtb"),
    # --- Solvation ----------------------------------------------------------
    # Solvent used by the ALPB implicit model and, in the conformational
    # chaperone workflow (--nsolv > 0), by ORCA's SOLVATOR to pick the explicit
    # solvent molecule. Any solvent ORCA's ALPB model accepts works here.
    "solvent": os.environ.get("solvent", "water"),
    # --- MLIP external-tool clients ----------------------------------------
    # ORCA's EXTOPT interface calls an external executable that returns the
    # energy and gradient. Set the path for whichever MLIP you intend to use;
    # the other may be left empty.
    "uma_client": os.environ.get(
        "uma_client", ""
    ),  # e.g. "/home/you/uma_env/bin/oet_client"
    "uma_params": os.environ.get(
        "uma_params", "-d cuda"
    ),  # extra flags passed via Ext_Params
    "aimnet2_client": os.environ.get(
        "aimnet2_client", ""
    ),  # e.g. "/home/you/aimnet2_env/bin/oet_client"
    "aimnet2_params": os.environ.get("aimnet2_params", "-d cuda"),
    # --- Custom ORCA method ("--engine custom") -----------------------------
    # Any ORCA optimization works here; the rest of the workflow is unchanged.
    "custom_keywords": os.environ.get("custom_keywords", "! r2SCAN-3c Opt"),
    "custom_blocks": os.environ.get(
        "custom_blocks", ""
    ),  # optional extra %blocks, as a raw string
    # --- Resource control ---------------------------------------------------
    # Threads are ORCA jobs run concurrently. Each job is given this many
    # OpenMP threads; leave at 1 unless you have cores to spare, otherwise
    # parallel xtb/MLIP jobs will oversubscribe the machine.
    # NOTE: g-XTB performs much better with 1 omp per job and many threads
    "omp_threads_per_job": int(os.environ.get("omp_threads_per_job", 1)),
    "orca_nprocs": int(
        os.environ.get("orca_nprocs", 1)
    ),  # %pal nprocs; >1 only for real ORCA methods
    # --- Naming -------------------------------------------------------------
    # Long chemical names produce long paths, which ORCA and some filesystems
    # will not accept. Names longer than this fall back to mol_0001-style tags
    # (--rename applies that style to everything).
    "max_name_length": int(os.environ.get("max_name_length", 60)),
}

# =============================================================================
# END OF USER CONFIGURATION
# =============================================================================


def write_example_env(config_dict: dict):
    with open(".env.rdeo_example", "w") as env_file:
        env_file.write(
            "\n".join([f"{key}={value}" for key, value in config_dict.items()])
        )


class ConfigError(Exception):
    """Raised when the CONFIG block is incomplete or points at something missing."""


@dataclass
class Engine:
    """A resolved ORCA optimization engine: simple-input line plus input blocks."""

    name: str
    keywords: str
    blocks: str = ""

    def with_extras(self, extra_keywords: str = "", extra_blocks: str = "") -> "Engine":
        """Return a derived Engine with extra ORCA keywords and/or %blocks appended."""
        cleaned_kw = extra_keywords.strip().lstrip("!").strip()
        keywords = " ".join(
            part for part in (self.keywords.strip(), cleaned_kw) if part
        )
        blocks = "\n\n".join(
            part for part in (self.blocks.strip(), extra_blocks.strip()) if part
        )
        return Engine(name=self.name, keywords=keywords, blocks=blocks)


# Engine definitions. "requires" names CONFIG keys that must point at an
# existing executable. "solvation" records whether the engine carries a
# solvation model, which matters for the chaperone workflow. Templates are
# formatted against CONFIG.
ENGINE_SPECS = {
    "gxtb": {
        "description": "g-xTB through ORCA's xtb interface",
        "keywords": "! XTB Opt",
        "blocks": '%xtb\n  XTBINPUTSTRING "--gxtb"\nend',
        "requires": [],
        "solvation": False,
    },
    "gfn2": {
        "description": "GFN2-xTB (cheap baseline / sanity check)",
        "keywords": "! XTB2 Opt",
        "blocks": "",
        "requires": [],
        "solvation": False,
    },
    "xtb2-alpb": {
        "description": "GFN2-xTB with ALPB implicit solvation",
        "keywords": "! XTB2 Opt ALPB({solvent})",
        "blocks": "",
        "requires": [],
        "solvation": True,
    },
    "uma": {
        "description": "Meta UMA MLIP through ORCA's EXTOPT interface",
        "keywords": "! EXTOPT Opt",
        "blocks": '%method\n  ProgExt "{uma_client}"\n  Ext_Params "{uma_params}"\nend',
        "requires": ["uma_client"],
        "solvation": False,
    },
    "aimnet2": {
        "description": "AIMNet2 MLIP through ORCA's EXTOPT interface",
        "keywords": "! EXTOPT Opt",
        "blocks": '%method\n  ProgExt "{aimnet2_client}"\n  Ext_Params "{aimnet2_params}"\nend',
        "requires": ["aimnet2_client"],
        "solvation": False,
    },
    "custom": {
        "description": "Any ORCA method, defined by custom_keywords in CONFIG",
        "keywords": "{custom_keywords}",
        "blocks": "{custom_blocks}",
        "requires": [],
        # Unknown: a custom keyword line may or may not request solvation.
        "solvation": None,
    },
}

OET_ENGINES = ("uma", "aimnet2")
OET_SERVER_WARNING = (
    "uma and aimnet2 require an oet server, run oet_server uma or "
    "oet_server aimnet2 out of their respective virtual environments "
    "to allow orca to access these models."
)


# -----------------------------------------------------------------------------
# Configuration handling
# -----------------------------------------------------------------------------


def resolve_executable(config_key, value, purpose):
    """Turn a command name or path into a usable executable path, or explain why not."""
    if not value:
        raise ConfigError(
            f'CONFIG["{config_key}"] is empty, but {purpose} needs it.\n'
            f"    Edit the USER CONFIGURATION block at the top of this file, e.g.:\n"
            f'        "{config_key}": "/full/path/to/executable",'
        )

    resolved = shutil.which(value)
    if resolved is None:
        raise ConfigError(
            f'CONFIG["{config_key}"] is set to "{value}", which is not an '
            f"executable on this machine ({purpose}).\n"
            f"    Either put it on your $PATH or give the full path in the "
            f"USER CONFIGURATION block."
        )
    return resolved


def build_engine(name, config, dry_run=False):
    """Validate the requested engine against CONFIG and return a ready-to-use Engine."""
    if name not in ENGINE_SPECS:
        raise ConfigError(
            f'Unknown engine "{name}". Available: {", ".join(sorted(ENGINE_SPECS))}.'
        )

    spec = ENGINE_SPECS[name]

    for key in spec["requires"]:
        purpose = f'engine "{name}"'
        if not config.get(key):
            raise ConfigError(
                f'Engine "{name}" needs CONFIG["{key}"] to be set.\n'
                f"    Edit the USER CONFIGURATION block at the top of this file, e.g.:\n"
                f'        "{key}": "/home/you/env/bin/oet_client",\n'
                f"    Or override it for this run with --client."
            )
        # In a dry run the client is never called, so existence is a warning only.
        if dry_run:
            if shutil.which(config[key]) is None:
                print(
                    f'  [WARNING] CONFIG["{key}"] = "{config[key]}" is not executable '
                    f"(ignored for --dry-run)."
                )
        else:
            resolve_executable(key, config[key], purpose)

    keywords = spec["keywords"].format(**config).strip()
    blocks = spec["blocks"].format(**config).strip()

    if name == "custom" and not keywords:
        raise ConfigError(
            'Engine "custom" needs CONFIG["custom_keywords"] to be set, '
            'e.g. "! r2SCAN-3c Opt".'
        )

    nprocs = int(config.get("orca_nprocs", 1))
    if nprocs > 1:
        pal = f"%pal\n  nprocs {nprocs}\nend"
        blocks = f"{pal}\n\n{blocks}".strip()

    return Engine(name=name, keywords=keywords, blocks=blocks)


# -----------------------------------------------------------------------------
# Conformer generation
# -----------------------------------------------------------------------------


def get_heuristic_conformer_count(smiles):
    """Scale the conformer count with rotatable-bond count."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 200

    try:
        temp = Chem.RemoveHs(mol)
    except Exception:
        temp = mol

    try:
        n_rotatable = rdMolDescriptors.CalcNumRotatableBonds(temp)
    except Exception:
        n_rotatable = 8

    if n_rotatable <= 7:
        return 50
    elif n_rotatable <= 12:
        return 200
    return 300


def _conformer_worker(
    smiles, num_confs, pre_optimize, out_queue, use_random_coords=False, random_seed=42
):
    """Embedding runs in a subprocess so a hung ETKDG call can be killed."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        out_queue.put(None)
        return

    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.useRandomCoords = use_random_coords

    cids = AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params)
    print(f"  Generated {len(cids)} conformers.")

    if len(cids) == 0:
        out_queue.put(None)
        return

    if pre_optimize:
        print("  Pre-optimizing conformers with MMFF94...")
        try:
            AllChem.MMFFOptimizeMoleculeConfs(mol)
        except Exception:
            pass

    out_queue.put(mol.ToBinary())


def generate_conformers_with_timeout(
    smiles,
    num_confs=200,
    pre_optimize=True,
    timeout=120,
    use_random_coords=False,
    random_seed=42,
):
    ctx = multiprocessing.get_context("spawn")
    out_queue = ctx.Queue()

    p = ctx.Process(
        target=_conformer_worker,
        args=(
            smiles,
            num_confs,
            pre_optimize,
            out_queue,
            use_random_coords,
            random_seed,
        ),
    )
    p.start()

    try:
        binary_mol = out_queue.get(timeout=timeout)
        p.join()
        return Chem.Mol(binary_mol) if binary_mol is not None else None
    except queue.Empty:
        print(f"  [TIMEOUT] RDKit did not finish within {timeout} s. Terminating task.")
        p.terminate()
        p.join()
        return None


def get_charge_and_multiplicity(mol):
    """
    Derive total charge and spin multiplicity from the RDKit mol rather than
    assuming a neutral closed-shell species.
    """
    charge = Chem.GetFormalCharge(mol)
    n_radical = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    multiplicity = n_radical + 1

    # An even electron count needs an odd multiplicity and vice versa. If this
    # trips, the SMILES is wrong and every energy from this molecule would be
    # meaningless -- better to see it now than after the batch finishes.
    n_electrons = sum(a.GetAtomicNum() for a in mol.GetAtoms()) - charge
    if (n_electrons % 2) == (multiplicity % 2):
        print(
            f"  [WARNING] {n_electrons} electrons is inconsistent with "
            f"charge {charge:+d} / multiplicity {multiplicity}. Check the SMILES."
        )

    return charge, multiplicity


# -----------------------------------------------------------------------------
# ORCA input / execution
# -----------------------------------------------------------------------------


def inline_geometry(mol, conf_id, charge=0, multiplicity=1):
    """Render one RDKit conformer as an inline ORCA coordinate block."""
    conf = mol.GetConformer(conf_id)

    coords = []
    for i, atom in enumerate(mol.GetAtoms()):
        pos = conf.GetAtomPosition(i)
        coords.append(
            f"  {atom.GetSymbol():<2} {pos.x:>10.5f} {pos.y:>10.5f} {pos.z:>10.5f}"
        )

    return "\n".join([f"* xyz {charge} {multiplicity}", *coords, "*"])


def inline_geometry_from_xyz_block(block, charge=0, multiplicity=1):
    """Render one (n_atoms, comment, atom_lines) block as an inline ORCA block."""
    _, _, atom_lines = block
    coords = [f"  {line.strip()}" for line in atom_lines if line.strip()]
    return "\n".join([f"* xyz {charge} {multiplicity}", *coords, "*"])


def xyzfile_geometry(xyz_path, charge=0, multiplicity=1):
    """
    Render an ORCA coordinate block that reads an existing .xyz file. Only the
    basename is used, so the job must run in the directory holding that file.
    """
    return f"* xyzfile {charge} {multiplicity} {os.path.basename(xyz_path)}"


def write_orca_input(filename, keywords, blocks, geometry):
    """Assemble a complete ORCA input from its three parts."""
    input_text = "\n\n".join(s for s in (keywords, blocks, geometry) if s) + "\n"
    with open(filename, "w") as f:
        f.write(input_text)


def write_optimization_input(filename, engine, geometry):
    """Write an optimization input for the selected engine."""
    write_orca_input(filename, engine.keywords, engine.blocks, geometry)


def write_solvator_input(filename, geometry, solvent, nsolv):
    """
    Write a SOLVATOR docking input: GFN2-xTB with ALPB implicit solvation plus
    a %solvator block. No Opt keyword -- this step only docks the explicit
    solvent molecules, which the optimization step then relaxes. SOLVATOR takes
    the explicit solvent species from the ALPB solvent given here.
    """
    write_orca_input(
        filename,
        f"! XTB2 ALPB({solvent})",
        f"%solvator\n  nsolv {nsolv}\nend",
        geometry,
    )


def run_orca(input_file, orca_binary, omp_threads=1, timeout=None):
    """
    Run a single ORCA job. The job runs inside its own directory with a bare
    basename, which keeps paths short and scratch files local.
    """
    job_dir = os.path.dirname(os.path.abspath(input_file))
    basename = os.path.basename(input_file)
    output_file = os.path.splitext(input_file)[0] + ".out"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)

    with open(output_file, "w") as out:
        proc = subprocess.Popen(
            [orca_binary, basename],
            cwd=job_dir,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=(os.name == "posix"),
        )
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.wait()
            out.write(
                f"\n[TIMEOUT] ORCA job exceeded {timeout} s and was terminated.\n"
            )
            return input_file, False

    return input_file, returncode == 0


def run_orca_batch(input_files, orca_binary, max_workers, omp_threads=1, timeout=None):
    """Run ORCA jobs concurrently and report how many failed."""
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(run_orca, f, orca_binary, omp_threads, timeout)
            for f in input_files
        ]
        for future in concurrent.futures.as_completed(futures):
            try:
                path, ok = future.result()
            except Exception as exc:
                failures += 1
                print(f"  [ERROR] ORCA job raised an exception: {exc}")
                continue
            if not ok:
                failures += 1

    if failures:
        print(
            f"  [WARNING] {failures}/{len(input_files)} ORCA jobs exited with an error."
        )
    return failures


# -----------------------------------------------------------------------------
# Ensemble assembly
# -----------------------------------------------------------------------------


def collect_optimized_conformers(job_dir):
    """
    Parse the finished ORCA jobs and return [(energy, xyz_block)] sorted by
    energy. Only jobs that converged normally are accepted. The xyz comment
    line is replaced by the energy, which is what cregen reads.
    """
    entries = []

    out_files = sorted(glob.glob(os.path.join(job_dir, "*.out")))
    if not out_files:
        print("  Error: no ORCA output files found.")
        return entries

    for out_file in out_files:
        xyz_file = os.path.splitext(out_file)[0] + ".xyz"

        energy = None
        converged = False
        with open(out_file, "r", errors="replace") as f:
            for line in f:
                if "FINAL SINGLE POINT ENERGY" in line:
                    try:
                        energy = float(line.split()[-1])
                    except ValueError:
                        energy = None
                elif "THE OPTIMIZATION HAS CONVERGED" in line:
                    converged = True

        if not converged or energy is None or not os.path.exists(xyz_file):
            continue

        with open(xyz_file, "r") as f:
            lines = f.readlines()
        if len(lines) < 3:
            continue

        lines[1] = f"{energy:.8f}\n"
        entries.append((energy, "".join(lines)))

    entries.sort(key=lambda item: item[0])
    print(f"  Collated {len(entries)}/{len(out_files)} converged conformers.")
    return entries


def write_ensemble(entries, path):
    with open(path, "w") as f:
        for _, block in entries:
            f.write(block)


def run_cregen(
    reference_xyz, ensemble_xyz, output_xyz, crest_binary, ewin=None, timeout=None
):
    """Deduplicate and sort the ensemble with CREST's cregen."""
    print("  Running CREST cregen to filter duplicates...")

    work_dir = os.path.dirname(os.path.abspath(ensemble_xyz))
    cmd = [
        crest_binary,
        os.path.relpath(os.path.abspath(reference_xyz), work_dir),
        "--cregen",
        os.path.relpath(os.path.abspath(ensemble_xyz), work_dir),
    ]
    if ewin is not None:
        cmd.extend(["--ewin", str(ewin)])

    try:
        result = subprocess.run(
            cmd,
            cwd=work_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"  [TIMEOUT] CREST cregen exceeded {timeout} s and was terminated.")
        return False

    if result.returncode != 0:
        print("  Error: CREST cregen failed. Last lines of its output:")
        for line in result.stdout.strip().splitlines()[-5:]:
            print(f"    {line}")
        return False

    candidates = [
        os.path.join(work_dir, f"{os.path.basename(ensemble_xyz)}.sorted"),
        os.path.join(work_dir, "crest_ensemble.xyz"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            shutil.move(candidate, output_xyz)
            return True

    print("  Error: cregen finished but produced no sorted ensemble.")
    return False


def read_xyz_blocks(path):
    """Split a multi-structure xyz file into [(n_atoms, comment, atom_lines)]."""
    blocks = []
    with open(path, "r") as f:
        while True:
            first_line = f.readline()
            if not first_line.strip():
                break
            n_atoms = int(first_line.strip())
            comment = f.readline()
            atom_lines = [f.readline() for _ in range(n_atoms)]
            blocks.append((n_atoms, comment.rstrip("\n"), atom_lines))
    return blocks


def write_xyz_blocks(blocks, path):
    """Write [(n_atoms, comment, atom_lines)] back out as a multi-structure xyz."""
    with open(path, "w") as f:
        for n_atoms, comment, atom_lines in blocks:
            f.write(f"{n_atoms}\n{comment}\n")
            for line in atom_lines:
                f.write(line if line.endswith("\n") else line + "\n")


def extract_top_conformers(unique_xyz_path, results_dir, base_name, top_n=5):
    """Copy the full unique ensemble and split out the lowest-energy structures."""
    print(f"  Extracting top {top_n} conformers...")

    shutil.copy(
        unique_xyz_path, os.path.join(results_dir, f"{base_name}_unique_conformers.xyz")
    )

    extracted = []
    with open(unique_xyz_path, "r") as f:
        for i in range(top_n):
            first_line = f.readline()
            if not first_line.strip():
                break

            num_atoms = int(first_line.strip())
            block = [first_line] + [f.readline() for _ in range(num_atoms + 1)]

            out_path = os.path.join(results_dir, f"{base_name}_c{i}.xyz")
            with open(out_path, "w") as out_f:
                out_f.writelines(block)
            extracted.append(out_path)

    return extracted


# -----------------------------------------------------------------------------
# Conformational chaperone (explicit solvation)
# -----------------------------------------------------------------------------


def run_solvator_stage(mol, chem_dir, job_dir, settings, charge=0, multiplicity=1):
    """
    Chaperone step 1: dock explicit solvent onto every RDKit conformer with
    ORCA's SOLVATOR, before any optimization happens.

    The docked complexes are copied into the optimization job directory as
    conf_<id>_start.xyz. SOLVATOR jobs live in their own directory so their
    outputs are never mistaken for optimization results.

    Returns [(conf_id, start_xyz_path)] for the conformers that were solvated.
    """
    solv_dir = os.path.join(chem_dir, "solvator_jobs")
    if os.path.exists(solv_dir):
        shutil.rmtree(solv_dir, ignore_errors=True)
    os.makedirs(solv_dir, exist_ok=True)

    inputs = []
    for conf_id in range(mol.GetNumConformers()):
        inp_file = os.path.join(solv_dir, f"solv_{conf_id}.inp")
        write_solvator_input(
            inp_file,
            inline_geometry(mol, conf_id, charge, multiplicity),
            settings.solvent,
            settings.nsolv,
        )
        inputs.append((conf_id, inp_file))

    if settings.dry_run:
        print(
            f"  [DRY RUN] Wrote {len(inputs)} SOLVATOR inputs to {solv_dir}; "
            f"optimization inputs are written from their output."
        )
        return []

    print(
        f"  Docking {settings.nsolv} x {settings.solvent} onto "
        f"{len(inputs)} conformers..."
    )
    run_orca_batch(
        [path for _, path in inputs],
        settings.orca_binary,
        settings.threads,
        settings.omp_threads,
        timeout=settings.orca_timeout,
    )

    solvated = []
    for conf_id, inp_file in inputs:
        produced = os.path.splitext(inp_file)[0] + ".solvator.xyz"
        if not os.path.exists(produced):
            continue
        start_xyz = os.path.join(job_dir, f"conf_{conf_id}_start.xyz")
        shutil.copy(produced, start_xyz)
        solvated.append((conf_id, start_xyz))

    print(f"  Solvated {len(solvated)}/{len(inputs)} conformers.")

    if not settings.keep_intermediates:
        shutil.rmtree(solv_dir, ignore_errors=True)

    return solvated


def strip_solvent(blocks, solute_symbols):
    """
    Chaperone step 3: remove the docked solvent again.

    SOLVATOR appends the solvent after the solute, so the solute is the first
    len(solute_symbols) atoms. That ordering is verified against the element
    sequence rather than assumed -- silently keeping the wrong atoms would
    produce plausible-looking garbage.
    """
    stripped = []
    n_solute = len(solute_symbols)

    for n_atoms, comment, atom_lines in blocks:
        if n_atoms < n_solute:
            continue
        symbols = [line.split()[0] for line in atom_lines[:n_solute]]
        if symbols != solute_symbols:
            print(
                "  [WARNING] Solute atoms are not the leading atoms of a "
                "solvated structure; dropping it instead of stripping the "
                "wrong atoms."
            )
            continue
        stripped.append((n_solute, comment, atom_lines[:n_solute]))

    return stripped


def save_chaperone_results(unique_xyz, results_dir, base_name, solute_symbols, top_n=5):
    """
    Save both halves of the chaperone run. The stripped solute geometries use
    the same names as the bare workflow, so downstream tooling does not care
    which mode produced them; the solvated complexes are saved alongside.

    Energies on the comment lines are complex energies in both cases -- the
    solute geometry is a stripped complex, not a separately optimized solute.
    """
    blocks = read_xyz_blocks(unique_xyz)
    if not blocks:
        print("  Error: the unique ensemble is empty.")
        return []

    shutil.copy(
        unique_xyz, os.path.join(results_dir, f"{base_name}_solvated_ensemble.xyz")
    )
    for i, block in enumerate(blocks[:top_n]):
        write_xyz_blocks(
            [block], os.path.join(results_dir, f"{base_name}_solvated_c{i}.xyz")
        )

    stripped = strip_solvent(blocks, solute_symbols)
    if not stripped:
        print("  Error: no structure survived solvent stripping.")
        return []

    print(f"  Extracting top {top_n} conformers (solvated and stripped)...")
    write_xyz_blocks(
        stripped, os.path.join(results_dir, f"{base_name}_unique_conformers.xyz")
    )

    extracted = []
    for i, block in enumerate(stripped[:top_n]):
        out_path = os.path.join(results_dir, f"{base_name}_c{i}.xyz")
        write_xyz_blocks([block], out_path)
        extracted.append(out_path)

    return extracted


# -----------------------------------------------------------------------------
# Per-molecule driver
# -----------------------------------------------------------------------------


@dataclass
class Settings:
    engine: Engine
    orca_binary: str
    crest_binary: str
    workspace: str
    results_dir: str
    n_conformers: int
    top_n: int
    threads: int
    omp_threads: int
    timeout: int
    mmff: bool
    keep_intermediates: bool
    dry_run: bool
    nsolv: int
    solvent: str
    random_coords: bool = False
    random_seed: int = 42
    orca_timeout: int | None = None
    ewin: float | None = None


def process_molecule(smiles, job_name, original_name, settings, index=1, total=1):
    """
    Run the full workflow for one molecule.
    Returns 'done', 'skipped', 'failed', or 'failed_opt' (when ORCA optimization
    produced zero converged conformers).
    """
    final_file = os.path.join(settings.results_dir, f"{job_name}_unique_conformers.xyz")
    label = (
        original_name
        if job_name == original_name
        else f"{original_name} (as {job_name})"
    )
    progress = f"[{index}/{total}]"

    if os.path.exists(final_file):
        print(f"\n--- {progress} Skipping: {label} - already processed ---")
        return "skipped"

    print(f"\n--- {progress} Processing: {label} ---")
    chem_dir = os.path.join(settings.workspace, job_name)
    job_dir = os.path.join(chem_dir, "orca_jobs")
    if os.path.exists(job_dir):
        shutil.rmtree(job_dir, ignore_errors=True)
    os.makedirs(job_dir, exist_ok=True)

    try:
        target_confs = (
            settings.n_conformers
            if settings.n_conformers > 0
            else get_heuristic_conformer_count(smiles)
        )
        print(f"  Targeting {target_confs} initial conformers.")

        mol = generate_conformers_with_timeout(
            smiles,
            num_confs=target_confs,
            pre_optimize=settings.mmff,
            timeout=settings.timeout,
            use_random_coords=settings.random_coords,
            random_seed=settings.random_seed,
        )
        if mol is None:
            print("  Error: conformer generation produced nothing.")
            return "failed"

        charge, multiplicity = get_charge_and_multiplicity(mol)
        print(f"  Charge {charge:+d}, multiplicity {multiplicity}.")

        # Recorded before solvation so the solute can be identified again
        # inside the solvated complex.
        solute_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]

        input_files = []
        if settings.nsolv > 0:
            solvated = run_solvator_stage(
                mol,
                chem_dir,
                job_dir,
                settings,
                charge=charge,
                multiplicity=multiplicity,
            )
            if settings.dry_run:
                return "done"
            if not solvated:
                print("  Error: SOLVATOR produced no solvated structures.")
                return "failed"

            print(f"  Writing ORCA inputs ({settings.engine.name})...")
            for conf_id, start_xyz in solvated:
                inp_file = os.path.join(job_dir, f"conf_{conf_id}.inp")
                write_optimization_input(
                    inp_file,
                    settings.engine,
                    xyzfile_geometry(start_xyz, charge, multiplicity),
                )
                input_files.append(inp_file)
        else:
            print(f"  Writing ORCA inputs ({settings.engine.name})...")
            for conf_id in range(mol.GetNumConformers()):
                inp_file = os.path.join(job_dir, f"conf_{conf_id}.inp")
                write_optimization_input(
                    inp_file,
                    settings.engine,
                    inline_geometry(mol, conf_id, charge, multiplicity),
                )
                input_files.append(inp_file)

            if settings.dry_run:
                print(
                    f"  [DRY RUN] Wrote {len(input_files)} inputs to {job_dir}; "
                    f"stopping before ORCA."
                )
                return "done"

        print(
            f"  Running {len(input_files)} ORCA jobs on {settings.threads} workers..."
        )
        run_orca_batch(
            input_files,
            settings.orca_binary,
            settings.threads,
            settings.omp_threads,
            timeout=settings.orca_timeout,
        )

        entries = collect_optimized_conformers(job_dir)
        if not entries:
            print("  Error: no conformer survived optimization.")
            return "failed_opt"

        ensemble_xyz = os.path.join(chem_dir, "all_optimized_conformers.xyz")
        write_ensemble(entries, ensemble_xyz)

        # The lowest-energy structure is the topology reference for cregen;
        # picking an arbitrary file risks referencing a broken geometry.
        reference_xyz = os.path.join(chem_dir, "reference.xyz")
        write_ensemble(entries[:1], reference_xyz)

        unique_xyz = os.path.join(chem_dir, f"{job_name}_unique_conformers.xyz")
        if not run_cregen(
            reference_xyz,
            ensemble_xyz,
            unique_xyz,
            settings.crest_binary,
            ewin=settings.ewin,
        ):
            return "failed"

        if settings.nsolv > 0:
            saved = save_chaperone_results(
                unique_xyz,
                settings.results_dir,
                job_name,
                solute_symbols,
                top_n=settings.top_n,
            )
            if not saved:
                return "failed"
        else:
            extract_top_conformers(
                unique_xyz, settings.results_dir, job_name, top_n=settings.top_n
            )
        return "done"

    except Exception as exc:
        print(f"  CRITICAL ERROR: processing failed ({exc})")
        traceback.print_exc()
        return "failed"

    finally:
        if not settings.keep_intermediates and not settings.dry_run:
            shutil.rmtree(job_dir, ignore_errors=True)


# -----------------------------------------------------------------------------
# Input parsing and naming
# -----------------------------------------------------------------------------


def sanitize_name(name):
    """Filesystem-safe version of a name, kept as close to the original as possible."""
    cleaned = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name))
    return cleaned.strip("._") or "unnamed"


def parse_smi_file(filepath):
    """
    Read a whitespace-separated .smi file. The first field is the SMILES; any
    remaining fields are joined into the name. Lines with only a SMILES get an
    automatic name.
    """
    chemicals = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        for line_num, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            smiles = parts[0]
            name = (
                "_".join(parts[1:])
                if len(parts) > 1
                else f"mol_{len(chemicals) + 1:04d}"
            )

            if Chem.MolFromSmiles(smiles) is None:
                print(
                    f"  [WARNING] Line {line_num}: RDKit cannot parse '{smiles}'. Skipping."
                )
                continue

            chemicals.append((smiles, name))

    return chemicals


def assign_job_names(chemicals, rename=False, max_length=60):
    """
    Map each molecule to a filesystem-safe, unique job name.

    Long names are the practical problem here: they become long directory and
    scratch-file paths, which ORCA and some filesystems reject. Anything over
    max_length falls back to a mol_NNNN tag, and --rename applies that style to
    every entry.
    """
    jobs = []
    seen = {}

    for index, (smiles, original_name) in enumerate(chemicals, 1):
        if rename:
            job_name = f"mol_{index:04d}"
        else:
            job_name = sanitize_name(original_name)
            if len(job_name) > max_length:
                job_name = f"mol_{index:04d}"
                print(
                    f"  [INFO] '{original_name}' exceeds {max_length} characters "
                    f"-> using '{job_name}'."
                )

        # A repeated name would collide on disk and silently trip the
        # "already processed" skip, so disambiguate and say so loudly.
        if job_name in seen:
            seen[job_name] += 1
            job_name = f"{job_name}__dup{seen[job_name]}"
            print(
                f"  [WARNING] Duplicate name '{original_name}' -> using '{job_name}'."
            )
        else:
            seen[job_name] = 0

        jobs.append((smiles, original_name, job_name))

    return jobs


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------


def build_parser():
    engine_list = ", ".join(
        f"{k} ({v['description']})" for k, v in ENGINE_SPECS.items()
    )
    parser = argparse.ArgumentParser(
        description="RDEO - batch conformer generation with external optimization.",
        epilog=f"Engines: {engine_list}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_file", help="Path to the .smi file (SMILES [name] per line)"
    )
    parser.add_argument(
        "-e",
        "--engine",
        default=None,
        choices=sorted(ENGINE_SPECS),
        help=f'Optimization engine (default: CONFIG["engine"] = {CONFIG["engine"]})',
    )
    parser.add_argument(
        "--client", default=None, help="Override the MLIP client path for this run"
    )
    parser.add_argument(
        "--client-params",
        default=None,
        help="Override the MLIP Ext_Params string for this run",
    )
    parser.add_argument(
        "-n",
        "--conformers",
        type=int,
        default=0,
        help="Conformers to generate (0 = rotatable-bond heuristic)",
    )
    parser.add_argument(
        "--nsolv",
        type=int,
        default=0,
        help="Explicit solvent molecules docked before optimization "
        "and stripped after (0 = no explicit solvent)",
    )
    parser.add_argument(
        "-s",
        "--solvent",
        default=None,
        help=f"Solvent for ALPB and SOLVATOR "
        f'(default: CONFIG["solvent"] = {CONFIG["solvent"]})',
    )
    parser.add_argument(
        "-c",
        "--top",
        type=int,
        default=5,
        help="Unique conformers written per molecule (default: 5)",
    )
    parser.add_argument(
        "-t", "--threads", type=int, default=8, help="Parallel ORCA jobs (default: 8)"
    )
    parser.add_argument(
        "-w",
        "--workspace",
        default="batch_results",
        help="Scratch directory (default: batch_results)",
    )
    parser.add_argument(
        "-r",
        "--results-dir",
        default="Results",
        help="Output directory (default: Results)",
    )
    parser.add_argument(
        "-k",
        "--keep-intermediates",
        action="store_true",
        help="Keep per-conformer ORCA jobs instead of deleting them",
    )
    parser.add_argument(
        "--rename",
        action="store_true",
        help="Use mol_0001-style job names instead of the .smi names",
    )
    parser.add_argument(
        "--no-mmff", action="store_true", help="Skip the MMFF94 pre-optimization"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Seconds allowed for RDKit embedding per molecule (default: 120)",
    )
    parser.add_argument(
        "--random-coords",
        action="store_true",
        help="Use RDKit ETKDGv3 random-coordinate embedding (helps strained rings/cages)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for RDKit conformer generation (default: 42)",
    )
    parser.add_argument(
        "--orca-timeout",
        type=int,
        default=0,
        help="Per-conformer ORCA timeout in seconds (0 = no timeout)",
    )
    parser.add_argument(
        "--ewin",
        type=float,
        default=None,
        help="CREST cregen energy window in kcal/mol (default: CREST built-in 6.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write ORCA inputs and stop, without running anything",
    )
    parser.add_argument("--version", action="version", version=f"RDEO {__version__}")
    parser.add_argument(
        "--env", action="store_true", help="Generate example environment file."
    )
    return parser


def main():
    args = build_parser().parse_args()

    config = dict(CONFIG)
    engine_name = args.engine or config["engine"]

    # CLI overrides for the MLIP client, so a path can be tested without editing
    # the file.
    if args.client:
        config[f"{engine_name}_client"] = args.client
    if args.client_params:
        config[f"{engine_name}_params"] = args.client_params
    if args.solvent:
        config["solvent"] = args.solvent

    if args.env:
        write_example_env(config)

    if not os.path.isfile(args.input_file):
        sys.exit(f"[ERROR] Input file not found: {args.input_file}")

    if args.nsolv < 0:
        sys.exit("[ERROR] --nsolv cannot be negative.")

    # Fail on a broken configuration before generating a single conformer.
    try:
        engine = build_engine(engine_name, config, dry_run=args.dry_run)
        if args.dry_run:
            orca_binary = config["orca_binary"]
            crest_binary = config["crest_binary"]
            for key in ("orca_binary", "crest_binary"):
                if shutil.which(config[key]) is None:
                    print(
                        f'  [WARNING] CONFIG["{key}"] = "{config[key]}" not found '
                        f"(ignored for --dry-run)."
                    )
        else:
            orca_binary = resolve_executable(
                "orca_binary", config["orca_binary"], "the optimization step"
            )
            crest_binary = resolve_executable(
                "crest_binary", config["crest_binary"], "the cregen deduplication step"
            )
    except ConfigError as exc:
        sys.exit(f"\n[CONFIG ERROR] {exc}\n")

    # The chaperone docks explicit solvent, but the complex is then relaxed by
    # the selected engine. g-xTB and the MLIPs have no solvation model, so the
    # explicit solvent would be optimized in vacuum -- a valid choice, but not
    # the implicit+explicit sampling the chaperone is usually run for.
    if args.nsolv > 0 and ENGINE_SPECS[engine_name]["solvation"] is False:
        print(
            f'  [NOTE] Engine "{engine_name}" has no solvation model, so the '
            f"solvated complex will be optimized in vacuum.\n"
            f"         Use --engine xtb2-alpb for implicit + explicit solvation."
        )

    chemicals = parse_smi_file(args.input_file)
    if not chemicals:
        sys.exit(f"[ERROR] No valid molecules found in {args.input_file}")

    os.makedirs(args.workspace, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    jobs = assign_job_names(
        chemicals, rename=args.rename, max_length=int(config["max_name_length"])
    )

    mapping_path = os.path.join(args.workspace, "name_mapping.txt")
    with open(mapping_path, "w") as f:
        f.write("Job_Name\tOriginal_Name\tSMILES\n")
        for smiles, original_name, job_name in jobs:
            f.write(f"{job_name}\t{original_name}\t{smiles}\n")

    settings = Settings(
        engine=engine,
        orca_binary=orca_binary,
        crest_binary=crest_binary,
        workspace=args.workspace,
        results_dir=args.results_dir,
        n_conformers=args.conformers,
        top_n=args.top,
        threads=args.threads,
        omp_threads=int(config["omp_threads_per_job"]),
        timeout=args.timeout,
        mmff=not args.no_mmff,
        keep_intermediates=args.keep_intermediates,
        dry_run=args.dry_run,
        nsolv=args.nsolv,
        solvent=config["solvent"],
        random_coords=args.random_coords,
        random_seed=args.seed,
        orca_timeout=args.orca_timeout if args.orca_timeout > 0 else None,
        ewin=args.ewin,
    )

    print(f"RDEO {__version__}")
    print(f"  Engine     : {engine.name} ({ENGINE_SPECS[engine.name]['description']})")
    print(f"  Molecules  : {len(jobs)} from {args.input_file}")
    print(f"  Workspace  : {os.path.abspath(args.workspace)}")
    print(f"  Results    : {os.path.abspath(args.results_dir)}")
    print(f"  Name map   : {mapping_path}")
    if args.nsolv > 0:
        print(
            f"  Solvation  : chaperone, {args.nsolv} x {config['solvent']} "
            f"docked then stripped"
        )
    if args.dry_run:
        print("  Mode       : dry run (inputs only)")

    tally = {"done": 0, "skipped": 0, "failed": 0}
    total_jobs = len(jobs)
    for idx, (smiles, original_name, job_name) in enumerate(jobs, 1):
        status = process_molecule(
            smiles, job_name, original_name, settings, index=idx, total=total_jobs
        )
        if status == "failed_opt":
            tally["failed"] += 1
            if engine.name in OET_ENGINES and tally["done"] == 0:
                print(f"\n[WARNING] {OET_SERVER_WARNING}")
                remaining = total_jobs - idx
                if remaining > 0:
                    print(f"  Aborting remaining {remaining} molecule(s).")
                break
        else:
            tally[status] += 1

    print(
        f"\n=== Finished: {tally['done']} completed, {tally['skipped']} skipped, "
        f"{tally['failed']} failed ==="
    )

    return 1 if tally["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
