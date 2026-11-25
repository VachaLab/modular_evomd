# === example.py ===
# EvoMD example: dimerization fitness function
# Builds two copies of a CG peptide in a water box, runs umbrella sampling,
# and returns a fitness value based on the dimerization free energy.

import logging
logger = logging.getLogger(__name__)

import os
import copy
import random
import subprocess
import tempfile
import sys

import numpy as np

try:
    from pymol import cmd
except ImportError:
    logger.error("PyMOL not found. Ensure it is installed and usable in this environment.")
    raise

# =============================================================================
# Constants  --  adjust these before running
# =============================================================================

# Directory containing water.pdb and water.top (box/)
COORDIR = "box"

# Directory containing all .mdp files (min, eq1, eq2, eq3, md, md_rerun) (mdp/)
MDP_DIR = "mdp"

# Distance between the two peptide copies (centre-of-mass separation), Angstroms
DIMER_SEPARATION = 20.0   # 1 nm

# Radius used to remove water beads that overlap with peptide beads, Angstroms
WATER_REMOVAL_TOLERANCE = 5.0

# Sign convention for the solvation term in the fitness function.
# +1 : fitness is MINIMIZED (more negative = better). Penalty shifts fitness
#      upward (worse) when the complex is insoluble (E_pw >= 0).
# -1 : fitness is MAXIMIZED (more positive = better). Penalty shifts fitness
#      downward (worse) when the complex is insoluble (E_pw >= 0).
SOLV_EFFECT = -1

# Weight applied to the solvation penalty in the fitness function.
# When E(Peptides, Water) > 0 (repulsive / insoluble), the interaction energy
# between the two peptides is shifted toward more positive (worse) values by
# this factor times the repulsive solvation energy.
PENALTY_WEIGHT = 1.0

# Log file written by calculator_method and read by calculator_check
SIMULATION_LOG = "simulation_log.txt"

# Number of OpenMP threads passed to gmx_mpi mdrun
NTOMP = 8


# =============================================================================
# Helper data structures
# =============================================================================

class Atom:
    """Represents a single CG bead parsed from a PDB ATOM record."""

    def __init__(self, index: int, name: str, position: np.ndarray, residue: str) -> None:
        self.index = index
        self.name = name           # bead name, e.g. 'BB', 'W', 'SC1'
        self.position = position   # np.array([x, y, z]) in Angstroms
        self.residue = residue     # residue/molecule name, e.g. 'ALA', 'W', 'ION'

    def __repr__(self):
        return f"Atom({self.index}, {self.name.strip()}, {self.residue.strip()})"


# =============================================================================
# Helper functions
# =============================================================================

def find_lines(lines: list, tag: str) -> list:
    """Return indices of all lines that contain *tag*."""
    return [num for num, line in enumerate(lines) if tag in line]


def get_box_center(pdb_lines: list) -> np.ndarray:
    """
    Parse the CRYST1 record and return the box centre as [a/2, b/2, c/2].
    Assumes an orthogonal box (angles 90°).
    """
    for line in pdb_lines:
        if line.startswith('CRYST1'):
            a = float(line[6:15])
            b = float(line[15:24])
            c = float(line[24:33])
            return np.array([a / 2.0, b / 2.0, c / 2.0])
    raise ValueError("No CRYST1 record found in PDB file.")


def parse_atoms(pdb_lines: list) -> list:
    """Parse all ATOM records from a list of PDB lines and return a list of Atom objects."""
    atoms = []
    for line in pdb_lines:
        if len(line) < 60:
            continue
        if line[:4] != 'ATOM':
            continue
        idx  = int(line[6:11])
        name = line[11:16]
        vec  = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        res  = line[17:21]
        atoms.append(Atom(idx, name, vec, res))
    return atoms


def atoms_by_name(atoms: list, names: list) -> list:
    """Filter atom list by bead name."""
    return [a for a in atoms if a.name.strip() in names]


def get_center(atoms: list) -> np.ndarray:
    """Return the geometric centre of a list of atoms."""
    if not atoms:
        raise ValueError("Cannot compute centre of an empty atom list.")
    positions = np.array([a.position for a in atoms])
    return positions.mean(axis=0)


def get_inertia(atoms: list):
    """
    Compute the inertia tensor for a list of atoms (equal masses assumed).
    Returns (eigenvalues, eigenvectors) sorted by ascending eigenvalue,
    so eigenvectors[:, 0] is the axis of *minimum* inertia (longest axis).
    """
    positions = np.array([a.position for a in atoms])
    com = positions.mean(axis=0)
    r = positions - com

    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    I_xx =  np.sum(y**2 + z**2)
    I_yy =  np.sum(x**2 + z**2)
    I_zz =  np.sum(x**2 + y**2)
    I_xy = -np.sum(x * y)
    I_xz = -np.sum(x * z)
    I_yz = -np.sum(y * z)

    tensor = np.array([
        [I_xx, I_xy, I_xz],
        [I_xy, I_yy, I_yz],
        [I_xz, I_yz, I_zz],
    ])
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    # eigh already returns eigenvalues in ascending order
    return eigenvalues, eigenvectors


def rotation_matrix_to_z(v: np.ndarray) -> np.ndarray:
    """
    Return a 3x3 rotation matrix R such that R @ v is parallel to the +z axis.
    Uses Rodrigues' rotation formula; handles edge cases (parallel / anti-parallel).
    """
    v = np.asarray(v, dtype=float)
    v = v / np.linalg.norm(v)
    t = np.array([0.0, 0.0, 1.0])   # target: +z

    c = float(np.dot(v, t))

    # Already aligned
    if np.isclose(c, 1.0, atol=1e-12):
        return np.eye(3)

    # Anti-parallel: rotate 180° around any perpendicular axis
    if np.isclose(c, -1.0, atol=1e-12):
        tmp = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        k = np.cross(v, tmp)
        k /= np.linalg.norm(k)
        return -np.eye(3) + 2.0 * np.outer(k, k)

    # General case — Rodrigues
    k = np.cross(v, t)
    s = np.linalg.norm(k)
    k /= s
    K = np.array([
        [ 0.0, -k[2],  k[1]],
        [ k[2],  0.0, -k[0]],
        [-k[1],  k[0],  0.0],
    ])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def rotate_atoms(atoms: list, rotmat: np.ndarray, around: np.ndarray) -> None:
    """Rotate all atoms in-place around a pivot point using *rotmat*."""
    for a in atoms:
        a.position -= around
        a.position = rotmat @ a.position
        a.position += around


def translate_atoms(atoms: list, vector: np.ndarray) -> None:
    """Translate all atoms in-place by *vector*."""
    for a in atoms:
        a.position += vector


def reindex_pdb(pdb_lines: list) -> list:
    """Re-number all ATOM records sequentially starting from 1."""
    new_pdb = []
    i = 0
    for line in pdb_lines:
        if line[:4] != 'ATOM':
            new_pdb.append(line)
            continue
        new_pdb.append(line[:6] + f'{i + 1:>5}' + line[11:])
        i += 1
    return new_pdb


def update_pdb_coords(pdb_lines: list, atoms: list) -> list:
    """
    Write the current atom positions back into the PDB lines.
    Matches lines by atom index (column 7-11).
    """
    # Build index → atom map for fast lookup
    index_map = {a.index: a for a in atoms}
    new_pdb = []
    for line in pdb_lines:
        if line[:4] != 'ATOM':
            new_pdb.append(line)
            continue
        idx = int(line[6:11])
        a = index_map.get(idx)
        if a is None:
            new_pdb.append(line)
            continue
        ax, ay, az = a.position
        new_pdb.append(line[:30] + f'{ax:>8.3f}{ay:>8.3f}{az:>8.3f}' + line[54:])
    return new_pdb


def deep_copy_atoms(atoms: list) -> list:
    """Return a deep copy of a list of Atom objects (positions are independent)."""
    new_atoms = []
    for a in atoms:
        new_atoms.append(Atom(a.index, a.name, a.position.copy(), a.residue))
    return new_atoms


# =============================================================================
# CG model builder
# =============================================================================

def build_cg_model(sequence: str):
    """
    Build an all-atom alpha-helix with PyMOL and convert it to a Martini 2.2
    coarse-grained model using martinize2.

    Returns
    -------
    cg_pdb  : list of str  -- PDB lines of the CG structure
    cg_top  : list of str  -- topology lines (molecule_0.itp content)
    """
    # --- Step 1: build all-atom helix with PyMOL ---
    cmd.reinitialize()
    cmd.fab(sequence, ss=1, name='sequence')
    allatom_pdb_str = cmd.get_pdbstr()

    # --- Step 2: write to temp file and run martinize2 ---
    tmp_input  = tempfile.NamedTemporaryFile(suffix='.pdb', mode='w', delete=False)
    tmp_output = tempfile.NamedTemporaryFile(suffix='.pdb', delete=False)
    tmp_top    = tempfile.NamedTemporaryFile(suffix='.top', delete=False)

    try:
        tmp_input.write(allatom_pdb_str)
        tmp_input.flush()
        tmp_input.close()
        tmp_output.close()
        tmp_top.close()

        subprocess.run([
            'martinize2',
            '-f', tmp_input.name,
            '-o', tmp_top.name,
            '-x', tmp_output.name,
            '-ff', 'martini22',
            '-p', 'backbone',
            '-ss', 'H',
            '-maxwarn', '2',
        ], check=True, capture_output=True)

        # martinize2 writes the itp to molecule_0.itp in the CWD
        itp_file = 'molecule_0.itp'
        if not os.path.exists(itp_file):
            raise FileNotFoundError("martinize2 did not produce molecule_0.itp")
        with open(itp_file, 'r') as fh:
            cg_top = fh.readlines()
        os.remove(itp_file)

        with open(tmp_output.name, 'r') as fh:
            cg_pdb = fh.readlines()

    finally:
        for f in [tmp_input.name, tmp_output.name, tmp_top.name]:
            try:
                os.remove(f)
            except FileNotFoundError:
                pass

    return cg_pdb, cg_top


# =============================================================================
# System assembly
# =============================================================================

def build_dimer_system(sequence: str,
                       separation: float = DIMER_SEPARATION,
                       water_tolerance: float = WATER_REMOVAL_TOLERANCE,
                       output_name: str = 'system'):
    """
    Full pipeline: build CG model → place two copies in water box → add ions → write files.

    Parameters
    ----------
    sequence        : amino-acid sequence string
    separation      : centre-of-mass distance between the two peptide copies (Å)
    water_tolerance : remove water beads within this distance of any peptide bead (Å)
    output_name     : prefix for output files (.pdb, .top, .ndx)
    """

    # ------------------------------------------------------------------
    # 1.  Build the CG peptide model
    # ------------------------------------------------------------------
    logger.info(f"Building CG model for sequence: {sequence}")
    cg_pdb, cg_top = build_cg_model(sequence)

    # Parse atoms from the raw CG PDB
    pep_atoms_raw = parse_atoms(cg_pdb)

    # ------------------------------------------------------------------
    # 2.  Orient the peptide: align the minimum-inertia axis with +z
    # ------------------------------------------------------------------
    bb_atoms = atoms_by_name(pep_atoms_raw, ['BB'])
    if not bb_atoms:
        raise RuntimeError("No BB beads found in the CG model.")

    _, evec = get_inertia(bb_atoms)
    # evec[:, 0] is the eigenvector for the smallest eigenvalue (longest axis)
    rotmat = rotation_matrix_to_z(evec[:, 0])

    com_pep = get_center(pep_atoms_raw)
    rotate_atoms(pep_atoms_raw, rotmat, around=com_pep)

    # Update PDB lines with rotated coordinates
    cg_pdb = update_pdb_coords(cg_pdb, pep_atoms_raw)

    # ------------------------------------------------------------------
    # 3.  Read the water box
    # ------------------------------------------------------------------
    water_pdb_path = os.path.join(COORDIR, 'water.pdb')
    water_top_path = os.path.join(COORDIR, 'water.top')
    if not os.path.exists(water_pdb_path) or not os.path.exists(water_top_path):
        raise FileNotFoundError(f"water.pdb / water.top not found in {COORDIR}")

    with open(water_pdb_path, 'r') as fh:
        water_pdb = fh.readlines()
    with open(water_top_path, 'r') as fh:
        water_top = fh.readlines()

    box_center = get_box_center(water_pdb)
    logger.info(f"Box centre: {box_center} Å")

    # ------------------------------------------------------------------
    # 4.  Create two independent copies of the CG model
    # ------------------------------------------------------------------
    # Copy 1 — atoms
    pep1_atoms = deep_copy_atoms(pep_atoms_raw)
    # Copy 2 — atoms
    pep2_atoms = deep_copy_atoms(pep_atoms_raw)

    # Place copies so their COMs are separated along x by *separation*,
    # and their joint COM sits at the box centre.
    # Separation is along x because peptides are already aligned along z
    # (their long axis). This places them side by side, as needed for
    # studying dimerization.
    #   pep1 COM → box_center + [-separation/2, 0, 0]
    #   pep2 COM → box_center + [+separation/2, 0, 0]

    com1_target = box_center + np.array([-separation / 2.0, 0.0, 0.0])
    com2_target = box_center + np.array([ separation / 2.0, 0.0, 0.0])

    current_com = get_center(pep1_atoms)   # both copies share same COM after rotation
    translate_atoms(pep1_atoms, com1_target - current_com)
    translate_atoms(pep2_atoms, com2_target - current_com)

    logger.info(f"Pep1 COM: {get_center(pep1_atoms)}")
    logger.info(f"Pep2 COM: {get_center(pep2_atoms)}")
    logger.info(f"Joint COM: {get_center(pep1_atoms + pep2_atoms)}")

    # ------------------------------------------------------------------
    # 5.  Remove overlapping water beads
    # ------------------------------------------------------------------
    water_atoms = parse_atoms(water_pdb)
    all_pep_atoms = pep1_atoms + pep2_atoms
    all_pep_positions = np.array([a.position for a in all_pep_atoms])

    water_to_remove_indices = set()
    for w in water_atoms:
        if w.name.strip() not in ['W', 'WF']:
            continue
        dists = np.linalg.norm(all_pep_positions - w.position, axis=1)
        if dists.min() < water_tolerance:
            water_to_remove_indices.add(w.index)

    removed_w  = sum(1 for w in water_atoms
                     if w.index in water_to_remove_indices and w.name.strip() == 'W')
    removed_wf = sum(1 for w in water_atoms
                     if w.index in water_to_remove_indices and w.name.strip() == 'WF')
    logger.info(f"Removing {removed_w} W and {removed_wf} WF beads overlapping with peptides.")

    # Filter water PDB lines and atom list
    water_pdb_clean = [line for line in water_pdb
                       if not (line[:4] == 'ATOM' and int(line[6:11]) in water_to_remove_indices)]
    water_atoms_clean = [w for w in water_atoms if w.index not in water_to_remove_indices]

    # ------------------------------------------------------------------
    # 6.  Assemble the merged PDB
    # ------------------------------------------------------------------
    # Read the CRYST1 line from the water box
    cryst1_idx = find_lines(water_pdb, 'CRYST1')
    cryst1_line = water_pdb[cryst1_idx[0]] if cryst1_idx else ''

    merged_pdb = [
        'TITLE     Dimer system\n',
        'REMARK    EvoMD dimerization example\n',
        cryst1_line,
    ]

    atom_counter = 0

    # Helper: append atom list as PDB ATOM lines, re-using original PDB lines for
    # all fields except index and coordinates.
    def append_pep_to_pdb(pdb_source_lines, atoms_placed, label):
        """
        Append peptide atoms to merged_pdb using source PDB lines for formatting,
        but updated indices and coordinates from atoms_placed.
        Returns the updated atom_counter value and the range of indices written.
        """
        nonlocal atom_counter
        index_map = {a.index: a for a in atoms_placed}
        start_idx = atom_counter + 1
        for line in pdb_source_lines:
            if line[:4] != 'ATOM':
                continue
            orig_idx = int(line[6:11])
            a = index_map.get(orig_idx)
            if a is None:
                continue
            atom_counter += 1
            ax, ay, az = a.position
            merged_pdb.append(
                line[:6] + f'{atom_counter:>5}' +
                line[11:30] + f'{ax:>8.3f}{ay:>8.3f}{az:>8.3f}' + line[54:]
            )
        end_idx = atom_counter
        logger.info(f"{label}: atoms {start_idx}–{end_idx}")
        return start_idx, end_idx

    pep1_start, pep1_end = append_pep_to_pdb(cg_pdb, pep1_atoms, "Pep1")
    pep2_start, pep2_end = append_pep_to_pdb(cg_pdb, pep2_atoms, "Pep2")

    # Append clean water atoms
    water_start = atom_counter + 1
    for line in water_pdb_clean:
        if line[:4] != 'ATOM':
            continue
        atom_counter += 1
        merged_pdb.append(line[:6] + f'{atom_counter:>5}' + line[11:])
    water_end = atom_counter
    logger.info(f"Water: atoms {water_start}–{water_end}")

    merged_pdb.append('END\n')

    # ------------------------------------------------------------------
    # 7.  Assemble the merged atom list (needed for add_ions / ndx)
    # ------------------------------------------------------------------
    # Re-parse the merged PDB so all indices are consistent
    all_atoms = parse_atoms(merged_pdb)

    # Tag pep1 / pep2 atoms by their index range for NDX writing
    pep1_indices = set(range(pep1_start, pep1_end + 1))
    pep2_indices = set(range(pep2_start, pep2_end + 1))

    # ------------------------------------------------------------------
    # 8.  Add ions (neutralise + 0.15 M NaCl)
    # ------------------------------------------------------------------
    merged_pdb, all_atoms = add_ions(merged_pdb, all_atoms, cg_top)

    # ------------------------------------------------------------------
    # 9.  Build the merged topology
    # ------------------------------------------------------------------
    # Count surviving water beads
    n_w  = sum(1 for a in all_atoms if a.name.strip() == 'W')
    n_wf = sum(1 for a in all_atoms if a.name.strip() == 'WF')
    n_na = sum(1 for a in all_atoms if a.name.strip() == 'NA+')
    n_cl = sum(1 for a in all_atoms if a.name.strip() == 'CL-')

    merged_top = [
        '#include "martini2.2/martini_v2.2.itp"\n',
        '#include "martini2.2/martini_v2.0_ions.itp"\n',
        '\n',
    ]
    # Append molecule itp (cg_top)
    merged_top.extend(cg_top)
    merged_top.extend([
        '\n',
        '[ system ]\n',
        'Dimer system\n',
        '\n',
        '[ molecules ]\n',
        '; name  number\n',
        'molecule_0   2\n',
    ])
    if n_w  > 0: merged_top.append(f'W    {n_w}\n')
    if n_wf > 0: merged_top.append(f'WF   {n_wf}\n')
    if n_na > 0: merged_top.append(f'NA+  {n_na}\n')
    if n_cl > 0: merged_top.append(f'CL-  {n_cl}\n')

    # ------------------------------------------------------------------
    # 10.  Write output files
    # ------------------------------------------------------------------
    write_pdb(merged_pdb, output_name)
    write_top(merged_top, output_name)
    write_ndx(all_atoms, pep1_indices, pep2_indices, output_name)

    logger.info(f"System written: {output_name}.pdb / .top / .ndx")


# =============================================================================
# Ion addition
# =============================================================================

def compute_charge_from_itp(cg_top: list) -> float:
    """
    Read partial charges from the [ atoms ] section of molecule_0.itp.
    Returns the total charge of ONE peptide copy.
    """
    charges = []
    atoms_tag = find_lines(cg_top, 'atoms')
    if not atoms_tag:
        return 0.0
    all_tags = find_lines(cg_top, '[')
    start = atoms_tag[0]
    # Find the next [ tag after [ atoms ]
    next_tag = len(cg_top)
    for idx in all_tags:
        if idx > start:
            next_tag = idx
            break
    for line in cg_top[start:next_tag]:
        try:
            charges.append(float(line.split()[6]))
        except (IndexError, ValueError):
            continue
    return sum(charges)


def add_ions(pdb_lines: list, atoms: list, cg_top: list,
             conc: float = 0.15) -> tuple:
    """
    Replace random W/WF beads with NA+ and CL- ions to reach *conc* mol/L
    and neutralise the system (two peptide copies).

    Returns updated (pdb_lines, atoms).
    """
    waters = [a for a in atoms if a.name.strip() in ['W', 'WF']]
    if not waters:
        logger.warning("No water beads found; skipping ion addition.")
        return pdb_lines, atoms

    n_water = len(waters)
    logger.info(f"Water beads before ion addition: {n_water}")

    # Ion concentration → number of ion pairs
    rhoN_ions = conc * 6.022e-4        # ions per Å³
    iw_ratio  = rhoN_ions / 3.343e-2   # ions per water bead
    ion_pairs = int(n_water * iw_ratio)

    # Total system charge: 2 copies of the peptide
    pep_charge = int(round(compute_charge_from_itp(cg_top) * 2))
    logger.info(f"Peptide charge (2 copies): {pep_charge}")

    if pep_charge == 0:
        n_cl = ion_pairs
        n_na = ion_pairs
    elif pep_charge < 0:
        n_cl = ion_pairs
        n_na = ion_pairs + abs(pep_charge)
    else:
        n_cl = ion_pairs + pep_charge
        n_na = ion_pairs

    logger.info(f"Adding {n_na} NA+ and {n_cl} CL-")

    # Randomly select water beads to convert
    to_cl = random.sample(waters, n_cl)
    remaining = [w for w in waters if w not in to_cl]
    to_na = random.sample(remaining, n_na)

    cl_indices = {a.index for a in to_cl}
    na_indices = {a.index for a in to_na}

    # Update atom names and residues in the atom list
    # Store bare names without padding; formatting happens when writing the PDB line
    for a in atoms:
        if a.index in cl_indices:
            a.name    = 'CL-'
            a.residue = 'ION'
        elif a.index in na_indices:
            a.name    = 'NA+'
            a.residue = 'ION'

    # Rebuild PDB: keep non-ion lines first, then append ions at the end
    ion_indices = cl_indices | na_indices
    index_map = {a.index: a for a in atoms}

    new_pdb = []
    ion_lines = []

    for line in pdb_lines:
        if line[:4] != 'ATOM':
            if 'END' not in line:
                new_pdb.append(line)
            continue
        idx = int(line[6:11])
        a = index_map.get(idx)
        if a is None:
            new_pdb.append(line)
            continue
        if idx in ion_indices:
            # Rebuild the line respecting fixed PDB columns:
            # cols  1- 6: record type  "ATOM  "
            # cols  7-11: serial (right-justified int)
            # col  12:    space
            # cols 13-16: atom name (left-justified inside 4-char field)
            # col  17:    space
            # cols 18-20: resName (left-justified, 3 chars)
            # cols 21-30: keep from original (chain, resSeq, insertion, spaces)
            # cols 31-54: coordinates (keep from original)
            # cols 55-  : occupancy / B-factor / tail (keep from original)
            atom_name_field = f'{a.name:<4}'          # 4 chars, left-justified
            res_name_field  = f'{a.residue:<3}'       # 3 chars, left-justified
            newline = (
                f'ATOM  '                             # cols  1-6
                f'{idx:>5} '                          # cols  7-12  (serial + space)
                f'{atom_name_field} '                 # cols 13-17  (name + space)
                f'{res_name_field}'                   # cols 18-20
                + line[20:]                           # chain, resSeq, coords, tail
            )
            ion_lines.append(newline)
        else:
            new_pdb.append(line)

    new_pdb.extend(ion_lines)
    new_pdb.append('END\n')

    # Re-index
    new_pdb = reindex_pdb(new_pdb)
    # Re-parse atoms so indices match the reindexed PDB
    atoms = parse_atoms(new_pdb)

    return new_pdb, atoms


# =============================================================================
# File writers
# =============================================================================

def write_pdb(pdb_lines: list, name: str) -> None:
    with open(f'{name}.pdb', 'w') as fh:
        for line in pdb_lines:
            fh.write(line)
    logger.info(f"Written: {name}.pdb")


def write_top(top_lines: list, name: str) -> None:
    with open(f'{name}.top', 'w') as fh:
        for line in top_lines:
            fh.write(line)
    logger.info(f"Written: {name}.top")


def write_ndx(atoms: list, pep1_indices: set, pep2_indices: set, name: str) -> None:
    """
    Write a GROMACS index file with groups:
      Peptides, Pep1, Pep2, Water_Ions, Water, Ions
    """

    def write_group(fh, group_name: str, group_atoms: list) -> None:
        fh.write(f'[ {group_name} ]\n')
        indices = [str(a.index) for a in group_atoms]
        for i in range(0, len(indices), 15):
            fh.write(' '.join(indices[i:i + 15]) + '\n')

    aminoacids = {
        'ALA', 'ACE', 'NME', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'QLN',
        'GLU', 'GLY', 'HISD', 'HISE', 'HISH', 'HSE', 'ILE', 'LYS', 'LEU',
        'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    }

    pep_atoms      = [a for a in atoms if a.residue.strip() in aminoacids]
    pep1_atoms     = [a for a in pep_atoms if a.index in pep1_indices]
    pep2_atoms     = [a for a in pep_atoms if a.index in pep2_indices]
    water_atoms    = [a for a in atoms if a.name.strip() in ['W', 'WF']]
    ion_atoms      = [a for a in atoms if a.residue.strip() == 'ION']
    water_ion_atoms = water_atoms + ion_atoms

    with open(f'{name}.ndx', 'w') as fh:
        write_group(fh, 'Peptides',    pep_atoms)
        write_group(fh, 'Pep1',        pep1_atoms)
        write_group(fh, 'Pep2',        pep2_atoms)
        write_group(fh, 'Water_Ions',  water_ion_atoms)
        write_group(fh, 'Water',       water_atoms)
        write_group(fh, 'Ions',        ion_atoms)

    logger.info(f"Written: {name}.ndx")

# =============================================================================
# Functions for calculator_method()
# =============================================================================

def _run_gmx(cmd: list, log_file: str) -> bool:
    """
    Run a GROMACS command, redirecting stdout+stderr to *log_file*.
    Returns True if the process exits with code 0, False otherwise.
    """
    with open(log_file, 'w') as fh:
        result = subprocess.run(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return result.returncode == 0


def _log_step(step_name: str, success: bool) -> None:
    """
    Append one line to SIMULATION_LOG recording whether *step_name* succeeded.
    Format: '<step_name>  OK' or '<step_name>  ERROR'
    """
    status = "OK" if success else "ERROR"
    with open(SIMULATION_LOG, 'a') as fh:
        fh.write(f"{step_name}  {status}\n")
    logger.info(f"Step {step_name}: {status}")


# =============================================================================
# Functions for analyzer_method()
# =============================================================================

def _read_xvg(xvg_file: str) -> tuple:
    """
    Parse a GROMACS .xvg file and return (time_array, data_array).

    *data_array* has shape (n_frames, n_columns) where columns correspond
    to the data columns in the file (excluding the time column).
    Lines starting with '#' or '@' are skipped.
    """
    times = []
    data  = []
    with open(xvg_file, 'r') as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in ('#', '@'):
                continue
            cols = line.split()
            times.append(float(cols[0]))
            data.append([float(v) for v in cols[1:]])
    return np.array(times), np.array(data)


def _extract_energy(edr_file: str, groups: str, output_xvg: str) -> float:
    """
    Call 'gmx_mpi energy' to extract LJ-SR and Coul-SR for the given
    interaction *groups* string (passed via stdin, e.g. 'LJ-SR:Pep1-Pep2
Coul-SR:Pep1-Pep2
0
').

    Reads the resulting .xvg, sums LJ-SR + Coul-SR at each frame, and
    returns the time-averaged total interaction energy in kJ/mol.

    Parameters
    ----------
    edr_file   : path to the .edr file (e.g. 'rerun.edr')
    groups     : newline-separated term names to pass to gmx energy stdin,
                 ending with a '0' to terminate selection
    output_xvg : path for the output .xvg file
    """
    cmd = [
        "gmx_mpi", "energy",
        "-f", edr_file,
        "-o", output_xvg,
    ]
    result = subprocess.run(
        cmd,
        input=groups,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        logger.error(f"gmx_mpi energy failed:\n{result.stdout}")
        raise RuntimeError(f"gmx_mpi energy failed for groups: {groups!r}")

    # Parse the xvg: columns are [time, LJ-SR, Coul-SR]
    _, data = _read_xvg(output_xvg)
    if data.size == 0:
        raise RuntimeError(f"No data found in {output_xvg}")

    # Sum LJ-SR and Coul-SR for each frame, then average over time
    total_per_frame = data.sum(axis=1)
    mean_energy = float(total_per_frame.mean())
    logger.info(f"Mean interaction energy from {output_xvg}: {mean_energy:.3f} kJ/mol")
    return mean_energy


# =============================================================================
# =============================================================================
#
#                            Evo-MD external methods
#
# =============================================================================
# =============================================================================

def constructor_method(sequence) -> None:
    """
    EvoMD constructor: build the dimer starting configuration.
    Writes system.pdb, system.top, and system.ndx in the current directory.
    """
    seq = str(sequence)
    logger.info(f"constructor_method called for sequence: {seq}")
    try:
        build_dimer_system(
            sequence=seq,
            separation=DIMER_SEPARATION,
            water_tolerance=WATER_REMOVAL_TOLERANCE,
            output_name='system',
        )
    except Exception as e:
        logger.error(f"constructor_method failed: {e}")
        raise


def calculator_method(sequence) -> None:
    """
    EvoMD calculator: run the full MD pipeline in serial.

    Pipeline (each step = grompp + mdrun):
        min   – energy minimisation          (input: system.pdb)
        eq1   – short restrained NVT/NPT     (input: min.gro)
        eq2   – longer NPT equilibration     (input: eq1.gro)
        eq3   – production equilibration     (input: eq2.gro)
        md    – production run               (input: eq3.gro)

    Progress and pass/fail status are written to SIMULATION_LOG.
    If any step fails the pipeline stops immediately.
    """
    logger.info(f"calculator_method called for sequence: {str(sequence)}")

    # Clear (or create) the simulation log for this run
    with open(SIMULATION_LOG, 'w') as fh:
        fh.write("# Simulation log\n")

    # ------------------------------------------------------------------
    # Define the pipeline as an ordered list of dicts.
    # Each entry carries all information needed for grompp and mdrun.
    # ------------------------------------------------------------------
    steps = [
        {
            "name":    "min",
            "mdp":     os.path.join(MDP_DIR, "min.mdp"),
            "struct":  "system.pdb",   # -c and -r for minimisation
            "tpr":     "min.tpr",
            "deffnm":  "min",
            "gpu":     False,          # steep integrator: CPU only
        },
        {
            "name":    "eq1",
            "mdp":     os.path.join(MDP_DIR, "eq1.mdp"),
            "struct":  "min.gro",
            "tpr":     "eq1.tpr",
            "deffnm":  "eq1",
            "gpu":     True,
        },
        {
            "name":    "eq2",
            "mdp":     os.path.join(MDP_DIR, "eq2.mdp"),
            "struct":  "eq1.gro",
            "tpr":     "eq2.tpr",
            "deffnm":  "eq2",
            "gpu":     True,
        },
        {
            "name":    "eq3",
            "mdp":     os.path.join(MDP_DIR, "eq3.mdp"),
            "struct":  "eq2.gro",
            "tpr":     "eq3.tpr",
            "deffnm":  "eq3",
            "gpu":     True,
        },
        {
            "name":    "md",
            "mdp":     os.path.join(MDP_DIR, "md.mdp"),
            "struct":  "eq3.gro",
            "tpr":     "md.tpr",
            "deffnm":  "md",
            "gpu":     True,
        },
    ]

    for step in steps:
        name   = step["name"]
        struct = step["struct"]

        # --- grompp ---
        grompp_cmd = [
            "gmx_mpi", "grompp",
            "-f", step["mdp"],
            "-c", struct,
            "-r", struct,
            "-n", "system.ndx",
            "-p", "system.top",
            "-o", step["tpr"],
            "-maxwarn", "3",
        ]
        grompp_log = f"grompp_{name}.info"
        logger.info(f"Running grompp for step '{name}' ...")
        ok = _run_gmx(grompp_cmd, grompp_log)
        _log_step(f"grompp_{name}", ok)
        if not ok:
            logger.error(f"grompp failed for step '{name}'. Aborting pipeline.")
            raise RuntimeError(f"grompp_{name} failed. Check {grompp_log}.")

        # --- mdrun ---
        mdrun_cmd = [
            "gmx_mpi", "mdrun",
            "-s", step["tpr"],
            "-deffnm", step["deffnm"],
            "-ntomp", str(NTOMP),
            "-v",
        ]
        if step["gpu"]:
            # Offload non-bonded and bonded interactions to GPU
            mdrun_cmd += ["-nb", "gpu", "-bonded", "gpu"]

        mdrun_log = f"mdrun_{name}.info"
        logger.info(f"Running mdrun for step '{name}' ...")
        ok = _run_gmx(mdrun_cmd, mdrun_log)
        _log_step(f"mdrun_{name}", ok)
        if not ok:
            logger.error(f"mdrun failed for step '{name}'. Aborting pipeline.")
            raise RuntimeError(f"mdrun_{name} failed. Check {mdrun_log}.")

    logger.info("calculator_method: all steps completed successfully.")


def calculator_check(sequence) -> bool:
    """
    EvoMD calculator check: return True when the full pipeline has finished
    successfully.

    Reads SIMULATION_LOG and verifies that all 10 expected steps (5 grompp +
    5 mdrun) are present and marked as OK.  Returns False if the log does not
    exist yet, or if any step is missing or marked ERROR.
    """
    expected_steps = [
        "grompp_min", "mdrun_min",
        "grompp_eq1", "mdrun_eq1",
        "grompp_eq2", "mdrun_eq2",
        "grompp_eq3", "mdrun_eq3",
        "grompp_md",  "mdrun_md",
    ]

    if not os.path.exists(SIMULATION_LOG):
        logger.info("calculator_check: simulation log not found yet.")
        return False

    # Build a dict of {step_name: status} from the log
    step_status = {}
    with open(SIMULATION_LOG, 'r') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                step_status[parts[0]] = parts[1]

    # Verify all expected steps are present and OK
    all_ok = True
    for step in expected_steps:
        status = step_status.get(step)
        if status != "OK":
            logger.info(f"calculator_check: step '{step}' status = {status!r}")
            all_ok = False

    if all_ok:
        logger.info("calculator_check: all steps completed successfully.")
    return all_ok


def analyzer_method(sequence) -> float:
    """
    EvoMD analyzer: compute a fitness value from the production MD trajectory.

    Strategy
    --------
    1. Run gmx_mpi mdrun --rerun on md.xtc using rerun.tpr (built from
       md_rerun.mdp which must contain:
           energygrps = Pep1 Pep2 Water
       Note: 'Peptides' is intentionally excluded because it overlaps with
       Pep1 and Pep2, which GROMACS does not allow in energy groups).

    2. Extract from rerun.edr (time-averaged over all frames):
         E_pp  = LJ-SR:Pep1-Pep2  + Coul-SR:Pep1-Pep2
                 (peptide–peptide interaction energy)
         E_p1w = LJ-SR:Pep1-Water + Coul-SR:Pep1-Water
         E_p2w = LJ-SR:Pep2-Water + Coul-SR:Pep2-Water
         E_pw  = E_p1w + E_p2w
                 (total peptide–water interaction; solvation proxy)

    3. Fitness:
         fitness = E_pp + max(0, E_pw) * PENALTY_WEIGHT * SOLV_EFFECT

       Rationale:
         - A strongly negative E_pp means the two peptides attract each other
           (good for dimerisation; more negative = better fitness).
         - If E_pw < 0 the dimer is well solvated (favourable); no penalty.
         - If E_pw >= 0 the dimer repels water (insoluble); a positive
           penalty shifts the fitness toward higher (worse) values, scaled
           by PENALTY_WEIGHT.
         - SOLV_EFFECT must be +1 if E_pp is being minimized and -1 if it
           is maximized.

    Returns
    -------
    float : fitness value (more negative = better)
    """
    logger.info(f"analyzer_method called for sequence: {str(sequence)}")

    # ------------------------------------------------------------------
    # 1. Build rerun.tpr
    #    md_rerun.mdp must have: energygrps = Pep1 Pep2 Water
    # ------------------------------------------------------------------
    grompp_cmd = [
        "gmx_mpi", "grompp",
        "-f", os.path.join(MDP_DIR, "md_rerun.mdp"),
        "-c", "eq3.gro",      # last equilibration frame as reference structure
        "-n", "system.ndx",
        "-p", "system.top",
        "-o", "rerun.tpr",
        "-maxwarn", "3",
    ]
    logger.info("Running grompp for rerun ...")
    ok = _run_gmx(grompp_cmd, "grompp_rerun.info")
    if not ok:
        logger.error("grompp for rerun failed. Check grompp_rerun.info.")
        raise RuntimeError("grompp_rerun failed.")

    # ------------------------------------------------------------------
    # 2. Run mdrun --rerun on the production trajectory (CPU only,
    #    no -nb gpu / -bonded gpu flags so that energygrps work correctly)
    # ------------------------------------------------------------------
    mdrun_cmd = [
        "gmx_mpi", "mdrun",
        "-s",      "rerun.tpr",
        "-rerun",  "md.xtc",
        "-deffnm", "rerun",
        "-ntomp",  str(NTOMP),
        "-v",
    ]
    logger.info("Running mdrun --rerun (CPU) ...")
    ok = _run_gmx(mdrun_cmd, "mdrun_rerun.info")
    if not ok:
        logger.error("mdrun --rerun failed. Check mdrun_rerun.info.")
        raise RuntimeError("mdrun_rerun failed.")

    # ------------------------------------------------------------------
    # 3. Extract interaction energies from rerun.edr
    #    gmx energy reads term names from stdin; '0' terminates selection.
    # ------------------------------------------------------------------

    # E(Pep1, Pep2) — direct peptide–peptide interaction
    groups_pp  = "LJ-SR:Pep1-Pep2\nCoul-SR:Pep1-Pep2\n0\n"
    e_pp = _extract_energy("rerun.edr", groups_pp, "energy_pp.xvg")

    # E(Pep1, Water) — solvation contribution from copy 1
    groups_p1w = "LJ-SR:Pep1-Water\nCoul-SR:Pep1-Water\n0\n"
    e_p1w = _extract_energy("rerun.edr", groups_p1w, "energy_p1w.xvg")

    # E(Pep2, Water) — solvation contribution from copy 2
    groups_p2w = "LJ-SR:Pep2-Water\nCoul-SR:Pep2-Water\n0\n"
    e_p2w = _extract_energy("rerun.edr", groups_p2w, "energy_p2w.xvg")

    # Total peptide–water interaction (both copies)
    e_pw = e_p1w + e_p2w

    logger.info(f"E(Pep1, Pep2)  = {e_pp:.3f} kJ/mol")
    logger.info(f"E(Pep1, Water) = {e_p1w:.3f} kJ/mol")
    logger.info(f"E(Pep2, Water) = {e_p2w:.3f} kJ/mol")
    logger.info(f"E(Pep,  Water) = {e_pw:.3f} kJ/mol  [sum of both copies]")

    # ------------------------------------------------------------------
    # 4. Compute fitness
    # ------------------------------------------------------------------
    # Penalise insolubility: if the total peptide–water interaction is
    # repulsive (positive), shift the fitness toward worse (more positive)
    # values proportionally to PENALTY_WEIGHT.
    solvation_penalty = max(0.0, e_pw) * PENALTY_WEIGHT * SOLV_EFFECT
    fitness = e_pp + solvation_penalty

    logger.info(f"Solvation penalty = {solvation_penalty:.3f} kJ/mol")
    logger.info(f"Fitness           = {fitness:.3f} kJ/mol")

    return fitness


# =============================================================================
# Quick test entry point
# =============================================================================

def main(sequence_str: str = 'AAAAAAAAAAAA',
         run: str = 'all') -> None:
    """
    Standalone test entry point.

    Parameters
    ----------
    sequence_str : amino-acid sequence to test (default: poly-Ala 12-mer)
    run          : which stage(s) to execute.  Accepted values:
                     'constructor' – build system files only
                     'calculator'  – run MD pipeline (requires system files)
                     'check'       – print calculator_check result
                     'analyzer'    – compute and print fitness (requires MD output)
                     'all'         – run all four stages in sequence

    Usage examples
    --------------
    From the command line:
        python example.py AAAAAAAAAAAA all
        python example.py AAAAAAAAAAAA constructor
        python example.py AAAAAAAAAAAA check

    From the Python interpreter:
        from example import main
        main("AAAAAAAAAAAA", run="constructor")
        main("AAAAAAAAAAAA", run="calculator")
        fitness = main("AAAAAAAAAAAA", run="analyzer")
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )

    # Use a simple object whose str() returns the sequence string,
    # matching the interface that EvoMD passes to these functions.
    class _Seq:
        def __init__(self, s):
            self.sequence = s
        def __str__(self):
            return self.sequence

    seq = _Seq(sequence_str)

    if run in ('constructor', 'all'):
        logger.info("=== CONSTRUCTOR ===")
        constructor_method(seq)

    if run in ('calculator', 'all'):
        logger.info("=== CALCULATOR ===")
        calculator_method(seq)

    if run in ('check', 'all'):
        logger.info("=== CALCULATOR CHECK ===")
        done = calculator_check(seq)
        logger.info(f"calculator_check returned: {done}")

    if run in ('analyzer', 'all'):
        logger.info("=== ANALYZER ===")
        fitness = analyzer_method(seq)
        logger.info(f"Fitness value: {fitness:.4f} kJ/mol")
        return fitness

    if run not in ('constructor', 'calculator', 'check', 'analyzer', 'all'):
        raise ValueError(
            f"Unknown 'run' value: {run!r}. "
            "Choose from: constructor, calculator, check, analyzer, all"
        )


if __name__ == '__main__':
    # Usage: python example.py <sequence> [stage]
    # stage defaults to 'all' if not provided
    sequence_arg = sys.argv[1] if len(sys.argv) > 1 else 'AAAAAAAAAAAA'
    stage_arg    = sys.argv[2] if len(sys.argv) > 2 else 'all'
    main(sequence_arg, run=stage_arg)
