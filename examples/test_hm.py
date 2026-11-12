# === test_hm.py ===
"""
This python script is used as example of minimization
and maximization of hydrophobic moment in short peptides.

For this example, the only required method is analyzer_method.
Other methods are empty.
"""

def constructor_method(sequence) -> None:
    """
    Nothing to construct. Just pass.
    """
    pass

def calculator_method(sequence) -> None:
    """
    Nothing to compute. Just pass.
    """
    pass

def calculator_check(sequence) -> bool:
    """
    There are no calculations. This method only returns True.
    """
    return True

def analyzer_method(sequence) -> float:
    """
    Computation of hydrophobic moment using evo-MD library.
    Returns the hydrophobic moment of the sequence.
    """
    from evomd.core.sequence_geometry import compute_helix_positions, compute_hm_scalar
    positions = compute_helix_positions(sequence)
    hm = compute_hm_scalar(sequence, positions, average=True)
    return hm