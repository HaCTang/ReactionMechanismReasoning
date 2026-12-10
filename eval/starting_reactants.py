"""
Starting Reactants shown to the model for full-pathway prediction.

Rule: the reactants of mechanism step 1, plus the reactants of the reaction
scheme (``reactions[].reactants`` in mechanism.json) that step 1 leaves out.
Reagents are not added; they stay in the conditions text.

Shared by the FukuyamaBench evaluation (eval/run_infer_pathway.py) and the
training-data builders, so training and evaluation prompts follow one rule.
Records without a reaction scheme (e.g. Flower, whose step 1 already lists the
whole reaction system) keep their step-1 reactants unchanged.
"""

from typing import Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canonical_species(smiles: str) -> str:
    """Canonical SMILES with atom maps and explicit hydrogens removed, for identity checks."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return smiles
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        mol = Chem.RemoveHs(mol)
    except Exception:
        # e.g. hypervalent metal complexes: skip the valence check but still
        # perceive aromaticity, so Kekule and aromatic spellings compare equal.
        try:
            mol = Chem.RemoveHs(mol, sanitize=False)
            Chem.SanitizeMol(
                mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                catchErrors=True,
            )
        except Exception:
            pass
    return Chem.MolToSmiles(mol)


def split_species(smiles: Optional[str]) -> List[str]:
    return [s for s in (smiles or "").split(".") if s]


# Scheme reactants with these labels come out of an earlier segment; listing
# them would leak an intermediate. Most are also caught by the earlier-segment
# product check, but not all are drawn identically.
_NEVER_ADDED_LABELS = {"intermediate", "product"}


def _loose_keys(smiles: str) -> Tuple[str, str]:
    """(no-stereo key, no-stereo-no-charge key) of a species, for matching the
    reaction scheme's drawing of a molecule to the mechanism's."""
    mol = Chem.MolFromSmiles(canonical_species(smiles), sanitize=False)
    if mol is None:
        return smiles, smiles
    Chem.RemoveStereochemistry(mol)
    no_stereo = Chem.MolToSmiles(mol)
    for atom in mol.GetAtoms():
        atom.SetFormalCharge(0)
    return no_stereo, Chem.MolToSmiles(mol)


def _mechanism_starting_species(mechanism_steps: List[Dict]) -> List[str]:
    """Species the mechanism consumes that no earlier mechanism step produces,
    in order of first use (intermediate/product/leaving labels excluded)."""
    produced, seen, out = set(), set(), []
    for step in mechanism_steps:
        for reactant in step.get("reactants", []):
            if (reactant.get("label") or "").lower() in {"intermediate", "product", "leaving"}:
                continue
            for smi in split_species(reactant.get("smiles")):
                key = canonical_species(smi)
                if key not in produced and key not in seen:
                    seen.add(key)
                    out.append(smi)
        for product in step.get("products", []):
            for smi in split_species(product.get("smiles")):
                produced.add(canonical_species(smi))
    return out


def find_scheme_reactants(
    reactions: List[Dict],
    mechanism_steps: List[Dict],
    provided: List[str],
) -> Tuple[List[Dict], List[Dict]]:
    """
    Reactants of the reaction scheme that are not in `provided`, in scheme
    order, each reported once.

    Consecutive reactions are split into segments, and a later segment can add
    a substrate of its own and consume the product of an earlier one (A043,
    B072, B082, C030, C080). The segments are walked in order: each one's
    missing substrates are added, and products of earlier segments are skipped
    whatever their label, otherwise an intermediate would end up in the prompt.

    Each scheme reactant is written the way the mechanism draws it. The scheme
    sometimes drops stereo (A045, C005, C075) or has a wrong charge (C054), so a
    scheme reactant is matched to the mechanism's starting species exactly, then
    ignoring stereo, then ignoring stereo and charges. A scheme reactant with no
    counterpart in the mechanism (B037: an extra O) is not added; it is returned
    in the second list instead.

    Returns (added species, unmatched scheme reactants). Each entry has
    "smiles", "label" and "reaction_id" (the scheme segment it belongs to).
    """
    mech_species = _mechanism_starting_species(mechanism_steps)
    by_key: Dict[str, str] = {}
    for level in range(3):
        for smi in mech_species:
            key = canonical_species(smi) if level == 0 else _loose_keys(smi)[level - 1]
            by_key.setdefault(f"{level}|{key}", smi)

    def mechanism_form(smi: str) -> Optional[str]:
        exact = canonical_species(smi)
        for level, key in enumerate((exact,) + _loose_keys(smi)):
            if f"{level}|{key}" in by_key:
                return by_key[f"{level}|{key}"]
        return None

    available = {canonical_species(s) for s in provided}
    available_loose = {_loose_keys(s)[0] for s in provided}
    produced = set()
    added, unmatched = [], []
    for i, rxn in enumerate(reactions):
        rxn_id = str(rxn.get("reaction_id", i + 1))
        for reactant in rxn.get("reactants", []):
            if (reactant.get("label") or "").lower() in _NEVER_ADDED_LABELS:
                continue
            for smi in split_species(reactant.get("smiles")):
                if canonical_species(smi) in produced:
                    continue
                form = mechanism_form(smi)
                if form is None:
                    unmatched.append({"smiles": smi, "label": reactant.get("label"), "reaction_id": rxn_id})
                    continue
                key = canonical_species(form)
                if key in available or _loose_keys(form)[0] in available_loose:
                    continue
                available.add(key)
                available_loose.add(_loose_keys(form)[0])
                added.append({"smiles": form, "label": reactant.get("label"), "reaction_id": rxn_id})
        for product in rxn.get("products", []):
            for smi in split_species(product.get("smiles")):
                produced.add(canonical_species(smi))
    return added, unmatched


def build_starting_reactants(
    step1_reactants: str,
    reactions: List[Dict],
    mechanism_steps: List[Dict],
) -> Tuple[str, List[Dict], List[Dict]]:
    """
    Starting Reactants: `step1_reactants` (the dot-joined step-1 reactants, as
    already shown to the model, atom-mapped or not) followed by the scheme
    reactants they leave out (see find_scheme_reactants).

    Added species carry no atom maps: in the mechanism data a species only gets
    map numbers in the step where it reacts, and those numbers are assigned per
    step, so they cannot be aligned with the step-1 numbering.

    Returns (Starting Reactants string, added species, unmatched scheme reactants).
    """
    added, unmatched = find_scheme_reactants(reactions, mechanism_steps, split_species(step1_reactants))
    if not added:
        return step1_reactants, [], unmatched
    return ".".join([step1_reactants] + [a["smiles"] for a in added]), added, unmatched
