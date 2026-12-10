#!/usr/bin/env python3
"""
Atom and charge balance check for predicted mechanism pathways.

This is a separate check from step matching (matching.py): it does not compare
against the ground truth, only asks whether each predicted step conserves
atoms (hydrogen included) and charge.

A predicted step only lists its products, so its reactants are inferred. The
checker keeps a pool of available species: the prompt's starting reactants,
plus every product of earlier steps that has not been consumed since. A step
is balanced iff some sub-multiset of the pool has exactly the same element
counts and total charge as the step's products; that sub-multiset is taken as
the step's reactants, removed from the pool, and the products are added. This
works whether a model writes only the species a step forms or the whole
reaction system: unchanged species in the products are matched by the same
species in the pool.

Reagents that the prompt only names in the conditions text (an acid, water,
Et3N, ...) have no SMILES in the prompt. They are supplied separately as
reagents: available to every step, up to MAX_REAGENT_COPIES copies per step,
and never used up. external_reagents() takes them from the ground-truth
mechanism: the species a step consumes that no earlier step produced, except
substrates, intermediates and products. Substrates stay limited to the
copies the prompt lists.
"""

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Limit on search nodes per step; past it the step is reported "undetermined".
MAX_SEARCH_NODES = 200_000

# Copies of each reagent one step may consume.
MAX_REAGENT_COPIES = 4

# Labels of mechanism reactants that are not reagents.
_NON_REAGENT_LABELS = {"substrate", "intermediate", "product"}

Formula = Tuple[Tuple[str, int], ...]  # sorted (element, count) pairs; "+" holds the charge


def species_formula(smiles: str) -> Optional[Formula]:
    """Element counts (hydrogens included) and total charge of one species.

    Atom maps are ignored. Charge is stored under the key "+". Returns None
    if RDKit cannot parse the SMILES.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    counts: Counter = Counter()
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
        counts["H"] += atom.GetTotalNumHs()
        counts["+"] += atom.GetFormalCharge()
    return tuple(sorted((k, v) for k, v in counts.items() if v != 0))


def _map_free(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def external_reagents(mechanism_steps: Sequence[Dict]) -> List[str]:
    """Reagents of a ground-truth mechanism that enter from outside.

    Species a step consumes that no earlier step produced, except those
    labeled substrate, intermediate or product; one entry per distinct
    species, in order of first use.
    """
    produced, seen, reagents = set(), set(), []
    for step in mechanism_steps:
        for reactant in step.get("reactants", []):
            key = _map_free(reactant.get("smiles", ""))
            label = (reactant.get("label") or "").lower()
            if key and key not in produced and key not in seen and label not in _NON_REAGENT_LABELS:
                seen.add(key)
                reagents.append(reactant["smiles"])
        for product in step.get("products", []):
            key = _map_free(product.get("smiles", ""))
            if key:
                produced.add(key)
    return reagents


def _species(smiles_list: Sequence[str]) -> Tuple[List[str], Optional[List[Formula]]]:
    """Split dot-joined SMILES into single species and compute their formulas."""
    species = [s for smi in smiles_list if smi for s in smi.split(".") if s]
    formulas = [species_formula(s) for s in species]
    if any(f is None for f in formulas):
        return species, None
    return species, formulas


def _find_reactants(pool: List[Formula], target: Counter) -> Tuple[Optional[List[int]], bool]:
    """Indices of a sub-multiset of pool whose summed formula equals target.

    Returns (indices or None, search_exhausted). search_exhausted is False
    when the node limit cut the search short.
    """
    # Largest species first; identical formulas end up adjacent.
    order = sorted(
        range(len(pool)),
        key=lambda i: (-sum(v for k, v in pool[i] if k not in ("H", "+")), pool[i]),
    )
    nodes = 0

    def fits(remaining: Counter, formula: Formula) -> bool:
        # Charge can go either way; every element count must stay non-negative.
        return all(k == "+" or remaining[k] >= v for k, v in formula)

    def done(remaining: Counter) -> bool:
        return all(v == 0 for v in remaining.values())

    def search(pos: int, remaining: Counter, chosen: List[int]) -> Optional[List[int]]:
        nonlocal nodes
        nodes += 1
        if nodes > MAX_SEARCH_NODES:
            return None
        if done(remaining):
            return list(chosen)
        if pos == len(order):
            return None
        i = order[pos]
        formula = pool[i]
        if fits(remaining, formula):
            for k, v in formula:
                remaining[k] -= v
            chosen.append(i)
            found = search(pos + 1, remaining, chosen)
            chosen.pop()
            for k, v in formula:
                remaining[k] += v
            if found is not None:
                return found
        # Skip every remaining copy of the same species at once, so identical
        # species are not tried in all their orders.
        nxt = pos + 1
        while nxt < len(order) and pool[order[nxt]] == formula:
            nxt += 1
        return search(nxt, remaining, chosen)

    found = search(0, target, [])
    return found, nodes <= MAX_SEARCH_NODES


def check_pathway_balance(
    starting_species: Sequence[str],
    step_products: Sequence[Sequence[str]],
    reagents: Sequence[str] = (),
) -> Dict:
    """Check atom and charge balance of every step of a predicted pathway.

    Args:
        starting_species: SMILES of the species the prompt provides (dot-joined
            strings are split).
        step_products: For each predicted step, its product SMILES.
        reagents: SMILES of reagents available to every step without being
            used up (see external_reagents).

    Returns:
        {"steps": [{"step", "status"}...], "balanced_steps", "total_steps",
         "all_balanced"} where status is "balanced", "unbalanced",
        "unparsable" or "undetermined" (search limit reached).
    """
    pool_smiles, pool = _species(starting_species)
    if pool is None:
        # Keep the parsable starting species; an unparsable prompt species
        # should not happen, but must not crash the evaluation.
        pairs = [(s, species_formula(s)) for s in pool_smiles]
        pool_smiles = [s for s, f in pairs if f is not None]
        pool = [f for _, f in pairs if f is not None]
    reagent_formulas = [f for f in (species_formula(r) for r in reagents) if f is not None]
    reagent_supply = [f for f in reagent_formulas for _ in range(MAX_REAGENT_COPIES)]

    steps = []
    for n, products in enumerate(step_products, start=1):
        prod_smiles, prod_formulas = _species(products)
        if not prod_smiles or prod_formulas is None:
            steps.append({"step": n, "status": "unparsable"})
            continue
        target: Counter = Counter()
        for formula in prod_formulas:
            for k, v in formula:
                target[k] += v
        found, exhausted = _find_reactants(pool + reagent_supply, target)
        if found is None:
            steps.append({"step": n, "status": "unbalanced" if exhausted else "undetermined"})
        else:
            steps.append({"step": n, "status": "balanced"})
            # Pool species are used up; reagents (indices past the pool) are not.
            for i in sorted((i for i in found if i < len(pool)), reverse=True):
                del pool[i]
                del pool_smiles[i]
        # Products join the pool either way, so later steps can still be checked.
        pool.extend(prod_formulas)
        pool_smiles.extend(prod_smiles)

    balanced = sum(s["status"] == "balanced" for s in steps)
    return {
        "steps": steps,
        "balanced_steps": balanced,
        "total_steps": len(steps),
        "all_balanced": bool(steps) and balanced == len(steps),
    }
