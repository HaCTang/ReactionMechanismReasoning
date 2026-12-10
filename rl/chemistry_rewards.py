#!/usr/bin/env python3
"""
Custom reward function for verl GSPO training on reaction mechanism prediction.

Reward design v6: steps are judged by the same function as evaluation
(eval/eval_infer_pathway.compare_pathways with eval/matching.match_step).

  - Parse model output as JSON array of steps from ## Result section
  - Every ground-truth step is a checkpoint, matched in order: a predicted
    step matches when it contains the step's required species; extra
    species are not penalized, and predicted steps between matches are
    allowed (as in evaluation).
  - Per ground-truth step: matched 1.0; otherwise 0.1 if the predicted step
    at the same position exists and is valid SMILES; otherwise 0.0
  - Final reward = mean(step_scores)

Required species. Evaluation reads them from mechanism.json labels; RL
ground truth has no labels, so they are derived: a step's required species
is the largest species (by heavy atoms) it forms, i.e. that is not among
the species before the step (the starting reactants for step 1, else the
previous step's products). This works both for rows that list the whole
reaction system at every step (FlowER) and for rows that list only the
step's products. Step 1 needs the starting reactants, read from
extra_info["starting_reactants"]; without them it falls back to the largest
species of the step.

Extraction error penalties (unchanged from v5):
  - No "## Result" section at all (reasoning truncation/loop): -1.0
  - "## Result" present but JSON unparseable (truncated JSON): -0.5

Changes from v5:
  - Step match: same judge as evaluation (required species, in-order
    checkpoint search) instead of whole-string canonical SMILES equality,
    which rewarded rewriting the whole system and penalized any byproduct
    left out.
  - compute_score_v5 keeps the v5 reward, which trained the paper model; set
    custom_reward_function.name=compute_score_v5 to reproduce it.

Examples (GT has 3 steps):
  3/3 matched → 1.0
  1/3 matched, 2 unmatched but valid → (1.0 + 0.1 + 0.1) / 3 = 0.4
  0/3 matched, all valid → 0.1
  Predict only 1 step (matched) → (1.0 + 0 + 0) / 3 = 0.33
  No ## Result section → -1.0
  ## Result but bad JSON → -0.5
"""

import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence

from rdkit import Chem
from rdkit import RDLogger

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from eval_infer_pathway import compare_pathways, remove_atom_mapping  # noqa: E402
from matching import canonicalize_smiles as canonical_species, heavy_atom_count  # noqa: E402

# Suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')


def is_valid_smiles(smiles: str) -> bool:
    """Check if a SMILES string is valid using RDKit."""
    if not smiles or not isinstance(smiles, str):
        return False
    try:
        for mol_smiles in smiles.split('.'):
            mol_smiles = mol_smiles.strip()
            if not mol_smiles:
                continue
            mol = Chem.MolFromSmiles(mol_smiles)
            if mol is None:
                return False
        return True
    except Exception:
        return False


def _species(smiles: str) -> List[str]:
    """Single species of a dot-joined SMILES, atom maps removed."""
    if not smiles or not isinstance(smiles, str):
        return []
    return [x.strip() for x in remove_atom_mapping(smiles).split(".") if x.strip()]


def label_ground_truth(gt_steps: Sequence[Dict], starting_reactants: Optional[str] = None) -> List[Dict]:
    """Ground-truth pathway in evaluation's format, with derived labels.

    The largest species a step forms is labeled "intermediate" (so it is the
    step's required species); other formed species are labeled "leaving" and
    species already present before the step "spectator". When nothing can be
    told apart (step 1 without starting reactants, or a step that forms
    nothing new), all labels are None and evaluation's fallback, the largest
    species of the step, applies.
    """
    before = {canonical_species(s) for s in _species(starting_reactants)} if starting_reactants else None
    pathway = []
    for i, step in enumerate(gt_steps):
        products = _species(step.get("products", ""))
        keys = [canonical_species(s) for s in products]
        labels: List[Optional[str]] = [None] * len(products)
        if before is not None:
            formed = [j for j, k in enumerate(keys) if k is None or k not in before]
            if formed:
                main = min(formed, key=lambda j: (-heavy_atom_count(products[j]), keys[j] or products[j]))
                labels = ["spectator"] * len(products)
                for j in formed:
                    labels[j] = "leaving"
                labels[main] = "intermediate"
        pathway.append({"step_id": i + 1, "products": products, "product_labels": labels})
        before = {k for k in keys if k}
    return pathway


def _extra_info_dict(extra_info) -> Dict:
    if isinstance(extra_info, dict):
        return extra_info
    if isinstance(extra_info, str):
        try:
            value = json.loads(extra_info)
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def parse_model_output(output: str) -> tuple[list[dict], str]:
    """
    Parse model output to extract predicted steps.

    Returns:
        (steps, status) where status is one of:
        - "ok": successfully parsed steps from ## Result section
        - "no_result_section": response has no ## Result section (truncated reasoning)
        - "json_parse_fail": ## Result found but JSON is unparseable (truncated JSON)
    """
    # Check for ## Result section
    has_result_section = "## Result" in output

    if not has_result_section:
        return [], "no_result_section"

    # Extract content after ## Result
    result_content = output.split("## Result")[-1]

    # Try to find JSON block in ```json ... ``` or ``` ... ```
    json_block_patterns = [
        r'```json\s*([\[\{].*?[\]\}])\s*```',
        r'```\s*([\[\{].*?[\]\}])\s*```',
    ]

    raw_json = None
    for pattern in json_block_patterns:
        matches = re.findall(pattern, result_content, re.DOTALL)
        if matches:
            raw_json = matches[-1]
            break

    # Fallback: find bare JSON array or object in result section
    if raw_json is None:
        array_match = re.search(r'(\[\s*\{.*?\}\s*\])', result_content, re.DOTALL)
        if array_match:
            raw_json = array_match.group(1)

    if raw_json is None:
        return [], "json_parse_fail"

    steps = []
    try:
        data = json.loads(raw_json)
        # Handle both array and object with "steps" key
        if isinstance(data, list):
            step_list = data
        elif isinstance(data, dict) and "steps" in data:
            step_list = data["steps"]
        else:
            step_list = []

        for step in step_list:
            if isinstance(step, dict) and "product_smiles" in step:
                steps.append({
                    "step_id": step.get("step_id", len(steps) + 1),
                    "product_smiles": step["product_smiles"],
                })
        if steps:
            return steps, "ok"
        return [], "json_parse_fail"
    except (json.JSONDecodeError, TypeError):
        return [], "json_parse_fail"


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    """
    Compute reward score for a single reaction mechanism prediction.

    Args:
        data_source: identifier for the data source (unused, required by verl)
        solution_str: model's generated output string
        ground_truth: JSON string of ground truth steps
            Format: [{"step_id": 0, "products": "SMILES..."}, ...]
        extra_info: dict (or JSON string) from the data row; its
            "starting_reactants", when present, sets step 1's required species

    Returns:
        float reward in [-1.0, 1.0]
    """
    # Parse ground truth
    try:
        gt_steps = json.loads(ground_truth)
    except (json.JSONDecodeError, TypeError):
        return 0.0

    if not gt_steps:
        return 0.0

    # Parse model output (no regex fallback — must have ## Result with valid JSON)
    pred_steps, parse_status = parse_model_output(solution_str)

    if parse_status == "no_result_section":
        # Reasoning truncation/loop: no ## Result section at all
        return -1.0

    if parse_status == "json_parse_fail":
        # ## Result present but JSON is truncated or malformed
        return -0.5

    starting_reactants = _extra_info_dict(extra_info).get("starting_reactants")
    gt_pathway = label_ground_truth(gt_steps, starting_reactants)
    num_gt = len(gt_pathway)

    # Same judge as evaluation; every ground-truth step is its own checkpoint.
    comparison = compare_pathways(
        pred_steps, gt_pathway, lenient=True, checkpoints=[[i + 1] for i in range(num_gt)]
    )
    matched = {m["checkpoint"] for m in comparison.get("checkpoint_matches", []) if m["match"]}

    step_scores = []
    for i in range(num_gt):
        if i + 1 in matched:
            step_scores.append(1.0)   # matched
        elif i < len(pred_steps) and is_valid_smiles(pred_steps[i].get("product_smiles", "")):
            step_scores.append(0.1)   # unmatched but valid SMILES
        else:
            step_scores.append(0.0)   # invalid SMILES or missing step

    return sum(step_scores) / num_gt


def _canonical_system_v5(smiles: str) -> Optional[str]:
    """v5: canonical SMILES of a whole dot-joined system, maps removed, sorted."""
    if not smiles or not isinstance(smiles, str):
        return None
    try:
        mols = []
        for mol_smiles in smiles.split('.'):
            mol_smiles = mol_smiles.strip()
            if not mol_smiles:
                continue
            mol = Chem.MolFromSmiles(mol_smiles)
            if mol is None:
                return None
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            mols.append(Chem.MolToSmiles(mol, canonical=True))
        return '.'.join(sorted(mols))
    except Exception:
        return None


def compute_score_v5(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    """Reward v5 (paper model): step i of the prediction must equal ground-truth
    step i as a whole canonical SMILES string; otherwise 0.1 if valid, else 0."""
    try:
        gt_steps = json.loads(ground_truth)
    except (json.JSONDecodeError, TypeError):
        return 0.0
    if not gt_steps:
        return 0.0

    pred_steps, parse_status = parse_model_output(solution_str)
    if parse_status == "no_result_section":
        return -1.0
    if parse_status == "json_parse_fail":
        return -0.5

    step_scores = []
    for i, gt_step in enumerate(gt_steps):
        if i < len(pred_steps):
            pred_product = pred_steps[i].get("product_smiles", "")
            pred_canon = _canonical_system_v5(pred_product)
            if pred_canon is not None and pred_canon == _canonical_system_v5(gt_step.get("products", "")):
                step_scores.append(1.0)
            elif is_valid_smiles(pred_product):
                step_scores.append(0.1)
            else:
                step_scores.append(0.0)
        else:
            step_scores.append(0.0)
    return sum(step_scores) / len(gt_steps)
