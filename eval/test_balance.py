#!/usr/bin/env python3
"""Tests for the atom and charge balance check (balance.py) on real
FukuyamaBench mechanisms."""

import json
import os

import balance as B
import run_infer_pathway as R

MECHANISMS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "fukuyama_bench", "mechanisms"
)


def _mechanism(case_id):
    with open(os.path.join(MECHANISMS_DIR, case_id, "mechanism.json"), encoding="utf-8") as f:
        return json.load(f)["mechanism"]


def _a020():
    sample = R.load_pathway_data(MECHANISMS_DIR, case_ids=["A020"])[0]
    return sample["prompt_starting_reactants"], _mechanism("A020")


def test_ground_truth_a020_is_balanced():
    """The reference pathway balances step by step: water and hydroxide made
    in one step are consumed in a later one."""
    prompt, mechanism = _a020()
    result = B.check_pathway_balance(
        [prompt], [[p["smiles"] for p in s["products"]] for s in mechanism], B.external_reagents(mechanism)
    )
    assert result["all_balanced"], result["steps"]


def test_missing_hydrogen_is_unbalanced():
    """Water written as a bare oxygen atom, a common slip in atom-mapped
    SMILES ([O:10] instead of [OH2:10]), breaks the balance."""
    prompt, _ = _a020()
    ok = B.check_pathway_balance([prompt], [["[CH2:1]=[C:2]([O-:3])c1ccccc1", "[OH2:10]"]])
    bad = B.check_pathway_balance([prompt], [["[CH2:1]=[C:2]([O-:3])c1ccccc1", "[O:10]"]])
    assert ok["steps"][0]["status"] == "balanced"
    assert bad["steps"][0]["status"] == "unbalanced"


def test_species_carried_along_unchanged_are_balanced():
    """A step that also lists species it did not touch (the whole system)
    balances: they are matched by the same species in the pool."""
    prompt, _ = _a020()
    result = B.check_pathway_balance(
        [prompt], [["[CH2]=C([O-])c1ccccc1", "O", "O=Cc1ccccc1"]]
    )
    assert result["all_balanced"]


def test_substrates_are_used_up():
    """A substrate listed once in the prompt cannot be consumed twice."""
    result = B.check_pathway_balance(["O=Cc1ccccc1"], [["O=Cc1ccccc1"], ["O=Cc1ccccc1.O=Cc1ccccc1"]])
    assert [s["status"] for s in result["steps"]] == ["balanced", "unbalanced"]


def test_reagents_from_the_conditions_are_not_used_up():
    """Reagents named only in the conditions text are available to every step."""
    result = B.check_pathway_balance(
        ["CC(=O)c1ccccc1"], [["CC(=[OH+])c1ccccc1"], ["[H+]"], ["[H+]"]], reagents=["[H+]"]
    )
    assert result["all_balanced"]


def test_unparsable_products():
    result = B.check_pathway_balance(["CCO"], [["C1CC"]])
    assert result["steps"][0]["status"] == "unparsable"


def test_ground_truth_benchmark_mostly_balanced():
    """Across all 319 reference pathways, the inferred-reactant check agrees
    with the mechanisms' own per-step balance for nearly every step (the
    remainder are steps the data itself leaves unbalanced or unparsable)."""
    total = balanced = 0
    for sample in R.load_pathway_data(MECHANISMS_DIR):
        mechanism = _mechanism(sample["case_id"])
        result = B.check_pathway_balance(
            [sample["prompt_starting_reactants"]],
            [[p["smiles"] for p in s["products"]] for s in mechanism],
            B.external_reagents(mechanism),
        )
        total += result["total_steps"]
        balanced += result["balanced_steps"]
    assert total == 1997
    assert balanced >= 1940
