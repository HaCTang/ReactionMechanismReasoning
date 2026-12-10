#!/usr/bin/env python3
"""Tests for the RL reward (chemistry_rewards.py), which judges steps with
evaluation's matching function."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chemistry_rewards as C  # noqa: E402

# A020-like Claisen-Schmidt start, ground truth written FlowER-style: the
# whole reaction system at every step.
STARTING = "CC(=O)c1ccccc1.[OH-].O=Cc1ccccc1"
ENOLATE = "[CH2]=C([O-])c1ccccc1"
ALKOXIDE = "[O-]C(CC(=O)c1ccccc1)c1ccccc1"
GT = json.dumps([
    {"step_id": 0, "products": f"{ENOLATE}.O.O=Cc1ccccc1"},
    {"step_id": 1, "products": f"{ALKOXIDE}.O"},
])
INFO = {"starting_reactants": STARTING}


def _answer(*steps):
    return "## Result\n```json\n" + json.dumps(
        [{"step_id": i + 1, "product_smiles": s} for i, s in enumerate(steps)]
    ) + "\n```"


def test_formed_species_alone_score_full():
    """Writing only what each step forms is enough; the whole system is not required."""
    assert C.compute_score("t", _answer(ENOLATE, ALKOXIDE), GT, INFO) == 1.0


def test_whole_system_and_extra_species_still_score_full():
    assert C.compute_score("t", _answer(f"{ENOLATE}.O.O=Cc1ccccc1", f"{ALKOXIDE}.O.[Na+]"), GT, INFO) == 1.0


def test_copying_the_starting_reactants_scores_only_validity():
    assert C.compute_score("t", _answer(STARTING, STARTING), GT, INFO) == 0.1


def test_missing_required_species_is_not_a_match():
    """The water byproduct alone does not match step 1."""
    assert C.compute_score("t", _answer("O", ALKOXIDE), GT, INFO) == (0.1 + 1.0) / 2


def test_extra_predicted_steps_between_matches_are_allowed():
    """Every ground-truth step is a checkpoint matched in order, as in evaluation."""
    protonated = "CC(=[OH+])c1ccccc1"
    assert C.compute_score("t", _answer(protonated, ENOLATE, ALKOXIDE), GT, INFO) == 1.0


def test_step_one_without_starting_reactants_falls_back_to_largest_species():
    """Without starting reactants, step 1 requires its largest species, even
    when that is a spectator the step does not form - so copying the input
    can then earn step 1."""
    spectator = "CCCCCCCCCCCCCC(=O)c1ccccc1"
    gt = json.dumps([
        {"step_id": 0, "products": f"{ENOLATE}.O.{spectator}"},
        {"step_id": 1, "products": f"{ALKOXIDE}.O"},
    ])
    starting = f"CC(=O)c1ccccc1.[OH-].{spectator}"
    assert C.label_ground_truth(json.loads(gt))[0]["product_labels"] == [None, None, None]
    assert C.compute_score("t", _answer(spectator, "C"), gt, {}) == (1.0 + 0.1) / 2
    assert C.compute_score("t", _answer(spectator, "C"), gt, {"starting_reactants": starting}) == 0.1


def test_labels_mark_the_largest_formed_species_as_required():
    labeled = C.label_ground_truth(json.loads(GT), STARTING)
    assert labeled[0]["product_labels"] == ["intermediate", "leaving", "spectator"]
    assert labeled[1]["product_labels"] == ["intermediate", "spectator"]


def test_extra_info_as_json_string():
    assert C.compute_score("t", _answer(ENOLATE, ALKOXIDE), GT, json.dumps(INFO)) == 1.0


def test_format_penalties_unchanged():
    assert C.compute_score("t", "no result here", GT, INFO) == -1.0
    assert C.compute_score("t", "## Result\n```json\n[{\"step_id\": 1,", GT, INFO) == -0.5


def test_v5_reward_kept_for_reproduction():
    """compute_score_v5 still requires the whole system as one exact string."""
    assert C.compute_score_v5("t", _answer(ENOLATE, ALKOXIDE), GT) == 0.1
    assert C.compute_score_v5("t", _answer(f"{ENOLATE}.O.O=Cc1ccccc1", f"{ALKOXIDE}.O"), GT) == 1.0
