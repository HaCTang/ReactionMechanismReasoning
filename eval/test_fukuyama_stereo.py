"""Regression checks for the workbook cases in fukuyama_bench/stereochemistry.md."""

import json
from pathlib import Path

import pytest
from rdkit import Chem

import eval_infer_pathway as evaluator
import run_infer_pathway as inference


ROOT = Path(__file__).resolve().parents[1] / "fukuyama_bench" / "mechanisms"
CASES = """
A029 A044 B017 B021 B057 B101 B102 B103 C003 C005 C013 C015 C025 C026
C030 C036 C040 C043 C048 C053 C056 C070 C071 C078 C083 C091 C096 C103
""".split()


def read(case, filename):
    return json.loads((ROOT / case / filename).read_text(encoding="utf-8"))


def components(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return sorted(Chem.MolToSmiles(mol).split("."))


def orientations(mol):
    """Compare the same neighbours in map order. An implicit H comes last in RDKit."""
    tags = {
        Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW: -1,
    }
    result = {}
    for atom in mol.GetAtoms():
        tag = tags.get(atom.GetChiralTag())
        if atom.GetAtomicNum() != 6 or tag is None:
            continue
        ids = [n.GetAtomMapNum() for n in atom.GetNeighbors()]
        ids.extend([0] * atom.GetTotalNumHs())
        if len(ids) != 4 or len(set(ids)) != 4:
            continue
        swaps = sum(a > b for j, a in enumerate(ids) for b in ids[j + 1:])
        key = (atom.GetAtomMapNum(), tuple(sorted(ids)))
        result[key] = tag * (-1) ** swaps
    return result


def heavy_atoms(mol):
    atoms = [(a.GetAtomMapNum(), a.GetAtomicNum(), a.GetIsotope())
             for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    maps = [i for i, _, _ in atoms]
    assert 0 not in maps and len(set(maps)) == len(maps)
    return sorted(atoms)


@pytest.mark.parametrize("case", CASES)
def test_reference_steps(case):
    steps = read(case, "mechanism.json")["mechanism"]
    mapped = read(case, "mapped_rxn.json")["mechanism_rxn"]
    plain = read(case, "rxn.json")["mechanism_rxn"]
    assert len(steps) == len(mapped) == len(plain)
    predictions = []
    for j, (step, m, p) in enumerate(zip(steps, mapped, plain), 1):
        sides = m["mapped_rxn"].split(">>")
        unmapped = p["rxn_smiles"].split(">>")
        assert len(sides) == len(unmapped) == 2
        assert list(map(components, m["rxn_smiles"].split(">>"))) == list(map(components, unmapped))
        for key, s, u in zip(("reactants", "products"), sides, unmapped):
            ref = ".".join(item["smiles"] for item in step[key])
            assert components(s) == components(u) == components(ref), (case, j, key)
        left, right = map(Chem.MolFromSmiles, sides)
        assert heavy_atoms(left) == heavy_atoms(right), (case, j)
        before, after = orientations(left), orientations(right)
        # In these cases no annotated step inverts an intact tetrahedral carbon.
        for k in before.keys() & after.keys():
            assert before[k] == after[k], (case, j, k)
        predictions.append({"product_smiles": sides[1]})

    sample = inference.load_pathway_data(str(ROOT), case_ids=[case])[0]
    checkpoints = evaluator.load_checkpoints(str(ROOT), case)
    for lenient in (True, False):
        result = evaluator.compare_pathways_with_checkpoints(
            predictions, sample["ground_truth_pathway"], checkpoints, lenient=lenient
        )
        assert result["checkpoint_accuracy"] == 1, (case, lenient, result)


def mapped_side(case, step, side):
    rxn = read(case, "mapped_rxn.json")["mechanism_rxn"][step - 1]["mapped_rxn"]
    return Chem.MolFromSmiles(rxn.split(">>")[side])


def test_c070_secondary_carbons_retain_configuration():
    # Look along the same ordered ligands at each centre, with H last.
    # Each tuple gives (secondary carbon, oxygen, middle carbon, terminal CH2).
    arms = {
        5: [(5, 4, 8, 6), (10, 13, 8, 11)],
        6: [(12, 11, 15, 13), (17, 18, 15, 19)],
        7: [(3, 5, 2, 4), (6, 8, 2, 7)],
    }
    for step, centres in arms.items():
        for side in (0, 1):
            assigned = orientations(mapped_side("C070", step, side))
            for carbon, oxygen, middle, terminal in centres:
                order = [oxygen, middle, terminal, 0]
                swaps = sum(a > b for j, a in enumerate(order) for b in order[j + 1:])
                assert assigned[carbon, tuple(sorted(order))] * (-1) ** swaps == -1


def test_c083_overall_product_agrees_with_dehydration():
    data = read("C083", "mechanism.json")
    overall = data["reactions"][0]["products"][0]["smiles"]
    products = [p["smiles"] for p in data["mechanism"][-1]["products"]]
    assert components(overall) in [components(p) for p in products]


def test_c013_distinguishes_retained_alcohol_from_unspecified_lactol():
    for step, side, lactol in [(4, 1, 18), (5, 0, 18), (5, 1, 18), (6, 0, 22)]:
        mol = mapped_side("C013", step, side)
        tags = {a.GetAtomMapNum(): a.GetChiralTag() for a in mol.GetAtoms()}
        assert tags[16] != Chem.ChiralType.CHI_UNSPECIFIED
        assert tags[lactol] == Chem.ChiralType.CHI_UNSPECIFIED


def test_b102_alkene_geometry():
    mol = mapped_side("B102", 5, 1)
    bond = next(b for b in mol.GetBonds()
                if {b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()} == {1, 2})
    assert bond.GetStereo() == Chem.BondStereo.STEREOZ
