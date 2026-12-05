# Stereochemistry in 28 FukuyamaBench cases

These notes record proposed corrections relative to commit 3a09d35. The reference drawings were checked in a Chinese translation of Fukuyama's workbook. Case IDs follow this repository. In particular, the IpcBH₂ exercise was matched by its structures and reagents.

## Reading the changes

Atom numbers refer to a single step in `mapped_rxn.json`. They can change between steps. To test retention, put the four neighbouring atoms in a fixed order and compare the resulting tetrahedral orientations. A change in the SMILES traversal can exchange `@` and `@@`. A change in substituent priority can exchange R and S even when the centre retains its spatial arrangement.

The first data column lists all 53 apparent inversions detected at carbons with the same four neighbours in readable original steps. Two entries may describe a single erroneous intermediate entering and leaving a path. A dash means the issue concerns other information, such as missing geometry or an invalid mapped structure. Original steps C043/6, C053/5 and C083/8 could not be fully compared before repair. Free H₂ was omitted from the local tetrahedral comparison in C091 only. The molecules remain in the data.

The mapped steps column includes propagated changes. The checkpoint column gives **checkpoint numbers** whose reference product entries change. Each checkpoint may accept alternative steps. The last column refers to the overall reaction, where input includes reagents. The case notes below explain which side of the step was changed.

| Case | Apparent inversions in original maps | Edited mapped steps | Affected checkpoints | Overall change |
|---|---|---|---|---|
| [A029](mechanisms/A029) | Step 1 C20<br>Step 5 C22 | 1, 2, 3, 4, 5 | 1, 2, 3, 4 | input + target |
| [A044](mechanisms/A044) | Step 3 C7, C14 | 3, 4 | 2 | target |
| [B017](mechanisms/B017) | Step 2 C5<br>Step 3 C5 | 2, 3 | 2 | — |
| [B021](mechanisms/B021) | Step 1 C12 | 1, 2, 3 | 1, 2 | target |
| [B057](mechanisms/B057) | Step 1 C2 | 1, 2, 3, 4, 5, 6 | 1, 2, 3, 4 | — |
| [B101](mechanisms/B101) | Step 1 C2<br>Step 3 C27<br>Step 4 C9 | 1, 2, 3, 4, 5 | 1, 2, 3, 4 | input + target |
| [B102](mechanisms/B102) | Step 2 C2<br>Step 4 C28 | 1, 2, 4, 5 | 1, 4 | input + target |
| [B103](mechanisms/B103) | Step 1 C2, C9<br>Step 3 C16 | 1, 2, 3 | 1, 2 | — |
| [C003](mechanisms/C003) | Step 3 C13<br>Step 4 C6, C11, C21, C22 | 2, 3, 4 | 1, 2 | — |
| [C005](mechanisms/C005) | Step 6 C11 | 5, 6, 7, 9 | 4 | input |
| [C013](mechanisms/C013) | Step 4 C16 | 1, 2, 3, 4, 5, 6 | 1, 2, 3, 4 | — |
| [C015](mechanisms/C015) | Step 7 C2 | 3, 4, 5, 6, 7 | 3, 4 | — |
| [C025](mechanisms/C025) | Step 1 C3, C9<br>Step 6 C5 | 1, 2, 3, 4, 5, 6 | 1, 2, 3, 4 | — |
| [C026](mechanisms/C026) | Step 3 C7<br>Step 7 C10 | 3, 4, 5, 6, 7, 8 | 3, 4, 5 | target |
| [C030](mechanisms/C030) | Step 3 C7<br>Step 9 C19 | 3, 6, 7, 8, 9 | 3, 4, 5, 6 | — |
| [C036](mechanisms/C036) | Step 3 C20, C29<br>Step 4 C24 | 1, 2, 3, 4, 5 | 1, 2, 3, 4 | input + target |
| [C040](mechanisms/C040) | — | 3, 5, 6 | 3 | input |
| [C043](mechanisms/C043) | Step 1 C5<br>Step 2 C5<br>Step 3 C5<br>Step 4 C5 | 1, 2, 3, 4, 5, 6 | 1, 2, 3, 4, 5 | — |
| [C048](mechanisms/C048) | Step 2 C6 | 1, 2, 4 | 1 | — |
| [C053](mechanisms/C053) | Step 2 C3, C4<br>Step 4 C3, C4 | 2, 3, 4, 5 | 1 | — |
| [C056](mechanisms/C056) | Step 1 C12 | 1, 6, 7, 8 | 4, 5 | input + target |
| [C070](mechanisms/C070) | Step 5 C5, C10<br>Step 7 C3, C6 | 5, 6, 7 | 5, 6 | — |
| [C071](mechanisms/C071) | Step 8 C25 | 7, 8 | 4 | target |
| [C078](mechanisms/C078) | — | 5 | — | target |
| [C083](mechanisms/C083) | — | 8 | — | target |
| [C091](mechanisms/C091) | Step 5 C8 | 2, 3, 4, 5, 6, 7, 8 | 1, 2, 3, 4, 5 | target |
| [C096](mechanisms/C096) | Step 2 C6 | 1, 2, 3, 4, 5, 6, 7, 8 | 1, 2, 3, 4, 5 | input |
| [C103](mechanisms/C103) | Step 4 C2, C13 | 2, 3, 4, 5, 6 | 2, 3, 4, 5 | target |

## Worked example · C070

The starting polyol and the final diepoxide agree. Looking only at them misses two changes on each arm. Hold H away and read the directly attached oxygen, the carbon toward the middle of the chain and the terminal methylene in that order. The orientation is counterclockwise on **both** arms. Swapping the arms cannot turn both orientations clockwise.

| Step | First arm | Second arm | Consequence |
|---|---|---|---|
| 5 | Cl7 attacks C6, displacing O3 | Cl12 attacks C11, displacing O16 | C5–O4 and C10–O13 remain intact. The displaced terminal oxygens become the ester carbonyl oxygens. |
| 6 | Break acyl C3–O11 | Break acyl C8–O18 | Deacetylation preserves the secondary C12–O11 and C17–O18 bonds. |
| 7 | O5 attacks C4, displacing Cl10 | O8 attacks C7, displacing Cl9 | The substituted atoms are again methylenes. C3 and C6 retain configuration. |

Change the product of step 5, both sides of step 6 and the reactant of step 7. Checkpoints 5 and 6 refer to the affected intermediates.

## Interpretation and evaluation

Where a drawing specifies only relative stereochemistry, the files use one consistent representative. The choice does not establish an enantiomeric excess. In C013 the lactol bond is wavy in the drawing. Omitting the tetrahedral tag records that uncertainty. Exact SMILES comparison can still distinguish an explicitly specified epimer from the unspecified reference.

The changes touch 71 checkpoint entries in 26 cases. No checkpoint groups or scoring rules changed. For a new pathway-only evaluation, regenerate inputs for the following 16 cases because the overall reactants, conditions or target changed.

A029, A044, B021, B101, B102, C005, C026, C036, C040, C056, C071, C078, C083, C091, C096, C103.

Historical predictions and reported scores remain tied to their original data revision. The confidence fields in the mapped records retain the original automatic mapping scores.

Run the checks from the repository root.

```sh
python -m pytest -q eval/test_fukuyama_stereo.py eval/test_matching.py
```

For the 182 steps in these 28 cases, the checks compare molecular components across the three JSON files, verify heavy-atom correspondence and compare intact tetrahedral carbons. They also submit the mapped products to the current evaluator in both default and strict modes. The revised references match all 119 checkpoints in each mode. This tests agreement between files and the evaluator. It does not measure model accuracy.

A separate local comparison using RDKit and Open Babel agreed at all 392 comparable step/centre occurrences in the revised records, including assignments and omissions. This comparison cannot determine which absolute configuration a drawing intended. Inversions at sites undergoing substitution require case-specific interpretation.

## Case notes

### A029 · Ozonolysis

Leave the remote acetate-bearing C20 unchanged in step 1. Carry the adjacent benzyloxy-bearing C11 from the second solid wedge in the substrate through cleavage. Both remote configurations survive the workup.

### A044 · Periodate cleavage

Correct the two centres in the cyclic periodate intermediate. Cleavage consumes the central vicinal diol. The stereocentre in each protected ring survives. Specify C6 and C15 in step 4 and give both copies of the same chiral aldehyde in the overall products.

### B017 · Radical cyclization

The first ring closure leaves the alkynyl side chain on the same face at C5. Correct the structure between steps 2 and 3. The second closure previously undid the first apparent inversion.

### B021 · Allyloxycarbonyl deprotection

Keep the starting configuration of the proline ester. Formation of the allylpalladium species in step 1 changes the nitrogen substituent. No step breaks a bond at the alpha carbon C12 or depicts its epimerization. Carry the configuration into the final amine.

### B057 · Bromination and rearrangement

Bromination occurs at the exocyclic alkene. Keep the ring methyl at C2 on the face shown in the starting material through the bromonium ion and subsequent intermediates. The later rearrangement cannot account for inversion during bromination.

### B101 · Aziridine formation

Specify the missing azide-bearing centre in the substrate. Both carbon centres retain configuration during the Staudinger reaction and phosphorus transfer. Backside displacement at the former alcohol carbon inverts that centre upon ring closure. The two phenyl groups are cis in the aziridine.

### B102 · Epoxide to alkene

Start with cis phenyl groups. Invert only the carbon attacked during opening and then the other carbon upon closure to the selenium heterocycle. The resulting alkene is Z-stilbene. The original endpoint lacked double-bond geometry.

### B103 · Cyclic thionocarbonate

Follow the two oxygen-bearing carbons separately, including C16 and C9 in step 3. The alcohol oxygens react at the thiocarbonyl carbon. Both original C–O bonds persist through cyclization. Keep the phenyl groups cis until fragmentation gives the Z alkene. Symmetry can hide a change when comparing whole molecules.

### C003 · Nazarov cyclization and cationic cascade

Use the methyl groups and ring-junction hydrogens of the depicted product to align the earlier rings. Correct steps 2–3 and the pre-workup structure. In the step 2 map place the cation at C27 rather than C11, consistent with the new ring bonds. Keep the ethyl-bearing site unspecified where the drawing leaves it open.

### C005 · Silicon-containing cycloadduct

Preserve the cis relationship of methyl and ester at ring opening, including C11 in step 6. Align the adjacent centre during protonation. Restore the mapped Si–O cleavage, Si–F formation and missing fluoride. Include the drawn E geometry of the vinylsilane in the overall input.

### C013 · Achmatowicz rearrangement and cycloaddition

The original alcohol carbon C16 retains its C–O bond when O17 attacks C18 in step 4. Trace the depicted final configuration back through one representative pathway. The newly formed lactol C18 has a wavy C–OH bond. Leave it unspecified through ring opening, where it is numbered C22. Align the step 2 boundary with the protonated epoxide in the stepwise reference. The old map had already opened the epoxide at that boundary.

### C015 · Carbonyl ylide cycloaddition

Keep the workup product. In the step 3 adduct, both ends of the oxygen bridge (C2 and C4) must project to the same face. Align both with the drawn bridge and junction hydrogens. One end later becomes planar. C2 retains configuration through protonation of the alkoxide.

### C025 · Sugar ring

Keep the substituent orientations at C3 and C9 where step 1 leaves the local bonds intact. Follow the ring through subsequent renumbering, including the acetate-bearing carbon. Preserve the changes at the reacting centres.

### C026 · Aldol–Tishchenko reaction

The right-hand alkoxide retains configuration on addition to the aldehyde in step 3. Trace that carbon back from the diol. At the newly reduced benzylic carbon, the drawn OH is on the same face as the central methyl. The other OH is on the opposite face. Ester hydrolysis retains these relationships.

### C030 · Organoborane rearrangement

Retain the bridgehead relationship of the departing isopinocampheyl fragment in step 3. Carry the trans ring junction through migration and oxidation in the main fragment. Step 4 prepares a separate reagent. In step 9 record ethanol and methanol as separate product entries and the two waters separately so that the reference list agrees with dot-separated predictions.

### C036 · Glycoside cleavage

Read the entire chair in the drawing. Along C17–C25–C34–C43–C15–O16, the three OBn groups at C25, C34 and C43 point down, up and down. The hydroxymethyl ether points up. The starting anomeric bond is wavy. The other ring centres retain their configurations during cleavage. In the product OMe and the hydroxymethyl ether are on the same face. Please check this reconstruction against your edition.

### C040 · Intramolecular Diels–Alder reaction and Cope rearrangement

Specify both E double bonds in the dienol. Follow the depicted product back to the adduct in step 5. C4 and C10 carry the two carbon chains on opposite faces as required by the E dienophile. C5 and C9 connect to the same bridge. The assigned adduct represents one enantiomeric path and makes no claim of enantioselection.

### C043 · Cyclization of an ether

Retain the original ether-bearing centre C5 through the changes elsewhere in the ring. Trace the final alcohol stereocentre back to its formation. Restore the missing iodides in the mapped samarium species at workup.

### C048 · Opening of a bridged cycloadduct

Correct the first adduct and the reactant of step 2 at C6. N and S attach to the same face of the diene. Attack at sulfur cleaves N–S and leaves both carbon attachments intact. Keep the configuration of the opened intermediate. Repair the hydrogen count at mapped C10 in step 4.

### C053 · Intramolecular Hosomi–Sakurai reaction

Distinguish the two phenethyl groups by following the chain. The starting alcohol carbon becomes C13 next to the double bond in the final ring. Neither original stereocentre inverts during oxygen addition. Remove the paired inversions and fix the mapped hydrogen counts in step 5. The overall cis product stays unchanged.

### C056 · Aza-Diels–Alder reaction and cationic cyclization

Align the quaternary centre C12 with the starting drawing and carry C12 and C16 through the cascade. Leave the wavy starting site unspecified. In the step 6 adduct, trace C7 and C17 from the later structure. Assign C9 using the E alkene geometry and C31 using the C12–C16 bridge to C17.

### C070 · Double epoxide formation

Both substitutions occur at terminal methylene groups. The secondary carbons invert in the old step 5 and invert again in step 7. Correct the intervening structures on both arms. The starting material and final product stay unchanged. See the atom trace below.

### C071 · Mannich cyclization

Carry the final orientation of C25 back to the cyclization product in step 7. Rearomatization leaves that centre intact. The drawing and the final step retain the methyl ester. Restore it in the overall product, which had the free acid, and update its valence electron count.

### C078 · Imine hydrolysis

Retain C5 as the adjacent imine becomes an aldehyde. The drawing places OAc toward the viewer and CHO away. Specify the missing configuration in the step 5 product and the overall target.

### C083 · Dehydration to a cyclohexenone

Distinguish the saturated and unsaturated paths around the ring before comparing C7. The quaternary centre retains its neighbours. Keep the stepwise scoring product and align the overall product with it. In the map, C18 and C19 are CH2 and C22=C23 has one H at each end. Retain the benzyl ether connectivity of the input and stepwise record.

### C091 · Reductive opening of the N–O bridge (proposed)

The step 5 C8 inversion occurs without a change to its neighbours. For the proposed absolute assignment, follow the drawing with both hydroxymethyl groups and the amine on one face and Ph and Me on the other. Trace those centres back through cyclization. Please verify the absolute orientation against your edition. This change is isolated in its own commit.

### C096 · Carbene cyclopropanation

In step 2 the negative charge resides on oxygen. The methyl-bearing carbon C6 keeps its four bonds, including C–O, during addition of the carbene to the alkene. Retain it until actual C–O cleavage. At C3 the starting drawing has methoxy toward the viewer and vinyl away.

### C103 · Nitrone cycloaddition

Use the two original junction hydrogens and the methyl group to align the fused rings. Preserve C2, C4 and C12 in step 4. Align the pre-cycloaddition C13 with the earlier C–N bond. Carry the two newly formed centres through reductive opening and the change of projection.
