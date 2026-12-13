# Kin selection pilot (KS-00–02)

Uses the existing discrete PPG engine directly. No PPO, kin recognition or helping reward. Asexual clonal inheritance with an optional binary mutation; founder labels are neutral ancestry markers, not Hamiltonian relatedness at a causal locus. Fixed local heuristic for both species in this pilot. KS-01 introduces a 50% metabolic advantage for allele 1 as a positive control only; KS-02 compares original adjacent birth with uniform free-cell birth. Both conditions retain original ecology otherwise. The existing episode and ID limits remain; do not interpret long runs beyond these limits.

Run from repository root:
```sh
python -m pytest predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection/test_simulation.py
python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.simulation --experiment KS-01 > ks01.jsonl
python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_selection.simulation --experiment KS-02 > ks02.jsonl
```

Each JSON line contains a seed, treatment and full trajectory. Compare paired seeds, report extinction and undefined identity/frequency separately; do not treat time steps as independent replicates. Local identity uses Chebyshev distance <=2 and subtracts global pair identity. Dispersal also changes competition and spatial structure; this is not a causal test of altruism. KS-01/02 are pilot protocols, not validated findings. No empirical claim until executed and analyzed.
