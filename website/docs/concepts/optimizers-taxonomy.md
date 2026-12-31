---
sidebar_position: 3
title: Taxonomy of Optimizers
---

# Taxonomy of Optimizers

Opytimizer organizes algorithms into distinct categories based on their underlying inspiration and behavior:

* **Swarm-Based**: Algorithms modeled after collective intelligence (e.g., Particle Swarm Optimization, Ant Colony Optimization, Artificial Bee Colony).
* **Evolutionary**: Algorithms based on natural selection and genetic operators (e.g., Genetic Algorithms, Differential Evolution, Genetic Programming).
* **Science / Physics-Based**: Algorithms inspired by physical laws, chemical processes, or mathematical theories (e.g., Simulated Annealing, Gravitational Search Algorithm, Harmony Search).
* **Population-Based**: Algorithms modeled after the hunting and survival dynamics of animal populations (e.g., Grey Wolf Optimizer, Harris Hawks Optimization, Aquila Optimizer).
* **Social-Based**: Algorithms inspired by human social behavior (e.g., Brain Storm Optimization, Cohort Intelligence, Interactive Search Algorithm).
* **Boolean**: Algorithms that operate over binary decision variables (e.g., Boolean Particle Swarm Optimization, Boolean Manta Ray Foraging Optimization, UMDA).
* **Miscellaneous**: Algorithms that do not fit the categories above (e.g., Grid Search, Hill-Climbing, Cross-Entropy Method).
* **Multi-Objective**: Algorithms designed to optimize multiple conflicting objectives concurrently (e.g., NSGA-II, MOEA/D).

## Package Layout

Each category maps to a sub-package of `opytimizer.optimizers`:

* **`single_objective.swarm`**: `ABC`, `ABO`, `ACO`, `AF`, `BA`, `BOA`, `BWO`, `CS`, `CSA`, `EHO`, `FA`, `FFOA`, `FPA`, `FSO`, `GOA`, `JS`, `KH`, `MFO`, `MRFO`, `PIO`, `PSO`, `SBO`, `SCA`, `SFO`, `SOS`, `SSA`, `SSO`, `STOA`, `WAOA`, `WOA`, and variants.
* **`single_objective.evolutionary`**: `AGGEA`, `BEA`, `BSA`, `CE`, `CMAES`, `DE`, `EP`, `ES`, `FOA`, `GA`, `GP`, `HS`, `IWO`, `LSHADE`, `LSRTDE`, `RRA`, and variants.
* **`single_objective.science`**: `AIG`, `ASO`, `BH`, `CDO`, `EFO`, `EO`, `ESA`, `GSA`, `HGSO`, `LSA`, `MOA`, `MVO`, `SA`, `SMA`, `TEO`, `TWO`, `WCA`, `WDO`, `WEO`, `WWO`.
* **`single_objective.population`**: `AEO`, `AO`, `COA`, `EPO`, `GCO`, `GWO`, `HHO`, `LOA`, `OSA`, `PPA`, `PVS`, `RFO`.
* **`single_objective.social`**: `BSO`, `CI`, `ISA`, `LEO`, `MVPA`, `QSA`, `SSD`.
* **`single_objective.boolean`**: `BMRFO`, `BPSO`, `UMDA`.
* **`single_objective.misc`**: `AOA`, `CEM`, `DOA`, `GS`, `HC`, `NDS`.
* **`multi_objective.evolutionary`**: `KnEA`, `MOCE`, `MOEAD`, `MOEAD_CMAES`, `MOEAD_OnePlusOneCMA`, `NSGA2`, `NSGA3`, `RVEA`, `SPEA2`, and variants.

## Metaphor-Based Algorithms

> **The presence of an algorithm in Opytimizer is neither an endorsement nor a recommendation.**

The literature has a large number of algorithms described by metaphors of animals, physical phenomena and social behavior, cataloged by the [Evolutionary Computation Bestiary](https://fcampelo.github.io/EC-Bestiary/). The metaphor itself is not the problem: PSO also came from one, and is now established and studied mathematically. The problem is when it hides known ideas behind a new vocabulary, or replaces the evidence that the method works.

Many of the original papers have ambiguous formulations and no public code, and an executable version makes it easier to recognize a known method in disguise and to compare it with established ones. Where a paper is ambiguous, our code is one interpretation of it.

If you are choosing a method, prefer established ones, such as `DE`, `CMAES`, `LSHADE` and `NSGA2`. If you are studying a metaphor-based one, compare it with them under the same budget. We recommend reading:

* K. Sörensen. *Metaheuristics—the metaphor exposed*. International Transactions in Operational Research (2015). [doi:10.1111/itor.12001](https://doi.org/10.1111/itor.12001)
* C. Aranha et al. *Metaphor-based metaheuristics, a call for action: the elephant in the room*. Swarm Intelligence (2022). [doi:10.1007/s11721-021-00202-9](https://doi.org/10.1007/s11721-021-00202-9)
* C. L. Camacho-Villalón, M. Dorigo and T. Stützle. *Exposing the grey wolf, moth-flame, whale, firefly, bat, and antlion algorithms: six misleading optimization techniques inspired by bestial metaphors*. International Transactions in Operational Research (2023). [doi:10.1111/itor.13176](https://doi.org/10.1111/itor.13176)
* F. Campelo and C. Aranha. *Lessons from the Evolutionary Computation Bestiary*. Artificial Life (2023). [doi:10.1162/artl_a_00402](https://doi.org/10.1162/artl_a_00402)

## Tensorized Variants

Some optimizers provide vectorized versions that update the whole population at once and can run on GPU:

* **`*Tensor`**: Vectorized implementations that require a tensorized space (e.g., `PSOTensor`, `CMAESTensor`, `DETensor`, `LSHADETensor`, `LSRTDETensor`, `NSGA2Tensor`, `MOEADTensor`, `RVEATensor`).
* **`*Cuda`**: Implementations tailored for CuPy execution (e.g., `PSOCuda`, `CMAESCuda`, `DECuda`, `NSGA2Cuda`, `MOEADCuda`, `RVEACuda`).
