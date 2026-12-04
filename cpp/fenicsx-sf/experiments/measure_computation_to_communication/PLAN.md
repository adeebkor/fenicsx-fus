# Experiment plan

Work through one stage at a time. Keep operator measurements separate
from full-solver measurements.

## 1. Establish the operator experiment

- [x] Create a small hexahedral mesh and scalar function space.
- [x] Count owned, shared, interior and ghost DoFs.
- [x] Count local cells and communication neighbours.
- [x] Count sent values, including multiple destinations.
- [x] Check that global sent values equal global ghost values.
- [x] Estimate payload bytes per forward exchange.
- [x] Implement forward exchange, output reset, stiffness and reverse exchange.
- [x] Measure the four phases separately using MPI_Wtime.
- [x] Add five warm-ups and fifty measured applications.
- [x] Save three independent runs as per-rank CSV records and logs.
- [x] Compare bound and unbound execution.
- [ ] Verify the corrected CSV writer produces no extra empty column.
- [ ] Complete the general README and batch documentation.
- [ ] Preserve the source revision used for each batch.

## 2. Complete a P4 operator scaling pilot

- [ ] Fix one mesh size for all rank counts.
- [ ] Select rank counts supported by the machine.
- [ ] Run each configuration three times with consistent binding.
- [ ] Check counts and configuration labels for every batch.
- [ ] Summarise timing variability and workload imbalance.
- [ ] Plot computation, preparation and communication-call times.
- [ ] Report communication payload relative to owned DoFs.

Do not interpret local Docker timings as inter-node network measurements.

## 3. Extend operator measurements to P2–P6

- [ ] Choose and document fixed-mesh or approximately equal-DoF comparison.
- [ ] Check memory requirements for each degree.
- [ ] Keep the mesh fixed within each degree's strong-scaling series.
- [ ] Run P2, P3, P4, P5 and P6.
- [ ] Check counts and timing variability.
- [ ] Compare how degree changes computation and communication requirements.

## 4. Prepare the solver-level experiment

- [ ] Inspect the linear attenuating solver's RHS and RK4 sequence.
- [ ] List local operators, vector updates and boundary contributions.
- [ ] Identify the actual forward and reverse exchanges.
- [ ] Determine which contributions share an exchange.
- [ ] Define non-overlapping timing regions and the total-time scope.
- [ ] Add solver_main.cpp and a separate executable.
- [ ] Reuse existing solver code; avoid a duplicate solver implementation.

## 5. Verify and measure solver-level behaviour

- [ ] Confirm instrumentation preserves the numerical result.
- [ ] Check exchange counts and payload per RK stage and time step.
- [ ] Measure computation, communication calls and remaining overhead.
- [ ] Record total elapsed time separately.
- [ ] Define an appropriate warm-up and repetition protocol.
- [ ] Run a small P4 scaling pilot.
- [ ] Review variability before extending the study.

## 6. Prepare paper evidence

- [ ] Select representative plots and a configuration table.
- [ ] Define all ratios and rank-aggregation methods explicitly.
- [ ] Explain that communication-call time includes waiting.
- [ ] Distinguish operator results from solver results.
- [ ] Distinguish single-node results from historical CSD3 results.
- [ ] Archive code, environment details, raw results and analysis.
