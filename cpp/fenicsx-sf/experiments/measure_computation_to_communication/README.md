# Computation and communication measurements

This experiment investigates the balance between local computation and
MPI communication in the sum-factorised implementation of FEniCSx-FUS.

It records partition statistics, estimates communication payload and
measures elapsed time inside numerical operations and ghost exchanges.

## Organisation

```text
measure_computation_to_communication/
├── README.md
├── PLAN.md
├── operator/
│   ├── main.cpp
│   ├── forms.py
│   ├── CMakeLists.txt
│   ├── run_experiments.sh
│   └── results/
└── solver/
```

- `operator/` contains the implemented stiffness-operator experiment.
- `solver/` is reserved for profiling the linear attenuating solver.
- `PLAN.md` tracks implementation and measurement tasks.
- Each results batch has its own README documenting the executed setup.

Operator and solver experiments are separate because they measure
different operation sequences and communication requirements.

## Current implementation

The operator experiment applies one scalar stiffness operator using:

1. Forward exchange of input ghost values.
2. Zeroing of the output vector, including ghost entries.
3. Local sum-factorised stiffness computation.
4. Reverse exchange and accumulation onto owning ranks.

The stiffness kernel does not perform the ghost exchanges internally.
The experiment explicitly performs and measures them.

The current implementation uses double precision and a structured
hexahedral mesh. Polynomial degree and cells per direction are set
in `operator/main.cpp`.

This experiment does not yet measure a complete RK stage or time step.

## Partition statistics

Each rank records:

| Quantity           | Meaning                                               |
| ------------------ | ----------------------------------------------------- |
| Owned cells        | Cells assigned to the rank                            |
| Owned DoFs         | DoFs uniquely owned by the rank                       |
| Shared DoFs        | Unique owned DoFs stored as ghosts on other ranks     |
| Interior DoFs      | Owned DoFs minus shared DoFs                          |
| Ghost DoFs         | Local copies of DoFs owned by other ranks             |
| Sent values        | Forward-exchange values, counted once per destination |
| Send neighbours    | Unique ranks receiving owned values                   |
| Receive neighbours | Unique ranks owning ghost values                      |

Interior DoFs are not themselves shared. Their operator updates may
still depend on ghost values.

A shared DoF sent to three ranks counts as one shared DoF and three
sent values.

The global consistency checks are:

```text
sum(owned DoFs) = global DoFs
sum(sent values) = sum(ghost DoFs)
owned DoFs = shared DoFs + interior DoFs, on each rank
```

Neighbour counts describe communication partners, not necessarily the
number of underlying MPI messages.

## Communication payload

For one forward exchange of one double-precision scalar vector:

```text
Sent bytes     = 8 × sent values
Received bytes = 8 × ghost DoFs
Endpoint bytes = sent bytes + received bytes
```

These estimates exclude MPI protocol overhead.

Summing endpoint bytes across all ranks counts each transfer twice:
once at the sender and once at the receiver.

A reverse exchange reverses the send and receive roles. The complete
stiffness application includes both a forward and a reverse exchange.

## Timing methodology

The current experiment performs:

- Five warm-up applications.
- Fifty measured applications per execution.
- Three independent executions per batch.

Every application updates input ghosts, resets the output, applies the
stiffness kernel and accumulates output contributions.

`MPI_Wtime()` measures four separate regions:

| CSV column         | Operation                         |
| ------------------ | --------------------------------- |
| `forward_time`     | Forward ghost exchange            |
| `preparation_time` | Output-vector zeroing             |
| `computation_time` | Local stiffness kernel            |
| `reverse_time`     | Reverse exchange and accumulation |

Values are mean elapsed seconds per application on each rank.

Setup, partition diagnostics, result gathering, printing and file writing
are outside these timed regions. There are currently no explicit barriers
between warm-up and measurement or between measured phases.

Communication-call time includes packing, unpacking, accumulation and
waiting as applicable. It is not pure data-transfer time.

The sum of phase times excludes bookkeeping between timed regions;
it is not a separately measured end-to-end application time.

## Building and running

Run the following inside the configured DOLFINx environment, starting
from `operator/`:

```bash
cmake -S . -B build
cmake --build build -j
bash run_experiments.sh
```

The script currently uses MPICH/Hydra binding options:

```bash
mpirun -n 4 -bind-to core -map-by core \
    ./build/MEASURE_COMPUTATION_TO_COMMUNICATION \
    results.csv
```

Binding options may need adjustment for another MPI implementation.

The source selects the degree and mesh resolution. Rebuild after
changing them.

The script's `degree` and `cells_per_direction` variables label the
results folder; they do not change the executable's configuration.
Keep them consistent with `main.cpp`.

The script's `ranks` variable controls the MPI process count.

## Results

The script creates one timestamped folder per batch:

```text
operator/results/
└── <machine>/
    └── dolfinx-<version>/
        └── <timestamp>_p<degree>_n<cells-per-direction>_r<ranks>/
            ├── README.md
            ├── run_1.csv
            ├── run_1.log
            ├── run_2.csv
            ├── run_2.log
            ├── run_3.csv
            └── run_3.log
```

Each CSV contains one row per MPI rank. Rank 0 writes the gathered
records to prevent interleaved file output.

The filename identifies the independent execution. Each timing value
is an average over that execution's measured applications.

Create the batch README manually and record:

- Machine and Docker environment.
- DOLFINx and MPI versions.
- Docker image/tag.
- Code commit and any uncommitted changes.
- Compiler and optimisation flags.
- Degree, mesh resolution and MPI rank count.
- Warm-up and measured iteration counts.
- Launch command and binding options.
- Barrier placement.
- Execution issues and observations.

Preserve a source snapshot when a commit does not fully identify the
executed code. Keep historical results unchanged when reorganising files.

## Analysis

For each rank, define:

```text
Communication-call time = forward_time + reverse_time

Computation-to-communication-call ratio =
    computation_time / communication-call time

Communication-call fraction =
    communication-call time /
    (forward_time + preparation_time + computation_time + reverse_time)
```

A ratio with a zero denominator is undefined.

Keep preparation separate from kernel computation. Retain per-rank data
because a rank with shorter computation may spend longer waiting inside
communication calls.

Do not sum separate phase maxima from different ranks and describe that
sum as an observed application time.

Report variability across independent executions. Fifty applications
within one execution do not replace independent runs.

## Planned solver experiment

The solver experiment will follow the actual linear attenuating solver's
RHS and RK sequence, including local operators, boundary contributions,
vector updates and ghost exchanges.

Its communication volume must be derived from that sequence. Independent
operator measurements cannot simply be added together when the solver
shares exchanges between contributions.

See `PLAN.md` for the step-by-step checklist.

## Interpretation limits

- This is currently an operator-level experiment.
- Single-node measurements do not measure inter-node network performance.
- Docker on macOS introduces virtual-machine and host scheduling effects.
- Binding to virtual CPUs does not guarantee dedicated physical cores.
- Partition-count consistency does not verify numerical correctness.
- Timing imbalance can occur even with similar cell and DoF counts.
- These results do not directly measure communication costs in the
  historical CSD3 scaling experiments.
