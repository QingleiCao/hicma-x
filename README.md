# Report for ecrc/hicma-x#22 and QingleiCao/hicma-x#8 (energy readout and `--energy_budget`)

This branch holds only the technical report of the two pull requests. It has no code and is not meant to be merged.

- `energy_budget_report.pdf` (34 pages): the energy-budget study of HiCMA-X. Section 6 is the report of the two
  pull requests: the design of the readout and of the planner, the readout against an external 20 ms sampler, the
  planner on an H100 (runs 1 and 2; run 3: FP8 with E8 fitted to completed runs; run 4: the fallback for a budget
  that no tolerance fits; run 5: E32 and E16 fitted to mixed runs at N = 61440, tested on plans it was not
  fitted to), the same fit at N = 40960 and 71680 on the H100 and at N = 49152 on a V100 (runs 6 and 7, with the
  error of the uniform-run calibration split into GPU energy, CPU-package energy and time), the commits measured
  (the table at the start of Section 6), and the limits. The other sections are the study the work builds on.

Revision 2026-12-14: the readout of #22 is off by default (head 99de438; `--energy` or `HICMA_ENERGY=1` turn
it on), checked on methane (CPU, 2 ranks: the three energy CTests and potrf_dense_fp64_np2, and nine combinations
of the switches); Section 6 also gives two limits of the NVML counter measured on an A100 (3 ms per read, inside
the timed region; an update every 100 ms). No run of the planner was repeated: 99de438 changes only the default.
Heads: 99de438 (#22) and e05418b (#8, which still merges #22 at e6ad3b9). Baseline: ecrc/main 9eaf773.
Runs 1 to 4 measured the commits before the rebase, on branch qinglei/runtime-budget-pre-restack of the fork (old
head 70dcefc); run 5 measured 288cd28; runs 6 and 7 ran at f37403f with the library built at 288cd28.
The previous revision (33 pages, 2026-12-13, #22 at e6ad3b9) is the parent commit of this one.
