# Report for ecrc/hicma-x#22 and QingleiCao/hicma-x#8 (energy readout and `--energy_budget`)

This branch holds only the technical report of the two pull requests. It has no code and is not meant to be merged.

- `energy_budget_report.pdf` (29 pages): the energy-budget study of HiCMA-X. Section 6 is the report of the two
  pull requests: the design of the readout and of the planner, the readout against an external 20 ms sampler, the
  planner on an H100 (runs 1 and 2; run 3: FP8 with E8 fitted to completed runs; run 4: the fallback for a budget
  that no tolerance fits), the commits measured (the table at the start of Section 6), and the limits. The other
  sections are the study the work builds on.

Revision 2026-12-12 (#8 rebased onto #7's branch, with #22 merged into it; checked in job 76921).
Heads: e6ad3b9 (#22) and 288cd28 (#8). Baseline: ecrc/main 9eaf773. The commits measured are those before
the rebase, on branch qinglei/runtime-budget-pre-restack of the fork (old head 70dcefc).
The previous revision (29 pages, #8 at 70dcefc) is the parent commit of this one.
