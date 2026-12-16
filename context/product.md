# Product

Who JUSTICE is for, what it must do, and what it deliberately does not do.
Change it when the scope changes, and log the change in `decisions.md`.
Filled in with the user on 2026-12-16, while building the prompt for Fable's
review (`dev-notes/fable/PROMPT.md`); Fable's plan will sharpen it.

## Purpose

An open-source integrated assessment modelling framework for exploring how
modelling assumptions shape climate policies and their distributive justice
outcomes. v2 is built for efficiency, modularity and ease of use.

## Users

- Researchers in the HIPPO Lab and beyond, writing papers on distributive
  justice in climate policy (NU, MOMA, MOMARL, npj), on laptops and on the
  HPC.
- Students, on CPUs.
- People who run simple simulations and optimizations through a GUI.
- DMDU analysts, through the EMA workbench connector.

## Must do

- Every modelling assumption is a module that can be swapped; modules from
  other work (RICE50x and other projects) can be added.
- An optimization suite in one place: MOEAs on CPU and on GPU, MM-Borg as an
  optional backend, and a single-objective optimizer for comparison with
  traditional IAMs.
- JUSTICE's own FaIR, with species that can move from exogenous to
  endogenous (CO2 now, land use and methane later).
- A GUI for simple simulation and optimization runs.
- Each paper stays reproducible from its tagged release.

## Out of scope

- The EMA workbench and Platypus as core dependencies.
- Changes to the NU paper's code path and results (tag `v1.1.0`).

## Constraints

- Speed and memory: runs on laptops and student machines (CPU) and on
  DelftBlue (SLURM, MPI; GPU later). The full ensemble has 1001 climate
  members, the optimizations use 50.
- Data access, security and licences: MM-Borg needs a licence; the RICE50x
  data comes from the RICE50x project.
