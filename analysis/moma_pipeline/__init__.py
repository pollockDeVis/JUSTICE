"""
The MOMA rerun pipeline: one command per stage, each a thin call to the existing
functions, writing into one run folder per game.

    python -m analysis.moma_pipeline <stage> --run <run folder> ...

A game file (analysis/games/<game>.json) is a MOMA config with the keys of
analysis/momadps_config.json plus a "game" block. The pipeline never edits it: the
first stage copies it to <run>/config.json, and the epsilons stage adds the
epsilons from the pilot to that copy. Every later stage reads <run>/config.json.

Each stage writes into its own folder and creates a DONE marker there as its last
action; a stage that finds its marker returns at once with exit code 0, and a stage
that starts without it first empties its folder. Exit codes: 0 done or skipped, 3
NEEDS_DECISION, anything else failed. Under mpirun every rank runs the command and
only rank 0 writes files. The stages, the run folder and the rules are described in
docs/moma_options.md, section "The rerun pipeline".
"""
