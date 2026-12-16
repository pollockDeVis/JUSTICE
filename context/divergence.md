# Divergence

Where the AI broke a rule or a check missed something, what we did, and what
now prevents a repeat. Add an entry each time; the change to the rules or
the tests matters more than the story. Once the prevention is a check or a
test, shorten the entry to one line. Budget: 150 lines.

Each entry: **date: what happened.** *Rule:* the rule that was broken.
*Fix:* what was done (with the commit). *Now:* what prevents a repeat.

- **2026-12-16: AI attribution lines in commit messages**; fixed by rewriting
  the unpushed commits; now blocked by the `no-ai-attribution` commit-message
  hook (`5fdbe58`).
- **2026-12-16: a time estimate not based on a measurement.** The agent
  estimated far too long for making RL optional and tied it to the NU
  bit-exact check, which it does not touch. *Rule:* give a time or memory
  figure only from a measurement. *Fix:* corrected in the conversation.
  *Now:* the rule is in `AGENTS.md`, *Working with the user*.
- **2026-12-16: the full test suite in one process ran out of memory** (7 GB)
  in the cloud workspace. *Rule:* check free memory before a heavy run.
  *Fix:* one test file per process. *Now:* `AGENTS.md` gives the memory per
  test and the rule.
- **2026-12-16: the first run of the whitespace hooks changed 22 legacy
  files**; reverted; now the hooks cover the core model, tests, docs and
  config only (`files: &tidy` in `.pre-commit-config.yaml`).
