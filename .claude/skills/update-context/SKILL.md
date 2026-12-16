---
name: update-context
description: 'Bring the shared context/ files up to date at the end of a task: the active work, decisions, known issues, roadmap, the code map, legacy differences and divergences, each within its size budget. Use when finishing a change, before a commit, or when asked to update the context, the todo list, the decisions or the known issues.'
---

# Update the context

The `context/` folder is the shared state of the work: a colleague, or their
AI, starts from it. Bring it up to date once per finished part of the work,
in the commit of that part. Every session reads these files, so they stay
short: git keeps what leaves them.

## When to use

- Before the commit that finishes a part of the work (`AGENTS.md`, *Start
  and finish every task*).
- When the user decides something, finds an issue, or asks to note
  something for later.

## Procedure

1. **`active.md`**: tick what is done and move it to *Recently done* (keep
   five; git keeps the rest); add the next steps the task opened; set
   *Last updated*. *Now* holds only what is really in progress.
2. **`decisions.md`**: add each decision of the task under its topic,
   newest first: the date, what, why, and "(user)" when the user decided.
   Keep it short and link to the docs page that holds the method and its
   numbers. When a decision replaces another, replace the old entry with
   one line naming what replaced it; git keeps the old text. A scope
   statement made in passing ("NU stays as it is") is a decision too.
3. **`known_issues.md`**: add what was found broken or missing, one line
   with a link to the write-up; remove what was fixed.
4. **`roadmap.md`**: add planned or proposed work; when an idea is dropped,
   say why in one line, so it is not proposed again without its cost.
5. **`map.md`**: when a component's job, command, inputs, outputs or status
   changed, update its line.
6. **`legacy.md`**: add each new deliberate difference from `v1.1.0`, new
   facts about the legacy code, and legacy statements found wrong.
7. **`divergence.md`**: when a rule was broken or a check missed something,
   add what happened, the rule, the fix, and what now prevents a repeat.
   Once the prevention is a check or a test, shorten the entry to one line.
8. **`features/<name>.md`**: while a feature is being built, its brief
   holds only what is still open: the parts left to build, the open
   questions and how it is checked. When it is done, move what lasts into
   its docs page and delete the brief.
9. **`product.md`**: only when the scope changes, with a `decisions.md`
   entry.
10. **Check the budgets** below (`wc -l AGENTS.md context/*.md
    context/features/*.md`); when a file is over, move resolved and
    superseded entries out (git keeps them) or move detail to the docs page
    it belongs to.
11. **Check** that numbers carry a date and a source (a commit, a run, a
    docs page), that a claim of what a change would do was measured or says
    it was not, that the links resolve, and that no secret is written down.
    A figure for what the code gives comes from a run of that code, not
    from a formula worked out by hand. Then stage the context files with
    the change.

## Size budgets

| File | Budget |
| --- | --- |
| `AGENTS.md` | 200 lines |
| `active.md` | 120 lines |
| `decisions.md` | 400 lines |
| `known_issues.md` | 100 lines |
| `roadmap.md` | 150 lines |
| `map.md` | 150 lines |
| `divergence.md` | 150 lines |
| a feature brief | 100 lines |

## Rules

- One line per item, in plain words.
- Write each fact once: a method and its numbers on its docs page, a short
  decision entry that links there, and in a brief only what is still open.
- Link to the docs page or the commit instead of copying long text.
- Notes outside the repository (the paper notes, private scratch) are never
  the only place for a decision or an open issue.
