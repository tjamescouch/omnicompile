# two-phase-execution

separates fast synchronous `owl/` specification updates by the lead agent from asynchronous implementation and verification convergence by delegated sub-agents.

## flow

1. **phase 1 — synchronous specification commit (lead agent)**: in interactive dialogue with the author, the lead agent updates `owl/product.md`, `components/`, `behaviors/`, or `constraints.md` synchronously—adding new declarative requirements, sharpening tolerances, or removing `[not-implemented: ...]` tags from items ready to build—without touching implementation source files.
2. the lead agent validates `owl/` link integrity, zero orphan `.md` files, and tag reasons, then commits the `owl/` update as the authoritative contract.
3. **phase 2 — asynchronous implementation convergence (sub-agents)**: background sub-agents (or scheduled standing-patrol workers in [standing-defect-patrol](../components/standing-defect-patrol.md)) read the updated `owl/` graph in isolated branches or worktrees and asynchronously bring code, `.sel` programs, shaders, RTL, and referee tests into full conformance across the stages of [pipeline-stages](../components/pipeline-stages.md).
4. each sub-agent runs the repository's CI, differential fuzzers, and planted-bug falsifiers, opening or merging its implementation pull request only when every untagged `owl/` requirement holds and re-applying the spec produces zero diff.

## failure modes

- a sub-agent begins modifying implementation code before the lead agent's synchronous `owl/` specification update is written: prohibited; specification updates strictly precede implementation tasks.
- a sub-agent encounters an `[unclear: question]` tag in the assigned `owl/` slice: sub-agent halts that slice and returns the question to the lead agent rather than guessing.
- a sub-agent weakens or edits an untagged `owl/` requirement to match failing code: rejected; the `owl/` specification wins unless the lead agent and author explicitly revise `owl/` in a new synchronous phase-1 turn.
- two asynchronous sub-agents target the same repository checkout or branch simultaneously: prevented by the branch/PR pre-flight check in [standing-defect-patrol](../components/standing-defect-patrol.md).
