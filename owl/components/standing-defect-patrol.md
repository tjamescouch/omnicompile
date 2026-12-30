# standing-defect-patrol

adaptive standing order that audits omnicompiled repositories for CI regressions, oracle drift, and tagged `owl/` gaps and routes work to model tiers matched to structural risk.

## state

- ecosystem defect queue: failing GitHub Actions checks, open PR regressions, `[partial: ...]` and `[not-implemented: ...]` items across `owl/`, and differential oracle mismatches [partial: `tools/audit.py` builds one when a person or agent runs it; nothing stores it, and an oracle mismatch shows only as the failed check it causes]
- active workspace ownership table preventing concurrent agents from editing the same repository checkout or branch [not-implemented: no table exists; branches and pull requests show only pushed work, not another agent's local checkout]

## capabilities

- scan CI check rollups, `owl/` gap tags, and differential test suites (`suite.json`, `RDKit`, `ngspice`, `MuJoCo`, `QuantLib`, `iverilog`) continuously when capacity is available; a scan older than `7` days is stale [partial: `tools/audit.py` dates each scan of check results and tags, but runs only when started and does not run the test suites itself; the `7` days is a proposed figure]
- route core compiler, symbolic-AD, solver KKT/VJP, and formal-verification work (`sel`, `sel2metal`, `sel2rtl`, `hf2sel`) to high-reasoning tiers (`Gemini Carbon (High)`), while routing leaf workbench UI, ARIA/CSS, docs, and isolated preset polish to fast tiers (`Gemini Hydrogen` / `Gemini Neon`)
- verify open PRs, branch state, and recent commit timestamps before modifying any repository so parallel agents never collide on a shared worktree or branch
- track cross-cutting compiler spine backlog items until closed upstream (such as extending `sel2metal --target wgsl --plan` to lower `Scan` recurrences and selection optimizer loops natively so downstream WebGPU instruments need zero custom JS time-loop wrappers) [not-implemented: `--plan` refuses by name any target that holds a recurrence or has unknowns to solve for]

## invariants

- a scan only reads: it changes no repository, uses no credential, and lists whatever it could not read as unread, never as clean
- never modify a repository actively claimed by another concurrent agent without explicit user reassignment
- never merge a pull request while any CI job or differential referee is failing [partial: a rule for agents only; no repository's branch rules require a passing check]
