# Friction log

Process friction that cost time or work it should not have. One entry per incident: what happened, what it cost, the evidence and the workaround.

## 2026-12-19: planned description dropped from the scaffold task

- **What happened:** the adversarial plan for `tsk_01a28efc-3b57` wrote criteria 23 and 24 against fixture schemas and capture assertions "in the description", but applying the plan kept the lead's original description, so those details never reached the builder (the known behaviour in kb-06514).
- **Cost:** a builder round-trip to the lead before work could start, and the builder had to define the schemas itself.
- **Evidence:** builder message on the task; task spec v4 description lacks the schemas its criteria cite.
- **Workaround:** the lead told the builder to define the schemas and assert the observed call sequence, and recorded that as meeting criteria 23 and 24 in a task comment.

## 2026-12-19: both step 2 and 3 plans failed with "Missing metal"

- **What happened:** once `.vortac/builder.toml` required the Metal toolchain, the planning runs on the project's default `claude_code/opus` engine found no host: mbp16 (which has Metal) doesn't advertise claude_code, and mbp14 (which does) has no Metal Toolchain. Both runs failed with `plan_failed: no host available for planning: Missing metal`.
- **Cost:** two failed planning runs and a re-plan of both tasks.
- **Evidence:** `grn_01a28f2c-7474` and `grn_01a28f2c-7699`.
- **Workaround:** switched the project's planning, build and review engines to codex, which mbp16 advertises, and re-ran both plans.
