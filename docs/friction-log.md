# Friction log

Process friction that cost time or work it should not have. One entry per incident: what happened, what it cost, the evidence and the workaround.

## 2026-12-19: planned description dropped from the scaffold task

- **What happened:** the adversarial plan for `tsk_01a28efc-3b57` wrote criteria 23 and 24 against fixture schemas and capture assertions "in the description", but applying the plan kept the lead's original description, so those details never reached the builder (the known behaviour in kb-06514).
- **Cost:** a builder round-trip to the lead before work could start, and the builder had to define the schemas itself.
- **Evidence:** builder message on the task; task spec v4 description lacks the schemas its criteria cite.
- **Workaround:** the lead told the builder to define the schemas and assert the observed call sequence, and recorded that as meeting criteria 23 and 24 in a task comment.
