# Completion report: the recall switch holds for the linked keys of a project

**Issues:** https://github.com/pythonlessons/memtrunk/issues/149 and https://github.com/pythonlessons/memtrunk/issues/150
**Plan:** the plan file with the same name
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/169

## Result

- A recall switch that is off under one key of a repository holds for its linked keys and their subfolders. A nearer setting wins. A linked key that is on turns nothing on.
- Recall, `memory_recall`, an evidence hop, live sessions and `memory_status` follow the rule for the project of the request. In a shared project, the links of each member count for that member.
- The overview of the waiting work splits the turns as the worker does. It counts a turn with no project under the project that the worker gives it.
- The scope resolves the linked keys once. The work grows with the links plus the settings, not with their product. The Deep memory gate uses the same step.

## Evidence

- A property test compares the resolved sets with the rule on random links, settings and projects, for both defaults. The review compared 60,000 more random cases with its own form of the rule. No project went from off to on.
- The review compared the Deep memory answers of the old and the new code in 660,000 cases. All were equal.
- Tests on SQLite and PostgreSQL run each scenario with `AUTH_ENABLED` on and off. One scenario adds and removes a link after a scope was loaded.
- The cost test counts steps for 100 and 400 links.
- Each guard has a mutant that makes a test fail.
- Test gate: targeted, full suite left to the pipeline of the pull request.

## Limits

- A saved block of a running session can go out when the next request belongs to another project. Issue 181 covers it.
- `memory_entities` and `memory_graph` check only the project that the call names. Issue 182 covers it.
- A hop uses the switches that its recall read.
- The enrichment of new turns reads each project key alone.
- Nobody measured the time of the new step on a quiet host.

Revision cycles: 1
Reflection rows written: 1

## Follow-ups

| Finding | Result |
|---|---|
| A saved block does not read a later recall switch | https://github.com/pythonlessons/memtrunk/issues/181 |
| `memory_entities` and `memory_graph` do not filter by the switches | https://github.com/pythonlessons/memtrunk/issues/182 |
| A direct write reads the switch of the exact key only | https://github.com/pythonlessons/memtrunk/issues/183 |
| The row filter reads each key of the scope for each project | not filed: low value |
