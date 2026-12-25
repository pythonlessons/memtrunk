# Completion report: the recall switch holds for the linked keys of a project

**Issues:** https://github.com/pythonlessons/memtrunk/issues/149 and https://github.com/pythonlessons/memtrunk/issues/150
**Plan:** the plan file with the same name
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/169

## Result

- A recall switch that is off under one key of a repository holds for its linked keys and their subfolders. A nearer setting wins. A linked key that is on turns nothing on.
- Recall, `memory_recall`, an evidence hop, live sessions and `memory_status` follow the rule for the project of the request. In a shared project, the links of each member count for that member.
- The overview of the waiting work splits the turns as the worker does. It counts a turn with no project under the project that the worker gives it.
- The scope resolves the linked keys once. The work grows with the links plus the settings, not with their product. The Deep memory gate of the digest worker uses the same step. The gate of an agent report still uses the older form of the rule.

## Evidence

- A property test compares the resolved sets with the rule on random links, settings and projects, for both defaults. The review compared 6,000 more random cases of the final code with its own form of the rule. No recall switch went from off to on.
- The review compared the Deep memory answers of the old and the final code. They differ only for a path that starts with `/git:`, where the final code follows the rule.
- Tests on SQLite run each recall scenario with `AUTH_ENABLED` on and off. PostgreSQL runs a part of them, also both ways. One scenario adds and removes a link after a scope loads.
- The cost test counts steps for 100 and 400 links.
- Each guard has a mutant that makes a test fail.
- Test gate: targeted, full suite left to the pipeline of the pull request.

## Limits

- A saved block of a running session can go out when the next request belongs to another project, to no project or to a directory with its own setting on. Issue 181 covers it.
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
