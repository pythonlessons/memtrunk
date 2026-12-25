# Completion report: a recall for the rows of the caller alone

**Issues:** https://github.com/pythonlessons/memtrunk/issues/156 and https://github.com/pythonlessons/memtrunk/issues/202
**Plan:** the plan file with the same name
**Pull request:** https://github.com/pythonlessons/memtrunk/pull/211

## Result

- `POST /v1/recall` takes `own_rows_only`, and the tool `memory_recall` takes the argument `own_rows_only`. The recall then reads only rows of the caller.
- The reply holds `own_rows_only: true`, and the tool result holds `ownRowsOnly: true`. A client sees from this field that the service knows the option.
- A saved block with rows of other members is not sent for such a request.
- `POST /v1/recall` refuses a field that it does not know, with status 422. The answer names at most 10 fields and holds no value.

## Evidence

- A recall with the option equals the same recall outside a pool: the reply, the block ids and the order. The review found the same for the tool with `k`, `max_chars` and `tiers`.
- The CI ran all test files on SQLite and PostgreSQL. The new cases run in both.
- Each guard has a mutant that makes a test fail. The review removed 13 guards of its own choice, and a test failed each time.
- The review sent 100,000 unknown fields and a field name of 1 MB. The answers had 153 and 125 bytes.
- Test gate: targeted, full suite left to the pipeline of the pull request.

## Limits

- A service without the option ignores the field, and it can answer with rows of other members. A client must check the reply.
- The next request of the session can send a saved block that a pooled recall built, when it holds own rows only. Its order then comes from that recall.
- The hop route has no such option. A hop follows the recall whose context it gets.
- `memory_recall` still ignores an argument that it does not know.

Revision cycles: 0
Reflection rows written: 0

## Follow-ups

None.
