# Subagent turn facts

The subagent turn-facts stage reads the assistant text of a finished subagent run and extracts typed facts and procedures from it. It is a pilot. It is off by default. No shadow run measured its yield, so this page makes no claim that it improves recall.

This page is for operators. The setting table and the command flags are also in the [memory service README](../memory/README.md#subagent-turn-facts).

## Contents

- [What the stage does](#what-the-stage-does)
- [The four settings](#the-four-settings)
- [The gates](#the-gates)
- [Modes and arms](#modes-and-arms)
- [Hidden rows](#hidden-rows)
- [The run ledger](#the-run-ledger)
- [What a run costs](#what-a-run-costs)
- [Limits on the text](#limits-on-the-text)
- [Roll out in steps](#roll-out-in-steps)
- [Roll back](#roll-back)
- [Backfill old runs](#backfill-old-runs)
- [Known gaps](#known-gaps)

## What the stage does

The agent-report worker writes one report for each finished subagent run. The stage starts after the worker commits that report row. It then reads the assistant turns of the same run.

The stage works in these steps:

1. It cuts the turns into windows and sends one request for each window to the digest summarizer.
2. It parses each reply with the digest parser. It drops claims that fail the quality gate. The gate is on unless an admin turns off `memoryFactQualityGateEnabled`. It also drops claims that a grammar tag in the transcript text delimited, because a forged tag can fake a claim.
3. It checks each claim against the rows that the user already has. The stage folds a claim that repeats a stored row. A claim that repeats a fact of another session becomes a [restatement](../memory/README.md#a-restated-fact). If an erase removes a stored row that a claim repeats or corrects during the run, the run stores no facts, because it allows one paid attempt.
4. It writes the new claims as `semantic` rows (facts) and `procedural` rows (procedures).

Nothing in the stage can fail, retry or remove the report. The stage logs a failure and the report stays.

The stage reads raw assistant text. A summary of the run is not the source. The text can hold detail that a summary leaves out.

## The four settings

All four settings are admin settings in the memory service. They have no environment key. A master admin changes them with `PUT /v1/admin/settings` and a body of the form `{"updates": {...}}`. The service refuses a bad value with HTTP 422. A change takes effect on the next run. The service needs no restart.

| Setting | Default | Allowed values |
|---------|---------|----------------|
| `memorySubagentTurnFactsMode` | `off` | `off`, `shadow`, `on` |
| `memorySubagentTurnFactsUserIds` | `[]` | A list of at most 100 unique user ids. Each id has at most 200 characters, is not blank and has no space at either end |
| `memorySubagentTurnFactsSpendSharePct` | `20` | An integer from 0 to 40 |
| `memorySubagentTurnFactsOnSharePct` | `100` | An integer from 0 to 100 |

A stored value that is not valid reads as the default. A stored user list with one invalid entry reads as an empty list. An empty list means nobody.

The audit event of a change to the user list records the number of entries and no user id.

## The gates

The stage checks these gates in this order, before it sends any request. A gate that fails ends the run.

1. The mode is not `off`.
2. The run has a project.
3. No source turn has the origin class `untrusted`.
4. The user is in `memorySubagentTurnFactsUserIds`.
5. The enrollment consent of the project still holds, and the worker gates still hold.
6. The spend share is not 0.

The user list never replaces the consent. A user needs both.

The stage only starts for a run that has a committed report row. The report step needs these conditions:

- Authentication is on.
- The setting `memoryAgentReportedEnabled` is on.
- The session capture policy is on.
- The first entry of the digest summarizer chain of the user is a supported candidate.

A candidate needs all of these:

- The key source is `inbound-key`.
- The model name has the fixed prefix that the code checks.
- The key resolves through the instance gateway as provider `anthropic`.
- The model has a known positive input price and output price.

This page does not describe the summarizer setup. Public setup steps are not decided yet.

The stage rechecks the consent and the summarizer of the user before each paid request and before the write. It checks it once more inside the write transaction. If the consent no longer holds, the transaction rolls back. Nothing stays, and that includes the ledger row.

## Modes and arms

Each run belongs to one arm. The mode and the share setting decide the arm.

| Mode | Arm of the run | What the run writes |
|------|----------------|---------------------|
| `off` | none | Nothing. The stage does no work |
| `shadow` | `shadow` | Hidden rows only |
| `on` | `on` | Live rows |
| `on` | `holdout` | Hidden rows only |

In mode `on` the stage computes a number from 0 to 99 for each report. It is the SHA-256 hash of the report id, read as an integer, modulo 100. A run with a number below `memorySubagentTurnFactsOnSharePct` is in the `on` arm. Every other run is in the `holdout` arm. The same report id always gives the same arm.

At the default of 100, every run is in the `on` arm and there is no holdout. At 50, about half of the runs write live rows and the other half write hidden rows. At 0, every run is in the `holdout` arm.

A `shadow` run and a `holdout` run both plan the same dedup as a live run. They write the rows that the plan would insert as hidden rows. This lets you compare what the stage would add against what it already knows.

## Hidden rows

A hidden row is a typed row that no reader shows. It has these marks:

- `originClass` is `agent` and `sessionKind` is `subagent`.
- `isLatest` is false and `supersededBy` is empty.
- `tier` is `semantic` or `procedural`.
- It has no concept rows.
- `sourceIds` holds the report id.

Recall reads only rows with `isLatest` true, so it never offers a hidden row. The export, the stats counts and the injection signal worker also skip rows with this mark.

Hidden rows exist so you can read what the stage would write before any recall can use it. The stage has no step that turns a hidden row into a live row. To get live rows for an old run, mine the run again in mode `on`. See [Backfill old runs](#backfill-old-runs).

The mark can also match a live row that a retirement closed with no recorded successor. The purge command leaves every row of a report alone when that report has a run row in the `on` arm.

## The run ledger

The table `subagent_turn_fact_run` holds one row for each processed run and each mode. The row has these columns:

- `userId`, `reportId`, `mode` and `arm`.
- `status`: `ok`, `no_items` or `skipped`.
- Counts: `inputChars`, `windows`, `truncatedWindows`, `items`, `rejects`, `folded`, `newRows` and `wouldSupersede`. The stage always writes 0 in `truncatedWindows`. `folded` counts each claim that repeats a stored row, also one that becomes a restatement. `newRows` does not count restatements.
- `model`, `promptHash` and `costUsd`.
- `createdAt`.

The row holds no text, no project and no session id. The pair `(reportId, mode)` is unique.

The row is also the done marker. A run with a row for its report and mode is never mined again in that mode. The mode is part of the key. A run that has a `shadow` row has no `on` row, so mode `on` can mine it again.

A run that fails before it has a claim writes no ledger row. A run with no usable assistant text writes a row with the status `skipped`. A run that the stage refused for budget or consent also has no ledger row. Only the backfill can mine it later.

The cost column holds the reservation of the run, not a measured cost. The next section explains the reservation.

To compare arms, read the ledger. The query below returns counts and no text:

```sql
SELECT "userId", arm, count(*) AS runs, sum(items) AS items, sum(rejects) AS rejects,
       sum(folded) AS folded, sum("newRows") AS new_rows,
       sum("wouldSupersede") AS would_supersede, sum("costUsd") AS cost_usd
FROM subagent_turn_fact_run
GROUP BY "userId", arm
ORDER BY "userId", arm;
```

## What a run costs

A run sends at most 6 requests. Each request covers one window. A window closes at the turn that reaches 60 turns or 100,000 characters, and it keeps that turn. A window holds at most 165,535 characters. Each request is one try with no retry.

The stage reserves the price of every planned window before the first request goes out. This is one claim on the attempt fence for the whole run. The price of a window is the larger of two values:

- 0.005 USD.
- The input price plus the output price. The input price counts the prompt bytes plus 1,024, with each byte priced as one token. The output price counts 16,384 tokens.

The claim must fit two limits on the same day:

- The daily digest spend cap of the user, `dailyDigestSpendCapUsd`.
- The share of that cap that the stage may use, `memorySubagentTurnFactsSpendSharePct`.

The day is the UTC day. The cap is one counter for each user and day, and the digest work of the user shares it. At the defaults the cap is 100 USD and the share is 20 percent. The stage can then reserve 20 USD for each user and day. If the claim does not fit, the fence refuses it and the run does nothing. A run is never partly reserved.

The fence charges the reservation. It does not meter the real token use. As a result, the daily cap counts the reservation of each run.

The share covers only the window requests. It does not cover the embedder or the dedup adjudicator. The stage calls both before it opens the write transaction. A `shadow` or `holdout` run still pays the adjudicator, because it plans the same dedup as a live run.

The fence allows one try for each run. The stage never repeats a failed run. If a window fails, the run stops. The stage still writes the claims from earlier windows. If no earlier window gave a claim, the run writes nothing and leaves no ledger row.

## Limits on the text

The stage bounds the work for each run:

- A turn keeps its first 65,536 characters.
- The stage drops a turn that has more than 50 opening grammar tags.
- A window closes at the turn that reaches 60 turns, 100,000 characters or 200 opening grammar tags, and it keeps that turn.
- A window also closes before a turn that would push its tags times its characters over 20 million.
- A run keeps at most 60 claims.
- A run starts no new window after 240 seconds, and one request stops after 120 seconds.
- The stage refuses a reply of more than 70,000 characters or with more than 1,000 `<` characters. It does this before the parser runs.

The stage removes secrets from the turn text before it builds a prompt. It runs the scrub before it
cuts a long turn. The claims pass the same scrub. See
[Secrets in stored memories](how-it-works.md#secrets-in-stored-memories).

## Roll out in steps

Do not go to mode `on` first. Read the hidden rows before any live row exists.

1. Set `dailyDigestSpendCapUsd` and `memorySubagentTurnFactsSpendSharePct` to values that you accept. A run spends real money.
2. Check that the report conditions in [The gates](#the-gates) hold and that the project of the user has the enrollment consent.
3. Put the user id in `memorySubagentTurnFactsUserIds`. Do this before you set the mode.
4. Set `memorySubagentTurnFactsMode` to `shadow`.
5. Let the user work for a while. Then run the ledger query from [The run ledger](#the-run-ledger).
6. Read the hidden rows. The query below shows the text of the rows, so treat its output as private data. Look for debris, repeated claims and text that reads like an instruction.

   ```sql
   SELECT id, "userId", tier, content
   FROM session_memory
   WHERE "originClass" = 'agent' AND "sessionKind" = 'subagent'
     AND "isLatest" = false AND "supersededBy" IS NULL
     AND tier IN ('semantic', 'procedural')
   ORDER BY id DESC
   LIMIT 50;
   ```

7. If the rows are good, set the mode to `on` and set `memorySubagentTurnFactsOnSharePct` below 100. Runs in the holdout arm keep writing hidden rows, so you can compare the two arms.
8. Raise the share only when the comparison supports it.

The stage does not measure if live rows improve recall. The ledger holds counts and cost. The numbers that tell you to move on or to stop are not decided yet.

In mode `on` the stage writes rows that a later recall can show. The extractor reads raw assistant text. That text can repeat text that an attacker placed in a web page or a tool result. The stage applies the quality gate, which is on unless an admin turns off `memoryFactQualityGateEnabled`, and the secret scrub. It has no screen for injected instructions. Mode `on` also writes the procedural tier.

## Roll back

Warning: the purge deletes rows. Run the dry run first and read the plan.

The purge command deletes the hidden rows of the `shadow` and `holdout` arms, then their ledger rows. It never deletes a live row.

1. Set `memorySubagentTurnFactsMode` to `off`. This stops new runs from writing rows during the purge. A run that started before the change can still write. Run the dry run after the worker is idle, and use its hash.
2. Run the dry run. It changes nothing:

   ```bash
   python -m memtrunk_memory subagent-turn-facts purge [--user-id U ...]
   ```

3. Read the plan. For each user it lists `hidden_rows` and `ledger_rows`. The plan ends with a line that holds `purge_hash=`. Without `--user-id`, the plan covers every user that has a hidden run row. The plan prints user ids and counts, never row text. The hash covers the counts of each user, not the row ids.
4. Run the purge with the hash:

   ```bash
   python -m memtrunk_memory subagent-turn-facts purge [--user-id U ...] --approve HASH
   ```

5. Check the last output line: `purged hidden_rows=N ledger_rows=M`.

If the hash differs from the hash of the live plan, the command prints an error and changes nothing. It exits with code 2. Run the dry run again.

The purge deletes the hidden rows in batches of 500, then the ledger rows. If the purge stops half way, run it again to finish. A report that has a run row in the `on` arm keeps all its rows, even hidden ones from an earlier `shadow` run. The purge works when the mode is `off`.

Setting the mode to `off` stops the stage. It does not remove the live rows that mode `on` already wrote. The purge command does not remove them. A command for live rows is not decided yet.

## Backfill old runs

A run that the worker reported before the stage existed, or while the mode was `off`, has no ledger row. The worker does not call the stage again for it. The backfill command mines these runs.

Warning: the backfill spends real money on each run. Set the spend cap and the mode before you run it.

1. Set `dailyDigestSpendCapUsd` and `memorySubagentTurnFactsSpendSharePct`. The same fence limits apply to the backfill.
2. Set `memorySubagentTurnFactsMode` to `shadow` or `on`. With mode `off`, the plan is empty and the apply fails.
3. Put the user ids in `memorySubagentTurnFactsUserIds`. The backfill covers only these users. The option `--user-id` narrows the plan to users who are also on the list.
4. Run the dry run. It is the default. It makes no model call and writes nothing:

   ```bash
   python -m memtrunk_memory subagent-turn-facts backfill [--user-id U ...] [--max-runs N]
   ```

5. Read the plan. For each user it prints the reports and the reports that already have a ledger row for the current mode. It also prints the runs to mine, the skip reasons and an estimate in USD. The last lines hold the totals and `backfill_hash=`.
6. Run the apply with the hash:

   ```bash
   python -m memtrunk_memory subagent-turn-facts backfill [--user-id U ...] [--max-runs N] --approve HASH
   ```

The plan skips a run for one of these reasons:

- No project.
- Closed gates.
- No consent.
- No summarizer candidate.
- No daily cap.
- No source turn left.
- An untrusted source.

The estimate is a plan figure. It is not the charge.

It is 0.0048 USD for each run until the user has 20 paid ledger rows for the mode. This start value is below the 0.005 USD floor of one window. A run reserves at least 0.005 USD for each window, so expect a higher charge.

After 20 paid rows the estimate is the average `costUsd` of those rows. That average is a past reservation, not a limit. The plan shows `basis=pilot` or `basis=ledger`. The value `spent_estimate_usd` is the estimate added up for each mined run. It is not a measured spend.

The apply behaves like this:

- It mines the planned runs one at a time, behind one rate limiter of 5 requests each minute.
- The stage runs its own gates, its fence and its ledger row for each run. A run that already has a ledger row is not mined twice.
- It stops a user when the stage reports `over_budget`, `no_spend_share` or `not_allowed`.
- It stops all work after 3 failed runs in a row, and when the stage reports that it is off.
- The last output line is `mined=N failed=N skipped=N spent_estimate_usd=X`.
- If the hash differs from the hash of the live plan, it exits with code 2 and calls no model.

`--max-runs` limits the plan, so the estimate and the hash describe the runs that the approval mines.

The apply calls the summarizer through the instance gateway at `MEMORY_GATEWAY_URL`. If you leave it unset, the command uses the loopback address of its own port. Set `MEMORY_GATEWAY_URL` in the environment of the command when the service runs on another host or port. A failed call still charges its reservation to the daily cap. Ctrl-C stops the run.

A failed run has no ledger row, so a later dry run counts it as eligible again. The fence settles a failed run as one used try. A later apply counts the run as skipped, because the fence reports `already_settled`. The apply does not repeat it.

The command loads the settings once when it starts. A settings change takes effect on the next run of the command, not during a run.

## Known gaps

- No shadow run measured the yield, the duplicate share or the quality of the rows. The numbers that decide a move to mode `on` are not decided yet.
- The stage has no screen for injected instructions in the text that it reads.
- The cost figures are reservations. The system has no metering of real token use for these requests.
- The purge command does not delete live rows.
