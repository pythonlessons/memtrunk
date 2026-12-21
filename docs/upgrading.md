# Upgrade notes

This page lists the changes that need action when you upgrade.

- **`memtrunk db upgrade` is one-way for SQLite.** This release stores vectors as float32 bytes.
  The command converts the JSON vectors of an existing SQLite file.
  - An older version cannot read the converted file, so copy the file first.
  - Stop the memory service while the command runs. Run `memtrunk service stop` too, because the
    warm service keeps the database open.
  - The command has no `--data-dir` option. Run it as
    `MEMTRUNK_CONFIG_DIR=~/.memtrunk memtrunk db upgrade`.
  - A file that you do not convert keeps working. The scan stays as slow as before for each
    unconverted row.
- **The data directory changed.** Hooks now write to `~/.memtrunk`. Memory that older hooks wrote
  to `./data` is not read after a new install. The install prints one line about it with two
  remedies.
  - Run `hooks install --data-dir <project>/data` to keep using that directory.
  - Or copy `memtrunk.db` into `~/.memtrunk`, when no `memtrunk.db` exists there yet.
  - Stop every memtrunk process before you copy.
  - Copy `memtrunk.db-wal` and `memtrunk.db-shm` with it.
- **The local engine picks its own embedding provider.** An explicit `MEMORY_EMBEDDING_PROVIDER`
  wins. Else a set `MEMORY_EMBEDDER_URL` means `remote`. Else the engine uses `local` when
  `fastembed` is installed, and `none` when it is not. The settings class still defaults to
  `remote`, and the HTTP service never applies this rule.
- **The QA benchmark reads with reader prompt v3 by default.** This changes the benchmark only. The
  product header and every product setting stay as they were. A new `qa_bench` run reads with v3,
  so its score for the same corpus differs from an older run. Pass `--reader-prompt v2` to repeat a
  run that read with v2. A resume of an old run directory with no option stops with the option to
  pass.
- **The hooks start a warm service.** After the first `recall` or `capture-turn` hook call, a
  background process keeps the model in memory (about 550 to 590 MB) and exits after 30 minutes
  without a hook call. Set `MEMORY_LOCAL_SERVICE_IDLE_MINUTES=0` to restore the behaviour of the
  earlier release. The `memtrunk` command is now a thin launcher that imports the full command
  line only when a call needs it. See [The warm service](how-it-works.md#the-warm-service).
- **Local consolidation is new.** With `MEMORY_SUMMARIZER_API_KEY`, the local engine writes LLM
  digests only, and only for a project directory. Without it, memory keeps raw turns and writes no digest. The full rule is in
  [memory/README.md](../memory/README.md).
- **The LoCoMo preset `d2v3` is now `d2v3-llm`.** The old name has no alias. A run with
  `--preset d2v3` fails.
  - Pass `--preset d2v3-llm` instead.
  - Use `d2v3-raw` for a run with no LLM call in the write path.
  - `benchmarks/locomo/run.sh` uses `d2v3-llm` when you pass no preset.
- **The benchmark package `benchmarks` is now `memtrunk_benchmarks`.** The wheel no longer ships a
  top-level package named `benchmarks`, and the old name has no alias.
  - Change each `python -m benchmarks.<module>` call to `python -m memtrunk_benchmarks.<module>`.
    For example, run `python -m memtrunk_benchmarks.locomo_bench`.
  - Change each `import benchmarks` in your own code to `import memtrunk_benchmarks`.
