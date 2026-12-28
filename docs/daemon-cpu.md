# Daemon CPU: what made it cheaper, and what is left

Between 0.50.9 and 0.51.0 (December 2026) the daemon came to do the same
recorded work with about 6.5 times less CPU. This page records the
measurements, the changes behind them, and the ideas that were tried or
planned and not finished.

## Result

The recorded work is a busy half hour of session writes (441 generated files,
1,072 appends) and a quiet 15 minutes, replayed against each build. The unit is
a fixed amount of CPU work, because CPU-seconds on a shared machine varied by
up to 70% for one build.

| Recorded work | 0.50.9 | 0.50.12 | 0.50.13 |
|---|---|---|---|
| Busy half hour, median of 3 | 38,310 | 13,440 | 5,932 |
| Quiet 15 minutes, one run | 2,750 | 960 | 417 |

Two of the three 0.50.13 runs had a calmer machine than the older builds had.
Its run on a busy machine alone gives 6.0 times.

On one live Mac with a 48 GB index:

| Version | Time watched | CPU-seconds a minute | Resident memory at the end |
|---|---|---|---|
| 0.50.12 | 13 hours | 8.4 | not compared |
| 0.50.13 | a full day | 3.1 | 5.5 GiB |
| 0.51.0 | a full day | 3.5 | 5.6 GiB |

The live periods had different work, so they do not compare the versions
exactly.

95% of new lines can be searched within 1.1 seconds on the recorded work, before 4 to 5.

The price is slower searches while many sessions write: typically 0.1 to 0.2
seconds on the small index, before about 0.01, and 1.0 to 1.3 seconds on a
45 GB index with 25 writers, before 0.3 to 0.5. Lines nobody asks for are saved
after 5 to 10 seconds, before 1.

## What did it

- Sessions being written are saved together every few seconds, or at once when
  somebody reads ([#543](https://github.com/0xsend/recall/pull/543)).
- The daemon does not walk all folders when nothing changed
  ([#543](https://github.com/0xsend/recall/pull/543),
  [#559](https://github.com/0xsend/recall/pull/559)).
- The database size check does not close the database
  ([#547](https://github.com/0xsend/recall/pull/547)).

## Database memory limit

The default limit is 2 GB. On the 48 GB index, default and vector searches
failed with out of memory at that limit, first seen 41 minutes after a restart.
Keyword search kept working. A 4 GB limit fixed it. On a copy of a 17.9 GB index
the default held for 90 minutes of writes and 601 searches. Where between those
sizes it stops being enough is not known.

A host with a large index sets, in `config.toml`:

```toml
[duckdb]
memory_limit = "4GB"
memory_limit_exceeds_floor = true
```

## Tried or planned, not finished

- **Several sessions in one transaction.** The most promising. One prototype run
  used 19.3 CPU-seconds against 23.4 and wrote 55% less to disk. It changes
  REQ-DAEMON-004.
- **Save all due sessions in one turn**
  ([#555](https://github.com/0xsend/recall/pull/555), closed, branch kept).
  5 to 14% less CPU with 25 writers, nothing on the recorded work. One run left
  one of 2,499 lines unsaved, cause unknown: that needs an explanation first.
- **Keyword search at a tenth of the CPU**
  ([#520](https://github.com/0xsend/recall/pull/520), closed, branch kept). Its
  memory over a full day on a large index is not known.
- **A new storage layout, and a separate search file.** Neither plan passed
  review, and neither was built.
- **Compacting an old, large index once.** On the 48 GB index, 95% of the stored
  rows of `source_files` were dead, left by older versions. What compacting
  would save was not measured.

## Known limits

- `lag_seconds` in `recall live --json` is the file's time minus the stored
  copy's. After a pause it shows minutes for a line written a moment ago.
- With session folders set up inside one another and one of them locked, the
  daemon still walks everything again.
- `recall live` can miss its note when a line lands just after the save (1 of
  111 looks). The row itself shows it.
- `recall live --session` prints no note when that session is behind, and the
  command a note names leaves out `--json`.
- With many sessions writing, a page of `recall live` can hold other sessions a
  moment later.
- A Codex file of 27 to 29 MB outgrew the size limit of its saved resume point.
  From the code, such a file is probably read from the start at each save. The
  cost was not measured.

## Measuring again

The benchmark is in [#525](https://github.com/0xsend/recall/pull/525) (closed,
branch kept). Compare fixed work units, not CPU-seconds.
