# Postmortem: Nightly ETL failure, 2024-05-03

**Incident:** INC-2041
**Severity:** HIGH
**Component:** DB
**Status:** FIXED

## Summary

The nightly ETL job failed for three consecutive nights with connection pool
exhaustion. Root cause was a deploy that reduced the connection pool size from
200 to 20 as part of an unrelated configuration cleanup.

## Timeline

- **2024-04-30 14:20** - Deploy #4821 ships. Among other changes it removes
  what was believed to be a dead `DB_POOL_SIZE=200` override, falling back to
  the framework default of 20.
- **2024-05-01 03:00** - Nightly ETL begins. Pool saturates within four
  minutes.
- **2024-05-01 03:04** - First `Connection pool exhausted: 20/20 active`.
- **2024-05-01 03:31** - Job fails after exhausting retries.
- **2024-05-03 09:15** - Correlation with deploy #4821 identified.
- **2024-05-03 09:40** - Override restored. Job succeeds that night.

## Root cause

The `DB_POOL_SIZE` override was set two years earlier and undocumented.
Nothing referenced it in code, so a cleanup pass removed it as dead
configuration. Daytime traffic sits comfortably within 20 connections, so the
change appeared safe for three days until the nightly batch ran.

## Why it took three days

The daytime workload was unaffected, so the deploy looked healthy by every
dashboard the team watched. The failure only appeared in a job that runs once
per night, and the first two nights were attributed to a flaky downstream
dependency.

## Resolution

Restored `DB_POOL_SIZE=200` and added a comment recording why it exists.

## Lessons

1. Configuration that is only exercised by a periodic job will not be
   validated by a daytime deploy. Deploys that change resource limits should
   be held until after the next batch window, or validated against batch load.
2. Undocumented configuration is indistinguishable from dead configuration.
   The comment is the fix that prevents recurrence.
3. Three nights of identical failures were treated as three separate
   incidents. Correlating recurring failures to recent deploys is the first
   check, not the last.
