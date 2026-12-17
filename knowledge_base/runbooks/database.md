# Database Runbook

Operational guidance for database-related failures in the data platform.

## Connection pool exhaustion

### Symptoms

- Log lines matching `Connection pool exhausted: N/N active`
- `HikariPool-1 - Connection is not available, request timed out after 30000ms`
- Latency climbs across all endpoints simultaneously rather than one route
- Application threads blocked in `getConnection()`

### Common causes

1. **A deploy lowered `max_connections` or pool size.** The most frequent
   cause by a wide margin. Check the last three deploys to the service and to
   the database configuration before investigating anything else.
2. **Connection leak.** Code paths that acquire a connection and fail to
   release it on an exception. Pool usage climbs monotonically and never
   recovers until restart - the shape of the graph distinguishes this from
   load.
3. **Genuine load increase.** Pool usage rises and falls with traffic. Look
   for a correlated increase in request rate.
4. **Long-running transactions holding connections.** A batch job or an
   un-committed transaction pins connections for minutes.

### Resolution

- If caused by a deploy: roll back the configuration change. Do not raise the
  pool size to compensate for a regression - that masks the cause and moves
  the bottleneck to the database server.
- If a leak: find the acquiring code path and wrap it in a context manager or
  try-with-resources. `SHOW PROCESSLIST` identifies the query holding the
  connections.
- If genuine load: raise pool size *and* verify the database server's
  `max_connections` can accommodate the new total across all clients. Raising
  the client pool beyond the server limit converts one failure into another.

### Prevention

Alert on pool utilisation above 80% sustained for five minutes, not on
exhaustion. By the time the pool is exhausted, requests are already failing.

## ORA-01555: snapshot too old

### Symptoms

`ORA-01555: snapshot too old: rollback segment number N with name "..." too small`

### Cause

A long-running query needs a read-consistent view of data that has since been
overwritten in the undo tablespace. Almost always a long analytical query
running concurrently with heavy DML on the same tables.

### Resolution

- Short term: re-run the query during a quieter window.
- Medium term: increase `UNDO_RETENTION` and verify the undo tablespace is
  large enough to honour it.
- Long term: move long-running analytical reads to a read replica.

## Slow query degradation

### Symptoms

Gradual latency increase with no deploy correlation; the slow query log grows.

### Common causes

- A table crossed a size threshold where an index stopped being selective
- Statistics went stale after a bulk load
- An index was dropped or not created on a new column used in a WHERE clause

### Resolution

Run `EXPLAIN` on the slow query. Look for full table scans on tables that used
to be index-scanned. Refresh statistics with `ANALYZE TABLE` after bulk loads.

## Deadlocks

### Symptoms

`Deadlock found when trying to get lock; try restarting transaction`

### Cause

Two transactions acquiring the same locks in opposite order.

### Resolution

Deadlocks are expected at some rate under concurrency and the application
should retry. Investigate when the rate changes: a step change usually follows
a deploy that altered the order of writes within a transaction. `SHOW ENGINE
INNODB STATUS` reports the most recent deadlock with both transactions' lock
sets.
