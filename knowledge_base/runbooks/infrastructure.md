# AWS and Infrastructure Runbook

## S3 throttling (SlowDown / 503)

### Symptoms

- `S3 SlowDown` or `503 Service Unavailable` on PUT or GET
- `Please reduce your request rate`
- Errors cluster on a single prefix rather than spreading across the bucket

### Cause

S3 scales request capacity per *prefix*. A job writing thousands of objects
under one prefix - commonly a date partition like `2024-06-12/` - saturates
that prefix while the rest of the bucket is idle.

### Resolution

- Short term: the AWS SDK retries `SlowDown` with exponential backoff by
  default. Confirm retries are enabled and the backoff is not capped too low.
- Long term: distribute writes across prefixes. Putting a hash prefix *before*
  the date (`a7/2024-06-12/`) rather than after spreads load across
  partitions.

### What not to do

Do not raise concurrency to "push through" throttling. It increases the error
rate and can extend the throttling window.

## Lambda timeout

### Symptoms

`Task timed out after N seconds`; duration metric pinned at the configured
timeout.

### Common causes

1. A downstream dependency slowed down - the Lambda is the victim, not the cause
2. Cold start plus genuine work exceeding the limit
3. An unbounded loop over a dataset that grew

### Resolution

Check the downstream dependency's latency first. Raising the timeout without
finding the cause converts a fast failure into a slow one and increases cost.

## IAM AccessDenied

### Symptoms

`AccessDenied`, `User: arn:aws:sts::... is not authorized to perform: ...`

### Common causes

- A policy change removed a permission
- A role was assumed that differs from the one tested against
- A resource policy (bucket policy, KMS key policy) denies despite the
  identity policy allowing

### Resolution

The error message names the exact action and resource - read it carefully
rather than guessing. Use the IAM policy simulator against the *actual*
principal from the error, not the one you expect to be in use.

## Network: connection refused

### Symptoms

`ECONNREFUSED`, `Connection refused`

### Meaning

The host was reachable and actively rejected the connection. This is different
from a timeout: something answered. Usually the target process is down, or
listening on a different port or interface.

### Resolution

1. Confirm the target service is running
2. Confirm the port and bind address - a service bound to `127.0.0.1` is
   unreachable from another container even on the same host
3. Check security groups and network policy

Distinguish from `ETIMEDOUT`, which indicates a routing or firewall problem
rather than a dead process.

## Disk full

### Symptoms

`ENOSPC`, `No space left on device`, write failures across unrelated subsystems.

### Common causes

- Log rotation stopped or is misconfigured
- A core dump filled the volume
- Temporary files not cleaned up after a failed job

### Resolution

Free space first to restore service, then find what consumed it. `du -sh *`
from the mount root, descending into the largest directory, locates it quickly.
Set an alert at 80% so this is never discovered through a write failure.
