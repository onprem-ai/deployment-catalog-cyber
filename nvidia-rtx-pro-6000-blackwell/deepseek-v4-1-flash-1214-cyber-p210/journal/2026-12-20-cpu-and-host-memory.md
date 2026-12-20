# 2026-12-20 CPU and host memory

Container `inference` (the only one), from the control plane's metrics store.

**Load:** measured on the twin profile `deepseek-v4-1-flash-1017-prune210-coder` in
onprem-ai/deployment-catalog (2× RTX PRO 6000, 7 hours of agentic coding client load,
2026-12-16 00:12-07:35 UTC). Its compose file is this one except for the served name, the
expert set (coder instead of cyber, 210 experts each) and this profile's read-only
abliteration overlay: same engine, flags and 8 GiB Engram cache (`DSV41_CACHE_GIB`).

**Start-up:** measured on this profile, 2026-12-20.

| Window (UTC) | Profile | Cores, median | Cores, highest | Throttled | Host memory, peak | Limit hits | OOM kills |
|---|---|---|---|---|---|---|---|
| start-up 2026-12-20 15:33-15:45 | `deepseek-v4-1-flash-1214-cyber-p210` | 1.59 | 2.53 | 0 % | 8.98 GiB | counted, see below | 0 |
| client load 2026-12-16 00:12-07:35 | coder twin | 2.05 | 3.09 | 0 % | 13.98 GiB | no series | no series |

Memory limit hits: about 4,000 per replica at a 32G limit with at most 9 GiB used and 0 OOM
kills; the page cache of the weight reads counts against the limit and is reclaimed. The
coder twin's node did not report these counters.

Values by the table "From the measurement to the profile" of the platform guide "Measuring
CPU and host memory":

| Value | Set | Rule |
|---|---|---|
| `reservations.cpus` | 3 | median under load 2.05, rounded up |
| `limits.cpus` | 5 | highest under load 3.09 × 1.5 = 4.6, rounded up |
| `reservations.memory` | 14G | peak 13.98 GiB (higher than the start-up's 8.98), rounded up |
| `limits.memory` | 18G | 13.98 × 1.25 = 17.5, rounded up; 4.0 GiB above the peak |
| `hardware.memory.host_bytes` | 18 GiB | the sum of the memory limits |
