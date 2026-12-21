# 2026-12-21: CPU and host memory

The CPU and memory values in `compose.yaml` and `hardware.memory.host_bytes` come from the measurement of
`deepseek-v4-1-flash-1214-cyber` (its `journal/2026-12-21-cpu-and-host-memory.md`): the two composes differ
only in comments, same image, arguments and environment, and the two checkpoints have the same architecture
and size.

| Value | Set |
|---|---|
| `reservations.cpus` | 5 (median under load 4.3) |
| `limits.cpus` | 8 (highest 5.0, times 1.5) |
| `reservations.memory` | 26G (peak 25.3 GiB) |
| `limits.memory` | 32G (peak times 1.25) |
| `hardware.memory.host_bytes` | 32 GiB, the sum of the limits |
