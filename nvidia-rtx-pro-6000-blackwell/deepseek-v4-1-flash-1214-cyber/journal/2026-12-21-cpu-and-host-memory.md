# 2026-12-21: CPU and host memory

Measured by the platform guide "Measuring CPU and host memory". The values set from it in `compose.yaml`:
reservations 5 CPUs and 26G, limits 8 CPUs and 32G; `hardware.memory.host_bytes` 32 GiB, the sum of the
container limits (one container).

## Setup

A rented machine with four RTX PRO 6000 Blackwell Server Edition and 256 CPUs. The engine ran this profile's
image, arguments and environment (`--mem-fraction-static 0.85`, `--context-length 131072`) as a plain
container, not as a platform replica, so there is no metrics store; the container's own cgroup (v1) counters
were read every 5 seconds, as the guide allows. The refusal direction was applied at load time from the
direction file this profile's overlay was made from (same lambda, byte-identical to the overlay's tensors),
in place of reading the overlay file. The benchmark agents ran on another machine.

- Cores: the rate of `cpuacct.usage` over 30 s.
- Used host memory: `memory.usage_in_bytes` less the reclaimable page cache (`total_cache` less
  `total_shmem`), as the guide's `memory_used_bytes`; shared memory counted.
- The container's own limits were far above the engine's use: a CPU quota of 122.9 cores and 684 GiB.
- Driver-mapped host memory: the engine log names none.

## Windows

| Window | Samples | Cores, median | Cores, highest | Throttled | Host memory, peak | Limit hits | OOM kills |
|---|---|---|---|---|---|---|---|
| start-up, 2026-12-21 03:34 to 03:43 UTC | 119 | 4.2 | 5.0 | 0.3 % | 25.3 GiB | 0 | 0 |
| load: security agent benchmarks, 4 agents, 03:44 to 04:34 UTC | 602 | 4.3 | 4.4 | 0 % | 25.1 GiB | 0 | 0 |

The same engine with the unabliterated weights and the base profile's settings measured the same over six
hours of agent load (median 4.3, highest 4.4 cores, peak 25.3 GiB; `deepseek-v4-1-flash-1214-sglang-disk-engram`
in onprem-ai/deployment-catalog, `journal/2026-12-20-cpu-and-host-memory.md`).

## Values, by the guide's rules

- `reservations.cpus`: the median under load, 4.3, rounded up: 5.
- `limits.cpus`: the highest, 5.0 (start-up), times 1.5, rounded up: 8.
- `reservations.memory`: the peak, 25.3 GiB, rounded up: 26G.
- `limits.memory`: the peak times 1.25 (31.6 GiB), rounded up, at least 2 GiB above the peak: 32G.
- `hardware.memory.host_bytes`: the sum of the limits: 32 GiB (34359738368).
