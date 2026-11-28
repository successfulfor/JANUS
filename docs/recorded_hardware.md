# Host hardware (observed 2026-11-20)

- CPU: Intel Xeon Silver 4114 @ 2.20 GHz, x86_64.
- 2 sockets, 10 physical cores per socket, 2 threads per core, 40 logical CPUs.
- Host RAM reported by free: 125 GiB total; 113 GiB available at inspection. Swap: 15 GiB total, 291 MiB used.
- Measurement worker: Linux CPU 0, one Torch/OpenMP/MKL/OpenBLAS thread.
- Linux kernel: 5.15.0-139-generic. Python and package versions: protocol.json.
- CPU affinity is not CPU isolation. No control of frequency scaling or other host workloads is claimed. OS page cache is warm/uncontrolled; no cache eviction performed.
