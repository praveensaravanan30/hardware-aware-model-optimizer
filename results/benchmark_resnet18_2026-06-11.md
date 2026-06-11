| model    | mode                 | hardware   |   latency_ms (median) |   latency_ms (p95) |   throughput_fps (b=1) |   throughput_fps (b=8) |   size_mb |   sparsity_% | speedup vs fp32   |
|:---------|:---------------------|:-----------|----------------------:|-------------------:|-----------------------:|-----------------------:|----------:|-------------:|:------------------|
| resnet18 | fp32+prune30         | mps        |                  7.77 |               8.28 |                  127.3 |                  152   |     44.67 |           30 | 1.00x             |
| resnet18 | int8_dynamic+prune30 | mps        |                  7.79 |               8.4  |                  128.3 |                  154.7 |     43.2  |           30 | 1.00x             |
