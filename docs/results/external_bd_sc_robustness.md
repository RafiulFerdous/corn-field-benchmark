# BD-SC robustness views (post-hoc)

> The pre-specified cross-country result is `full_set`. Every other row is
> post-hoc and exists because the archive contains 1,311 files at exactly
> 200x200 px, which contradicts its description of high-resolution field images.

| View | n | Known | Acc full | Acc restricted | Macro-F1 | AUROC | Unknown rej. @95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_set | 2942 | 2663 | 10.97% | 24.60% | 24.57% | 0.659 | 11.1% |
| high_res_only | 1632 | 1353 | 10.13% | 30.01% | 47.35% | 0.643 | 8.6% |
| small_200px_only | 1310 | 1310 | 11.83% | 19.01% | 21.76% | n/a | n/a |

Macro-F1 is computed over the known classes present in each view 
(high-resolution has no common-rust images, so it covers GLS and healthy only).

Per-class restricted recall:

| View | GLS | Rust | Healthy |
|---|---:|---:|---:|
| full_set | 24.3% | 97.7% | 16.0% |
| high_res_only | 22.8% | n/a | 90.3% |
| small_200px_only | 30.6% | 97.7% | 4.0% |

Cluster-weighted (post-hoc, each pHash cluster total weight 1):

| View | Acc full | Acc restricted | AUROC |
|---|---:|---:|---:|
| full_set | 17.31% | 30.72% | 0.671 |
| high_res_only | 17.44% | 35.69% | 0.651 |
| small_200px_only | 17.19% | 26.02% | n/a |
