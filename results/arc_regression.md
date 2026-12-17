# Arc-length regression

## layers 9-12 pooled

159,616 observatioons

| Term | Coefficient | SE | 95% CI | p |
| --- | --- | --- | --- | --- |
| Intercept (b0) | -0.488 | 0.310 |[-1.096, +0.121] | 0.116 |
| Arc length (b1) | +0.018 | 0.067 |[-0.113, +0.150] | 0.783 |
| SST-2 vs MNLI (b2) | +2.245 | 0.284 |[+1.689, +2.801] | 0.000 |
| Arc length x SST-2 (b3) | -0.107 | 0.073 |[-0.249, +0.036] | 0.144 |

| Slope | Estimate | SE | 95% CI | p |
| --- | --- | --- | --- | --- |
| MNLI slope (b1) | +0.018 | 0.067 | [-0.113, +0.150] | 0.783 |
| SST-2 slope (b1 + b3) | -0.088 | 0.066 | [-0.217, +0.041] | 0.182 |

## layers 9-12 pooled, arcs up to 12 only

156,656 observatioons

| Term | Coefficient | SE | 95% CI | p |
| --- | --- | --- | --- | --- |
| Intercept (b0) | -0.788 | 0.349 |[-1.472, -0.103] | 0.024 |
| Arc length (b1) | +0.176 | 0.111 |[-0.043, +0.394] | 0.115 |
| SST-2 vs MNLI (b2) | +2.534 | 0.324 |[+1.898, +3.169] | 0.000 |
| Arc length x SST-2 (b3) | -0.234 | 0.114 |[-0.457, -0.010] | 0.040 |

| Slope | Estimate | SE | 95% CI | p |
| --- | --- | --- | --- | --- |
| MNLI slope (b1) | +0.176 | 0.111 | [-0.043, +0.394] | 0.115 |
| SST-2 slope (b1 + b3) | -0.058 | 0.109 | [-0.272, +0.157] | 0.599 |
