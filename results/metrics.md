| system | slice | n | Hit@1 | Hit@10 | Hit@30 | MRR@10 |
|---|---|---|---|---|---|---|
| bm25 | overall | 135 | 0.911 | 0.993 | 0.993 | 0.946 |
| bm25 | same_cpc | 134 | 0.910 | 0.993 | 0.993 | 0.945 |
| bm25 | bm25_miss | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| dense-base | overall | 135 | 0.719 | 0.933 | 0.956 | 0.793 |
| dense-base | same_cpc | 134 | 0.731 | 0.933 | 0.955 | 0.800 |
| dense-base | bm25_miss | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| hybrid-base | overall | 135 | 0.859 | 0.970 | 0.993 | 0.898 |
| hybrid-base | same_cpc | 134 | 0.866 | 0.970 | 0.993 | 0.901 |
| hybrid-base | bm25_miss | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| dense-ft | overall | 135 | 0.896 | 0.978 | 0.985 | 0.933 |
| dense-ft | same_cpc | 134 | 0.895 | 0.978 | 0.985 | 0.933 |
| dense-ft | bm25_miss | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| hybrid-ft | overall | 135 | 0.918 | 0.985 | 0.993 | 0.948 |
| hybrid-ft | same_cpc | 134 | 0.918 | 0.985 | 0.993 | 0.947 |
| hybrid-ft | bm25_miss | 1 | 0.000 | 0.000 | 0.000 | 0.000 |

| system | baseline | slice | n | ΔMRR@10 | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|---|
| dense-ft | dense-base | overall | 135 | +0.140 | [+0.089, +0.192] | 33 / 3 / 99 |
| dense-ft | dense-base | same_cpc | 134 | +0.132 | [+0.082, +0.185] | 29 / 5 / 100 |
| hybrid-ft | hybrid-base | overall | 135 | +0.050 | [+0.018, +0.087] | 12 / 4 / 119 |
| hybrid-ft | hybrid-base | same_cpc | 134 | +0.046 | [+0.013, +0.083] | 11 / 4 / 119 |
