# Agreed-pixel go/no-go on the CDnet2014 validation videos

Rule fixed before the result was seen: a label-free subset *S* of agreed pixels is retained only if a perfect decision on *S*
gains at least **0.03** in per-frame F **and** at least **5 %** of *S* is foreground (10 validation videos, 150 frames each,
working resolution). Produced with `code/diag_cdnet.py` (arbiters of the companion paper) and `code/diag_cdnet_v2.py`
(single pre-agreed re-run with the Detic + memory arbiter).

| Subset | Gain, DL arbiter | FG share, DL | Gain, PSP arbiter | FG share, PSP | Gain, Detic + memory | FG share, Detic + memory |
|---|---|---|---|---|---|---|
| C1 CPB almost fired | +0.026 | 0.9 % | +0.027 | 1.0 % | +0.005 | 0.2 % |
| C2 guidance almost fired | +0.004 | 3.6 % | +0.004 | 3.5 % | +0.012 | 4.0 % |
| C3 within 3 px of a detection | +0.080 | 2.7 % | +0.084 | 2.6 % | +0.026 | 0.7 % |
| C3w within 5 px | +0.088 | 1.9 % | +0.093 | 1.8 % | +0.028 | 0.5 % |
| C4 holes of the arbiter mask | +0.016 | 60.9 % | +0.013 | 55.0 % | +0.004 | 24.5 % |
| C5 union C1–C4 | +0.083 | 1.9 % | +0.088 | 1.8 % | +0.028 | 0.5 % |
| ABG all agreed background | +0.095 | 0.3 % | +0.101 | 0.3 % | +0.033 | 0.1 % |
| C6 low-confidence agreed foreground | +0.004 | 30.8 % fg | +0.012 | 38.1 % fg | +0.001 | 74.0 % fg |
| AFG all agreed foreground | +0.016 | 93.9 % fg | +0.018 | 94.7 % fg | +0.012 | 97.8 % fg |

Verdict: **no subset passes**, with either the companion arbiters or the Detic + memory arbiter; the extension is closed.

| Reference (same frames) | Companion arbiter (DL) | Detic + memory |
|---|---|---|
| Arbiter, per-frame F (working size) | 0.831 | 0.919 |
| Gap to the disputed-pixel oracle | +0.067 | +0.036 |
| Agreed misses (% of true foreground) | 10.5 % | 2.8 % |
| Agreed false alarms (% of arbiter output) | 4.8 % | 1.9 % |

The target-side files in this folder (`summary_*.txt`, `CROSS_TABLE.txt`) are analysis only; they were computed after the
CDnet decision and were not used for any choice.
