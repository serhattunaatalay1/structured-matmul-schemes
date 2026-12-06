# Structured Matrix Multiplication Schemes (Exact $\mathbb{Z}$, $\mathbb{Z}[1/2]$, $\mathbb{Q}$)

Curated collection of **16 non-trivial, independently verified exact bilinear schemes** for structured and small rectangular matrix multiplication tensors, discovered via modular flip-graph search and Hensel/rational lifting.

Every scheme in `schemes/` is verified over exact rational arithmetic (`fractions.Fraction`) with **0 mismatches** across all tensor entries. Trivial column-by-column or block-dominated schemes are intentionally excluded.

## Verified Schemes

| Tensor | Description | Naive | Rank | Ring | Reference / Notes |
|---|---|---:|---:|---|---|
| `ss_3x3x3` | Symmetric $\times$ Symmetric ($3\times 3$) | 27 | **14** | $\mathbb{Z}[1/2]$ | Beats `sg_3` (18) & `gg_3` (23) |
| `ss_4x4x4` | Symmetric $\times$ Symmetric ($4\times 4$) | 64 | **31** | $\mathbb{Z}[1/2]$ | Beats block (48) & `gg_4` (49) |
| `ss_5x5x5` | Symmetric $\times$ Symmetric ($5\times 5$) | 125 | **61** | $\mathbb{Z}[1/2]$ | Also pure $\mathbb{Z}$ rank **69** included |
| `gt_4x4x4` / `ug_4x4x4` | General $\times$ Triangular ($4\times 4$) | 40 | **34** | $\mathbb{Z}$ | Matches Nov 2025 SOTA (*arXiv:2511.10786*) |
| `gt_5x5x5` / `ug_5x5x5` | General $\times$ Triangular ($5\times 5$) | 75 | **65** | $\mathbb{Z}$ | Beats `4+1` (69) & `3+2` (68) blocking |
| `gt_4x3x4` | General ($4\times 3$) $\times$ Triangular ($3\times 4$) | 30 | **27** | $\mathbb{Z}$ | Beats `3+1` blocking (28) |
| `uu_4x4x4` | Upper $\times$ Upper Triangular ($4\times 4$) | 20 | **19** | $\mathbb{Z}$ | Beats naive (20) |
| `uu_5x5x5` | Upper $\times$ Upper Triangular ($5\times 5$) | 35 | **33** | $\mathbb{Z}$ | Beats block (34) |
| `uu_6x6x6` | Upper $\times$ Upper Triangular ($6\times 6$) | 56 | **51** | $\mathbb{Z}$ | Pure $\mathbb{Z}$ |
| `skew_g_3x3x3` | Skew-Sym $\times$ General ($3\times 3$) | 18 | **14** | $\mathbb{Q}$ | Matches Nov 2025 SOTA (beats AlphaTensor 15) |
| `gg_3x3x4` | General $3\times 3\times 4$ | 36 | **29** | $\mathbb{Q}$ | Matches known SOTA (29) |
| `gg_2x4x4` | General $2\times 4\times 4$ | 32 | **26** | $\mathbb{Z}$ | Matches known SOTA (26) |
| `gg_4x4x4` | General $4\times 4\times 4$ | 64 | **49** | $\mathbb{Z}$ | Non-Strassen $\mathbb{Z}$ scheme (2 flip-graph edges) |

## Verification

Requires only standard Python 3 (zero third-party packages):

```bash
python3 verify_all.py
```

## License

MIT. See [LICENSE](LICENSE).
