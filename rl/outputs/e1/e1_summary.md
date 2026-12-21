# E1: so sánh với các MOEA, nhiều seed

## S/N10  (15 instance, seed 42,43,44,45,46)

| Phương pháp | HV TB ± std (giữa các seed) | Hạng |
|---|---|---|
| PPOPS (đề xuất) | 0.9032 ± 0.0001 | 1 |
| NSGA-III | 0.9020 ± 0.0001 | 2 |
| MODE | 0.9012 ± 0.0001 | 3 |
| MOEA/D | 0.8991 ± 0.0003 | 4 |
| NSGA-II | 0.8977 ± 0.0001 | 5 |
| PFG-MOEA | 0.8977 ± 0.0001 | 6 |
| MOPSO | 0.8973 ± 0.0005 | 7 |

**Theo phân bố** (HV trung bình)

| Phương pháp | C | R | RC |
|---|---|---|---|
| PPOPS (đề xuất) | 0.9084 | 0.9010 | 0.9002 |
| NSGA-III | 0.9070 | 0.8998 | 0.8993 |
| MODE | 0.9065 | 0.8981 | 0.8988 |
| MOEA/D | 0.9050 | 0.8951 | 0.8971 |
| NSGA-II | 0.9026 | 0.8936 | 0.8970 |
| PFG-MOEA | 0.9026 | 0.8935 | 0.8969 |
| MOPSO | 0.9035 | 0.8929 | 0.8954 |

**Đề xuất so với từng MOEA** (cặp theo instance, Wilcoxon hai phía, Holm trong nhóm)

| MOEA | thắng/thua/hòa | ΔHV TB | p | p (Holm) | |
|---|---|---|---|---|---|
| NSGA-II | 15/0/0 | +0.0055 | 6.1e-05 | 0.000366 | có ý nghĩa |
| NSGA-III | 14/1/0 | +0.0012 | 0.000305 | 0.000366 | có ý nghĩa |
| MOEA/D | 15/0/0 | +0.0041 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MODE | 15/0/0 | +0.0021 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOPSO | 15/0/0 | +0.0059 | 6.1e-05 | 0.000366 | có ý nghĩa |
| PFG-MOEA | 15/0/0 | +0.0055 | 6.1e-05 | 0.000366 | có ý nghĩa |

## S/N20  (15 instance, seed 42,43,44,45,46)

| Phương pháp | HV TB ± std (giữa các seed) | Hạng |
|---|---|---|
| PPOPS (đề xuất) | 0.8407 ± 0.0000 | 1 |
| NSGA-III | 0.8382 ± 0.0002 | 2 |
| PFG-MOEA | 0.8355 ± 0.0002 | 3 |
| NSGA-II | 0.8355 ± 0.0001 | 4 |
| MODE | 0.8352 ± 0.0002 | 5 |
| MOEA/D | 0.8251 ± 0.0014 | 6 |
| MOPSO | 0.8241 ± 0.0003 | 7 |

**Theo phân bố** (HV trung bình)

| Phương pháp | C | R | RC |
|---|---|---|---|
| PPOPS (đề xuất) | 0.8614 | 0.8316 | 0.8291 |
| NSGA-III | 0.8577 | 0.8295 | 0.8275 |
| PFG-MOEA | 0.8550 | 0.8268 | 0.8247 |
| NSGA-II | 0.8551 | 0.8267 | 0.8247 |
| MODE | 0.8548 | 0.8263 | 0.8244 |
| MOEA/D | 0.8457 | 0.8159 | 0.8137 |
| MOPSO | 0.8460 | 0.8149 | 0.8113 |

**Đề xuất so với từng MOEA** (cặp theo instance, Wilcoxon hai phía, Holm trong nhóm)

| MOEA | thắng/thua/hòa | ΔHV TB | p | p (Holm) | |
|---|---|---|---|---|---|
| NSGA-II | 15/0/0 | +0.0052 | 6.1e-05 | 0.000366 | có ý nghĩa |
| NSGA-III | 15/0/0 | +0.0024 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOEA/D | 15/0/0 | +0.0156 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MODE | 15/0/0 | +0.0055 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOPSO | 15/0/0 | +0.0166 | 6.1e-05 | 0.000366 | có ý nghĩa |
| PFG-MOEA | 15/0/0 | +0.0052 | 6.1e-05 | 0.000366 | có ý nghĩa |

## S/N30  (15 instance, seed 42,43,44,45,46)

| Phương pháp | HV TB ± std (giữa các seed) | Hạng |
|---|---|---|
| PPOPS (đề xuất) | 0.7918 ± 0.0001 | 1 |
| NSGA-III | 0.7875 ± 0.0003 | 2 |
| PFG-MOEA | 0.7869 ± 0.0003 | 3 |
| NSGA-II | 0.7852 ± 0.0005 | 4 |
| MODE | 0.7784 ± 0.0003 | 5 |
| MOEA/D | 0.7678 ± 0.0022 | 6 |
| MOPSO | 0.7618 ± 0.0017 | 7 |

**Theo phân bố** (HV trung bình)

| Phương pháp | C | R | RC |
|---|---|---|---|
| PPOPS (đề xuất) | 0.8236 | 0.7677 | 0.7840 |
| NSGA-III | 0.8196 | 0.7623 | 0.7805 |
| PFG-MOEA | 0.8195 | 0.7615 | 0.7796 |
| NSGA-II | 0.8184 | 0.7592 | 0.7781 |
| MODE | 0.8126 | 0.7511 | 0.7714 |
| MOEA/D | 0.8040 | 0.7380 | 0.7615 |
| MOPSO | 0.7997 | 0.7328 | 0.7530 |

**Đề xuất so với từng MOEA** (cặp theo instance, Wilcoxon hai phía, Holm trong nhóm)

| MOEA | thắng/thua/hòa | ΔHV TB | p | p (Holm) | |
|---|---|---|---|---|---|
| NSGA-II | 15/0/0 | +0.0065 | 6.1e-05 | 0.000366 | có ý nghĩa |
| NSGA-III | 15/0/0 | +0.0043 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOEA/D | 15/0/0 | +0.0239 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MODE | 15/0/0 | +0.0134 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOPSO | 15/0/0 | +0.0299 | 6.1e-05 | 0.000366 | có ý nghĩa |
| PFG-MOEA | 15/0/0 | +0.0049 | 6.1e-05 | 0.000366 | có ý nghĩa |

## L/N100  (15 instance, seed 42,43,44,45,46)

| Phương pháp | HV TB ± std (giữa các seed) | Hạng |
|---|---|---|
| PPOPS (đề xuất) | 0.4120 ± 0.0009 | 1 |
| PFG-MOEA | 0.4046 ± 0.0011 | 2 |
| NSGA-II | 0.3948 ± 0.0004 | 3 |
| NSGA-III | 0.3937 ± 0.0013 | 4 |
| MODE | 0.3751 ± 0.0012 | 5 |
| MOEA/D | 0.3697 ± 0.0016 | 6 |
| MOPSO | 0.3662 ± 0.0018 | 7 |

**Theo phân bố** (HV trung bình)

| Phương pháp | C | R | RC |
|---|---|---|---|
| PPOPS (đề xuất) | 0.6602 | 0.2174 | 0.3582 |
| PFG-MOEA | 0.6444 | 0.2170 | 0.3524 |
| NSGA-II | 0.6247 | 0.2153 | 0.3445 |
| NSGA-III | 0.6230 | 0.2141 | 0.3442 |
| MODE | 0.5910 | 0.2092 | 0.3252 |
| MOEA/D | 0.5755 | 0.2104 | 0.3232 |
| MOPSO | 0.5791 | 0.2019 | 0.3177 |

**Đề xuất so với từng MOEA** (cặp theo instance, Wilcoxon hai phía, Holm trong nhóm)

| MOEA | thắng/thua/hòa | ΔHV TB | p | p (Holm) | |
|---|---|---|---|---|---|
| NSGA-II | 14/1/0 | +0.0172 | 0.000305 | 0.000916 | có ý nghĩa |
| NSGA-III | 13/2/0 | +0.0182 | 0.00116 | 0.00232 | có ý nghĩa |
| MOEA/D | 15/0/0 | +0.0423 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MODE | 15/0/0 | +0.0369 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOPSO | 15/0/0 | +0.0457 | 6.1e-05 | 0.000366 | có ý nghĩa |
| PFG-MOEA | 12/3/0 | +0.0073 | 0.00262 | 0.00262 | có ý nghĩa |

## L/N200  (15 instance, seed 42,43,44,45,46)

| Phương pháp | HV TB ± std (giữa các seed) | Hạng |
|---|---|---|
| PPOPS (đề xuất) | 0.9064 ± 0.0003 | 1 |
| PFG-MOEA | 0.9005 ± 0.0008 | 2 |
| NSGA-II | 0.8930 ± 0.0007 | 3 |
| NSGA-III | 0.8925 ± 0.0007 | 4 |
| MODE | 0.8850 ± 0.0011 | 5 |
| MOEA/D | 0.8783 ± 0.0011 | 6 |
| MOPSO | 0.8782 ± 0.0014 | 7 |

**Theo phân bố** (HV trung bình)

| Phương pháp | C | R | RC |
|---|---|---|---|
| PPOPS (đề xuất) | 0.9277 | 0.8911 | 0.9004 |
| PFG-MOEA | 0.9270 | 0.8831 | 0.8913 |
| NSGA-II | 0.9223 | 0.8733 | 0.8834 |
| NSGA-III | 0.9220 | 0.8735 | 0.8821 |
| MODE | 0.9170 | 0.8641 | 0.8739 |
| MOEA/D | 0.9105 | 0.8565 | 0.8678 |
| MOPSO | 0.9120 | 0.8568 | 0.8660 |

**Đề xuất so với từng MOEA** (cặp theo instance, Wilcoxon hai phía, Holm trong nhóm)

| MOEA | thắng/thua/hòa | ΔHV TB | p | p (Holm) | |
|---|---|---|---|---|---|
| NSGA-II | 15/0/0 | +0.0134 | 6.1e-05 | 0.000366 | có ý nghĩa |
| NSGA-III | 15/0/0 | +0.0138 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOEA/D | 15/0/0 | +0.0281 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MODE | 15/0/0 | +0.0214 | 6.1e-05 | 0.000366 | có ý nghĩa |
| MOPSO | 15/0/0 | +0.0282 | 6.1e-05 | 0.000366 | có ý nghĩa |
| PFG-MOEA | 15/0/0 | +0.0059 | 6.1e-05 | 0.000366 | có ý nghĩa |
