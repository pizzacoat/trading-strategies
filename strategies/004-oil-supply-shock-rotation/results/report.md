# 004 Oil supply-shock country rotation (beta-hedged) — validation report

**Selected params (chosen on data before 2021-01-01):** `L=2, z_thresh=2.0, H=4, copper_max=0.0`
**Variants tested:** 36 in grid + 3 declared elsewhere = **39 trials**
**Checks passed:** 1/9

- [ ] Holdout Sharpe > 0
- [ ] Holdout HAC t-stat > 2
- [ ] Deflated Sharpe > 0.95
- [x] PBO < 0.5
- [ ] >= 75% of CPCV paths profitable
- [ ] Permutation p-value < 0.05
- [ ] Survives 2x costs
- [ ] Survives 1 extra day of delay
- [ ] Alpha t-stat > 2 (not just beta)

![equity](equity.png)

## 1. Headline performance (net of all costs)
|               |   In-sample |   Holdout (OOS) |   Benchmark OOS |
|:--------------|------------:|----------------:|----------------:|
| CAGR          |     -0.0016 |         -0.0034 |          0.1075 |
| Ann. vol      |      0.0143 |          0.024  |          0.1602 |
| Sharpe        |     -0.1078 |         -0.1313 |          0.7173 |
| Sortino       |     -0.1466 |         -0.1782 |          1.0404 |
| Max DD        |     -0.0393 |         -0.0594 |         -0.2642 |
| Max DD days   |    736      |        193      |        516      |
| Calmar        |     -0.0419 |         -0.0577 |          0.4068 |
| Skew          |     -1.979  |         -1.0619 |          0.1681 |
| Excess kurt   |    103.599  |         48.7722 |          6.0942 |
| VaR 95% (1d)  |      0      |          0      |         -0.0155 |
| CVaR 95% (1d) |     -0.0001 |         -0.0002 |         -0.0227 |
| Hit rate      |      0.4778 |          0.513  |          0.5376 |
| Profit factor |      0.9176 |          0.9241 |          1.1339 |
| t-stat (HAC)  |     -0.3906 |         -0.2858 |          1.9027 |
| PSR (SR>0)    |      0.3732 |          0.3746 |          0.9593 |
| DSR           |      0.014  |          0.0328 |        nan      |
| Years         |      8.9008 |          5.8849 |          5.8849 |

## 2. Cost breakdown
|                            |   value |
|:---------------------------|--------:|
| Gross return (ann.)        |  0.0028 |
| Trading costs (ann.)       |  0.0047 |
| Holding costs (ann.)       |  0.0003 |
| Turnover (ann., x capital) |  1.5663 |
| Avg gross exposure         |  0.0529 |

## 3. Walk-forward (pre-holdout)
|               |    value |
|:--------------|---------:|
| CAGR          |  -0.0164 |
| Ann. vol      |   0.0363 |
| Sharpe        |  -0.4382 |
| Sortino       |  -0.6212 |
| Max DD        |  -0.0958 |
| Max DD days   | 302      |
| Calmar        |  -0.1717 |
| Skew          |   2.2981 |
| Excess kurt   |  88.7647 |
| VaR 95% (1d)  |  -0.0001 |
| CVaR 95% (1d) |  -0.0052 |
| Hit rate      |   0.4157 |
| Profit factor |   0.763  |
| t-stat (HAC)  |  -1.0848 |
| PSR (SR>0)    |   0.2028 |
| DSR           |   0.0227 |
| Years         |   3.8968 |

|    | train_start   | test_start   | test_end   | params                                 |   train_sharpe |   test_sharpe |
|---:|:--------------|:-------------|:-----------|:---------------------------------------|---------------:|--------------:|
|  0 | 2012-02-03    | 2017-02-07   | 2018-02-06 | L=2, z_thresh=2.0, H=4, copper_max=0.0 |           0.19 |       -inf    |
|  1 | 2013-02-06    | 2018-02-07   | 2019-02-07 | L=2, z_thresh=2.0, H=4, copper_max=0.0 |           0.19 |          0.38 |
|  2 | 2014-02-06    | 2019-02-08   | 2020-02-07 | L=4, z_thresh=2.0, H=4, copper_max=0.5 |           0.28 |       -inf    |
|  3 | 2015-02-06    | 2020-02-10   | 2020-12-30 | L=4, z_thresh=2.0, H=4, copper_max=0.5 |           0.28 |         -1.13 |

## 4. Purged k-fold CV
|    |   fold | test_start   | test_end   | params                                 |   train_sharpe |   test_sharpe |
|---:|-------:|:-------------|:-----------|:---------------------------------------|---------------:|--------------:|
|  0 |      1 | 2012-02-03   | 2013-11-13 | L=2, z_thresh=2.0, H=4, copper_max=0.0 |          -0.12 |       -inf    |
|  1 |      2 | 2013-11-14   | 2015-08-26 | L=2, z_thresh=2.0, H=4, copper_max=0.0 |          -0.12 |       -inf    |
|  2 |      3 | 2015-08-27   | 2017-06-08 | L=4, z_thresh=2.0, H=2, copper_max=0.5 |          -0.14 |       -inf    |
|  3 |      4 | 2017-06-09   | 2019-03-21 | L=4, z_thresh=2.0, H=2, copper_max=0.5 |          -0.11 |         -0.25 |
|  4 |      5 | 2019-03-22   | 2020-12-30 | L=4, z_thresh=2.0, H=4, copper_max=0.5 |           0.24 |         -0.8  |

## 5. Combinatorial purged CV
|                    |   value |
|:-------------------|--------:|
| n_splits           |  15     |
| n_paths            |   5     |
| Sharpe mean        |  -0.354 |
| Sharpe std         |   0.084 |
| Sharpe min         |  -0.392 |
| Sharpe max         |  -0.204 |
| % paths Sharpe > 0 |   0     |

## 6. Probability of backtest overfitting
|                              |     value |
|:-----------------------------|----------:|
| PBO                          |     0.254 |
| n_combinations               | 12870     |
| IS->OOS Sharpe slope         |   nan     |
| mean OOS Sharpe of IS winner |  -inf     |

## 7. Bootstrap confidence interval (holdout Sharpe)
|              |   value |
|:-------------|--------:|
| Sharpe       |  -0.131 |
| CI 2.5%      |  -1.008 |
| CI 97.5%     |   0.759 |
| P(Sharpe<=0) |   0.628 |

## 8. Permutation test (is the timing skilful?)
|                |   value |
|:---------------|--------:|
| Sharpe (net)   |  -0.116 |
| Sharpe (gross) |   0.155 |
| null mean      |   0.028 |
| null 95th pct  |   0.424 |
| p-value        |   0.298 |

## 9. Parameter sensitivity (pre-holdout)
|                                        |   Sharpe |   CAGR |   Max DD |
|:---------------------------------------|---------:|-------:|---------:|
| L=2, z_thresh=2.0, H=4, copper_max=0.0 |   -0.108 | -0.002 |   -0.039 |
| L=4, z_thresh=2.0, H=2, copper_max=0.5 |   -0.125 | -0.003 |   -0.044 |
| L=4, z_thresh=2.0, H=2, copper_max=0.0 |   -0.144 | -0.003 |   -0.044 |
| L=4, z_thresh=2.0, H=8, copper_max=0.5 |   -0.18  | -0.005 |   -0.077 |
| L=4, z_thresh=2.0, H=4, copper_max=0.5 |   -0.222 | -0.006 |   -0.096 |
| L=4, z_thresh=2.0, H=8, copper_max=0.0 |   -0.239 | -0.007 |   -0.081 |
| L=4, z_thresh=2.0, H=4, copper_max=0.0 |   -0.256 | -0.007 |   -0.096 |
| L=4, z_thresh=1.5, H=8, copper_max=0.0 |   -0.305 | -0.01  |   -0.092 |
| L=4, z_thresh=1.5, H=8, copper_max=0.5 |   -0.329 | -0.011 |   -0.111 |
| L=4, z_thresh=1.5, H=2, copper_max=0.0 |   -0.33  | -0.008 |   -0.077 |
| L=4, z_thresh=1.5, H=4, copper_max=0.5 |   -0.343 | -0.011 |   -0.107 |
| L=2, z_thresh=1.5, H=4, copper_max=0.0 |   -0.362 | -0.007 |   -0.065 |
| L=4, z_thresh=1.5, H=2, copper_max=0.5 |   -0.37  | -0.01  |   -0.088 |
| L=4, z_thresh=1.5, H=4, copper_max=0.0 |   -0.371 | -0.011 |   -0.107 |
| L=2, z_thresh=2.0, H=8, copper_max=0.0 |   -0.398 | -0.008 |   -0.09  |
| L=2, z_thresh=2.0, H=4, copper_max=0.5 |   -0.562 | -0.014 |   -0.13  |
| L=2, z_thresh=2.0, H=2, copper_max=0.0 |   -0.601 | -0.007 |   -0.067 |
| L=1, z_thresh=2.0, H=4, copper_max=0.0 |   -0.612 | -0.01  |   -0.091 |
| L=1, z_thresh=1.5, H=8, copper_max=0.0 |   -0.621 | -0.021 |   -0.177 |
| L=2, z_thresh=1.5, H=8, copper_max=0.0 |   -0.641 | -0.015 |   -0.14  |
| L=1, z_thresh=2.0, H=2, copper_max=0.0 |   -0.683 | -0.01  |   -0.093 |
| L=1, z_thresh=2.0, H=8, copper_max=0.5 |   -0.685 | -0.021 |   -0.179 |
| L=1, z_thresh=2.0, H=8, copper_max=0.0 |   -0.702 | -0.014 |   -0.122 |
| L=2, z_thresh=2.0, H=8, copper_max=0.5 |   -0.757 | -0.022 |   -0.201 |
| L=2, z_thresh=2.0, H=2, copper_max=0.5 |   -0.758 | -0.016 |   -0.14  |

## 10. Cost stress
|          |   Sharpe |   CAGR |
|:---------|---------:|-------:|
| 0x costs |    0.155 |  0.003 |
| 1x costs |   -0.116 | -0.002 |
| 2x costs |   -0.344 | -0.007 |
| 3x costs |   -0.51  | -0.012 |
| 5x costs |   -0.703 | -0.022 |

## 11. Execution delay
|       |   Sharpe |   CAGR |
|:------|---------:|-------:|
| lag 1 |   -0.116 | -0.002 |
| lag 2 |   -0.024 | -0.001 |
| lag 3 |    0.052 |  0.001 |
| lag 5 |    0.08  |  0.001 |

## 12. Factor attribution (Newey-West t-stats), R² = 0.005
|       |    coef |   t-stat |
|:------|--------:|---------:|
| alpha | -0.0016 |  -0.3247 |
| ACWI  | -0.0069 |  -1.8578 |
| WTI   |  0.0021 |   0.9607 |

## 13. Regimes & calendar years
|                   |   Sharpe |   Ann. return |   Days |
|:------------------|---------:|--------------:|-------:|
| Bull (mkt > 200d) |   -0.12  |        -0.002 |   2869 |
| Bear (mkt < 200d) |   -0.117 |        -0.003 |    856 |
| High vol          |   -0.06  |        -0.001 |   1844 |
| Low vol           |   -0.306 |        -0.003 |   1882 |
| 2012              |  nan     |         0     |    228 |
| 2013              |  nan     |         0     |    252 |
| 2014              |  nan     |         0     |    252 |
| 2015              |    0.208 |         0.003 |    252 |
| 2016              |    0.373 |         0.005 |    252 |
| 2017              |  nan     |         0     |    251 |
| 2018              |    0.532 |         0.011 |    251 |
| 2019              |    0.034 |         0     |    252 |
| 2020              |   -1.241 |        -0.034 |    253 |
| 2021              |  nan     |         0     |    252 |
| 2022              |  nan     |         0     |    251 |
| 2023              |  nan     |         0     |    250 |
| 2024              |  nan     |         0     |    252 |
| 2025              |   -0.995 |        -0.018 |    250 |
| 2026              |   -0.014 |        -0.002 |    228 |

![monthly](monthly.png)
