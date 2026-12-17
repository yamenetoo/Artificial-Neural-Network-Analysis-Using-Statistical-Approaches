# Completed validation results

Observed Monte Carlo estimates, not general deep-network FDR guarantees.

## audit/K2000 (n=5000, K=2000, B=9999, repetitions=100)

| Method | Direction | FDR | Power | Type I error | FDR MCSE |
|---|---|---:|---:|---:|---:|
| direct-score-bootstrap | forward | 46.2544% | 99.9950% | 16.7983% | 1.2213% |
| direct-score-bootstrap | reverse | 20.0322% | 100.0000% | 28.3618% | 0.6639% |
| gaussian-IFB | forward | 0.1452% | 89.3350% | 2.2822% | 0.0414% |
| gaussian-IFB | reverse | 0.4225% | 99.8500% | 4.5973% | 0.0513% |
| multinomial-IFB | forward | 0.1307% | 88.6100% | 2.2778% | 0.0338% |
| multinomial-IFB | reverse | 0.4386% | 99.8467% | 4.6100% | 0.0549% |
| normal-IFB | forward | 0.1753% | 90.6550% | 2.2844% | 0.0442% |
| normal-IFB | reverse | 0.4322% | 99.8600% | 4.6009% | 0.0531% |

## scaling/K100 (n=1000, K=100, B=9999, repetitions=3)

| Method | Direction | FDR | Power | Type I error | FDR MCSE |
|---|---|---:|---:|---:|---:|
| multinomial-IFB | forward | 0.0000% | 0.0000% | 1.8519% | 0.0000% |
| multinomial-IFB | reverse | 0.0000% | 41.4815% | 2.4242% | 0.0000% |

## scaling/K500 (n=1000, K=500, B=9999, repetitions=3)

| Method | Direction | FDR | Power | Type I error | FDR MCSE |
|---|---|---:|---:|---:|---:|
| multinomial-IFB | forward | 0.0000% | 0.0000% | 1.7037% | 0.0000% |
| multinomial-IFB | reverse | 0.6039% | 51.1111% | 5.8182% | 0.3195% |

## scaling/K1000 (n=1000, K=1000, B=9999, repetitions=3)

| Method | Direction | FDR | Power | Type I error | FDR MCSE |
|---|---|---:|---:|---:|---:|
| multinomial-IFB | forward | 0.0000% | 0.0000% | 1.8889% | 0.0000% |
| multinomial-IFB | reverse | 0.8715% | 39.0370% | 4.4242% | 0.4683% |

## scaling/K1500 (n=1000, K=1500, B=9999, repetitions=3)

| Method | Direction | FDR | Power | Type I error | FDR MCSE |
|---|---|---:|---:|---:|---:|
| multinomial-IFB | forward | 0.0000% | 0.0000% | 2.2716% | 0.0000% |
| multinomial-IFB | reverse | 0.8145% | 40.7407% | 3.7576% | 0.5068% |

## scaling/K2000 (n=1000, K=2000, B=9999, repetitions=3)

| Method | Direction | FDR | Power | Type I error | FDR MCSE |
|---|---|---:|---:|---:|---:|
| multinomial-IFB | forward | 0.0000% | 0.0000% | 1.7222% | 0.0000% |
| multinomial-IFB | reverse | 0.4543% | 39.5556% | 4.4848% | 0.0937% |
