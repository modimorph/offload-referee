# oref report: oref.fixture.demo

Results: 32 total, 20 scored, 12 unscored. Statistic: mdape.

## Bar checks (frozen before measurement)

| check | n | value | rule | holds |
|---|---|---|---|---|
| large_error.as_shipped.v1.1.20.offload | 4 | 68.8% | > 30.0% | YES |
| fits_15.as_shipped.v1.1.22.offload | 4 | 31.2% | <= 15.0% | no |
| dense.as_shipped.v1.1.20 | 1 | n/a | <= 30.0% | undecided (n=1 below min_n=3) |

Routes (decided by you, not by this tool):
- A: as-shipped offload MdAPE > 30 % and calibrated > 20 %: build your own predictor
- B: calibrated within 15 %: no own predictor
- C: offload fine, cache rows off by > 30 %: model the cache separately

## Error by group

| predictor | metric | regime | label | split | n | MdAPE | P90 APE | median signed |
|---|---|---|---|---|---|---|---|---|
| llmfit@1.1.20:as_shipped | tg128 | dense | estimated | calibration | 1 | 20.0% | 20.0% | +20.0% |
| llmfit@1.1.20:as_shipped | tg128 | dense | estimated | held_out | 1 | 37.5% | 37.5% | +37.5% |
| llmfit@1.1.20:as_shipped | tg128 | static_offload | estimated | held_out | 3 | 87.5% | 129.5% | +87.5% |
| llmfit@1.1.20:as_shipped | tg128 | static_offload | measured_community | held_out | 1 | 108.3% | 108.3% | +108.3% |
| llmfit@1.1.20:as_shipped | tg128 | moe_cache | estimated | held_out | 1 | 25.0% | 25.0% | +25.0% |
| llmfit@1.1.20:as_shipped | pp512 | dense | estimated | held_out | 1 | 52.8% | 52.8% | +52.8% |
| llmfit@1.1.20:as_shipped | pp512 | static_offload | estimated | held_out | 2 | 87.5% | 104.2% | +87.5% |
| llmfit@1.1.22:as_shipped | tg128 | dense | estimated | calibration | 1 | 18.0% | 18.0% | +18.0% |
| llmfit@1.1.22:as_shipped | tg128 | dense | estimated | held_out | 1 | 30.0% | 30.0% | +30.0% |
| llmfit@1.1.22:as_shipped | tg128 | static_offload | estimated | held_out | 3 | 37.5% | 55.5% | +37.5% |
| llmfit@1.1.22:as_shipped | tg128 | static_offload | measured_community | held_out | 1 | 25.0% | 25.0% | +25.0% |
| llmfit@1.1.22:as_shipped | tg128 | moe_cache | estimated | held_out | 1 | 8.3% | 8.3% | +8.3% |
| llmfit@1.1.22:as_shipped | pp512 | dense | estimated | held_out | 1 | 44.4% | 44.4% | +44.4% |
| llmfit@1.1.22:as_shipped | pp512 | static_offload | estimated | held_out | 2 | 45.8% | 51.4% | +45.8% |

## Unscored

- contaminated: 2
- duplicate measurement (2 successful runs): 2
- measured before freeze: 2
- measurement failed: 2
- no prediction: 2
- not measured: 2
