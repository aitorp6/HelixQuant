# Extending GeneTrader

GeneTrader is structured around explicit extension points so you can add new indicators, metrics, exporters, and report charts without rewriting existing pipelines.

---

## 1. Adding a New Rust Indicator

1. Implement `IndicatorPlugin` in `crates/genetic_core/src/indicators/builtins.rs` (or a new submodule):

```rust
pub struct HullMaInd;

impl IndicatorPlugin for HullMaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "HMA".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![9.0], vec![21.0], vec![50.0]],
            min_warmup_hint: 60,
            param_specs: vec![ParamSpec {
                name: "period".to_string(),
                min: 4.0,
                max: 200.0,
                is_int: true,
            }],
        }
    }

    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        // Return a Vec<f64> of length data.len() with f64::NAN for warmup bars
        compute_hma(&data.close, p)
    }
}
```

2. Register it in `IndicatorRegistry::with_builtins()`:

```rust
registry.register(Box::new(HullMaInd));
```

3. Rebuild the Python extension (`maturin develop --release`). The new indicator is immediately available to AST generation, caching, type validation, and `genetrader indicators`.
4. *(Optional)* Add its translation in `python/genetrader/exporters/python_code.py` (`compute_series`) and `ninjascript.py` (`_series_expr`).

---

## 2. Adding a New Fitness Metric

1. Add the computed field to `BacktestMetrics` in `crates/genetic_core/src/backtest/metrics.rs`.
2. Add the enum variant to `MetricName` and its extraction match arm in `extract_metric` (`crates/genetic_core/src/evolution/fitness.rs`).
3. Rebuild with `maturin develop --release`. You can now reference it by its snake_case name inside `fitness.scalar_weights` or `fitness.nsga2_objectives`.

---

## 3. Adding a New Strategy Exporter (e.g., PineScript)

1. Create `python/genetrader/exporters/pinescript.py`:

```python
from typing import Any
from genetrader.exporters.base import BaseExporter, register_exporter


@register_exporter("pinescript")
class PineScriptExporter(BaseExporter):
    file_extension = ".pine"

    def export(self, genome: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        # Translate genome AST, risk, and session fields into Pine Script v5
        return "//@version=5\nstrategy(\"GeneTrader\", overlay=true)\n"
```

2. Import the module inside `python/genetrader/exporters/__init__.py`.
3. Export immediately via `genetrader export best_genome.json -f pinescript` or add `"pinescript"` to `export_formats` in your YAML.

---

## 4. Adding a New Plotly Chart to HTML Reports

1. Write a chart builder returning `plotly.graph_objects.Figure | None` in `python/genetrader/reporting/charts.py`.
2. Call it inside `build_html_report()` in `python/genetrader/reporting/html_builder.py` and append the figure to `figs`.
