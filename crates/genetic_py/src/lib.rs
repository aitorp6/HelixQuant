use genetic_core::backtest::engine::{run_backtest as core_run_backtest, BacktestConfig};
use genetic_core::backtest::metrics::TradeRecord;
use genetic_core::config::InstrumentSpec;
use genetic_core::data::csv_loader::load_csv;
use genetic_core::data::synthetic::{
    compare_synthetic_bank as core_compare_synthetic_bank, evaluate_genome_on_bank,
    export_market_data_csv, load_synthetic_bank, make_synthetics_parallel_with_progress,
    read_synthetic_bank_meta, save_synthetic_bank, SyntheticBankMeta, SyntheticConfig,
};
use genetic_core::data::MarketData;
use genetic_core::evolution::engine::{EvolutionConfig, EvolutionEngine};
use genetic_core::genome::ast::StrategyGenome;
use genetic_core::indicators::{IndicatorCache, IndicatorRegistry};
use genetic_core::validation::benchmarks::{run_benchmarks as core_benchmarks, BenchmarkConfig};
use genetic_core::validation::monte_carlo::{run_monte_carlo as core_monte_carlo, MonteCarloConfig};
use genetic_core::validation::sensitivity::{run_sensitivity as core_sensitivity, SensitivityConfig};
use genetic_core::validation::walk_forward::{run_walk_forward as core_walk_forward, WalkForwardConfig};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn load_sliced(
    csv_path: &str,
    symbol: Option<&str>,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
) -> PyResult<MarketData> {
    let md = load_csv(csv_path, symbol).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    match (start_idx, end_idx) {
        (None, None) => Ok(md),
        _ => {
            let s = start_idx.unwrap_or(0);
            let e = end_idx.unwrap_or(md.len());
            md.slice(s, e)
                .map_err(|err| PyValueError::new_err(err.to_string()))
        }
    }
}

#[pyfunction]
fn list_indicators() -> PyResult<String> {
    let reg = IndicatorRegistry::with_builtins();
    serde_json::to_string(&reg.list_metadata())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (csv_path, symbol=None))]
fn inspect_csv(csv_path: &str, symbol: Option<&str>) -> PyResult<String> {
    let md = load_csv(csv_path, symbol).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    serde_json::to_string(&md.summary()).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (csv_path, train_pct, val_pct=0.0, symbol=None))]
fn split_dataset_indices(
    csv_path: &str,
    train_pct: f64,
    val_pct: f64,
    symbol: Option<&str>,
) -> PyResult<String> {
    let md = load_csv(csv_path, symbol).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if train_pct <= 0.0 || val_pct < 0.0 || train_pct + val_pct > 1.0 + 1e-9 {
        return Err(PyValueError::new_err(format!(
            "Invalid split percentages: train={train_pct}, val={val_pct}"
        )));
    }
    let n = md.len();
    if n < 10 {
        return Err(PyValueError::new_err("Dataset too small to split"));
    }
    let train_end = ((n as f64) * train_pct).round() as usize;
    let val_end = if val_pct > 0.0 {
        (((n as f64) * (train_pct + val_pct)).round() as usize).min(n)
    } else {
        train_end
    };
    if train_end == 0 || (val_pct > 0.0 && val_end <= train_end) {
        return Err(PyValueError::new_err("Split boundaries produce empty partition"));
    }
    let val_range = if val_pct > 0.0 {
        Some([train_end, val_end])
    } else {
        None
    };
    let out = serde_json::json!({
        "total_rows": n,
        "train": [0usize, train_end],
        "val": val_range,
        "test": [val_end, n],
    });
    serde_json::to_string(&out).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (csv_path, genome_json, backtest_cfg_json, start_idx=None, end_idx=None, symbol=None))]
fn run_backtest(
    py: Python<'_>,
    csv_path: &str,
    genome_json: &str,
    backtest_cfg_json: &str,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
    symbol: Option<&str>,
) -> PyResult<String> {
    let genome: StrategyGenome =
        serde_json::from_str(genome_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cfg: BacktestConfig = serde_json::from_str(backtest_cfg_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let json_res = py.allow_threads(move || {
        let md = load_sliced(csv_path, symbol, start_idx, end_idx)?;
        let reg = IndicatorRegistry::with_builtins();
        genome
            .validate_types(&reg)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cache = IndicatorCache::new();
        let res = core_run_backtest(&md, &cache, &reg, &genome, &cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
#[pyo3(signature = (csv_path, evolution_cfg_json, start_idx=None, end_idx=None, symbol=None, progress_cb=None))]
fn run_evolution(
    py: Python<'_>,
    csv_path: &str,
    evolution_cfg_json: &str,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
    symbol: Option<&str>,
    progress_cb: Option<PyObject>,
) -> PyResult<String> {
    let cfg: EvolutionConfig = serde_json::from_str(evolution_cfg_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let json_res = py.allow_threads(move || {
        let md = load_sliced(csv_path, symbol, start_idx, end_idx)?;
        let reg = IndicatorRegistry::with_builtins();
        let res = EvolutionEngine::run(&md, &reg, &cfg, |stats| {
            if let Some(cb) = &progress_cb {
                if let Ok(payload) = serde_json::to_string(stats) {
                    Python::with_gil(|py_cb| {
                        let _ = cb.call1(py_cb, (payload,));
                    });
                }
            }
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
#[pyo3(signature = (csv_path, wf_cfg_json, start_idx=None, end_idx=None, symbol=None, progress_cb=None))]
fn run_walk_forward(
    py: Python<'_>,
    csv_path: &str,
    wf_cfg_json: &str,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
    symbol: Option<&str>,
    progress_cb: Option<PyObject>,
) -> PyResult<String> {
    let cfg: WalkForwardConfig =
        serde_json::from_str(wf_cfg_json).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let json_res = py.allow_threads(move || {
        let md = load_sliced(csv_path, symbol, start_idx, end_idx)?;
        let reg = IndicatorRegistry::with_builtins();
        let res = core_walk_forward(&md, &reg, &cfg, |fold| {
            if let Some(cb) = &progress_cb {
                if let Ok(payload) = serde_json::to_string(fold) {
                    Python::with_gil(|py_cb| {
                        let _ = cb.call1(py_cb, (payload,));
                    });
                }
            }
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
fn run_monte_carlo(
    py: Python<'_>,
    trades_json: &str,
    initial_capital: f64,
    instrument_json: &str,
    mc_cfg_json: &str,
) -> PyResult<String> {
    let trades: Vec<TradeRecord> =
        serde_json::from_str(trades_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let instrument: InstrumentSpec =
        serde_json::from_str(instrument_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cfg: MonteCarloConfig =
        serde_json::from_str(mc_cfg_json).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let json_res = py.allow_threads(move || {
        let res = core_monte_carlo(&trades, initial_capital, &instrument, &cfg);
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
#[pyo3(signature = (csv_path, genome_json, backtest_cfg_json, sens_cfg_json, start_idx=None, end_idx=None, symbol=None))]
fn run_sensitivity(
    py: Python<'_>,
    csv_path: &str,
    genome_json: &str,
    backtest_cfg_json: &str,
    sens_cfg_json: &str,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
    symbol: Option<&str>,
) -> PyResult<String> {
    let genome: StrategyGenome =
        serde_json::from_str(genome_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bt_cfg: BacktestConfig = serde_json::from_str(backtest_cfg_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let sens_cfg: SensitivityConfig =
        serde_json::from_str(sens_cfg_json).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let json_res = py.allow_threads(move || {
        let md = load_sliced(csv_path, symbol, start_idx, end_idx)?;
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let res = core_sensitivity(&md, &cache, &reg, &genome, &bt_cfg, &sens_cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
#[pyo3(signature = (csv_path, output_path, count, synth_cfg_json, seed_base=42, symbol=None, export_csv_dir=None, progress_cb=None))]
fn generate_synthetic_bank(
    py: Python<'_>,
    csv_path: &str,
    output_path: &str,
    count: usize,
    synth_cfg_json: &str,
    seed_base: u32,
    symbol: Option<&str>,
    export_csv_dir: Option<&str>,
    progress_cb: Option<PyObject>,
) -> PyResult<String> {
    let cfg: SyntheticConfig =
        serde_json::from_str(synth_cfg_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let csv_owned = csv_path.to_string();
    let out_owned = output_path.to_string();
    let sym_owned = symbol.map(|s| s.to_string());
    let exp_owned = export_csv_dir.map(|s| s.to_string());

    let json_res = py.allow_threads(move || {
        let md = load_csv(&csv_owned, sym_owned.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let raw = make_synthetics_parallel_with_progress(&md, count, &cfg, seed_base, |evt| {
            if let Some(cb) = &progress_cb {
                if let Ok(payload) = serde_json::to_string(evt) {
                    Python::with_gil(|py_cb| {
                        let _ = cb.call1(py_cb, (payload,));
                    });
                }
            }
        });
        let mut curves = Vec::with_capacity(count);
        let mut attempts = Vec::with_capacity(count);
        let mut failed = 0usize;
        for (_k, opt_md, att) in raw {
            if let Some(c) = opt_md {
                curves.push(c);
                attempts.push(att);
            } else {
                failed += 1;
            }
        }
        if curves.is_empty() {
            return Err(PyRuntimeError::new_err(
                "No valid synthetic curves could be generated within max_attempts",
            ));
        }
        let meta = SyntheticBankMeta {
            version: 1,
            symbol: md.symbol.clone(),
            timeframe_minutes: md.timeframe_minutes,
            rows: md.len(),
            count: curves.len(),
            keep: cfg.keep,
            swap_mode: cfg.swap_mode,
            tick_size: cfg.tick_size,
            seed_base,
            source_csv: csv_owned.clone(),
            attempts,
        };
        save_synthetic_bank(&out_owned, &curves, &meta)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        if let Some(dir) = exp_owned {
            let dir_path = std::path::Path::new(&dir);
            for (idx, curve) in curves.iter().enumerate() {
                let p = dir_path.join(format!("synth_{:03}.csv", idx + 1));
                export_market_data_csv(curve, &p)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            }
        }

        let payload = serde_json::json!({
            "meta": meta,
            "requested": count,
            "generated": curves.len(),
            "failed": failed,
            "output_path": out_owned,
        });
        serde_json::to_string(&payload).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
fn inspect_synthetic_bank(bank_path: &str) -> PyResult<String> {
    let meta = read_synthetic_bank_meta(bank_path)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    serde_json::to_string(&meta).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (bank_path, csv_path, curve_indices, max_overview_points=5000, zoom_bars=300, symbol=None))]
fn compare_synthetic_bank(
    py: Python<'_>,
    bank_path: &str,
    csv_path: &str,
    curve_indices: Vec<usize>,
    max_overview_points: usize,
    zoom_bars: usize,
    symbol: Option<&str>,
) -> PyResult<String> {
    let bank_owned = bank_path.to_string();
    let csv_owned = csv_path.to_string();
    let sym_owned = symbol.map(|s| s.to_string());
    let json_res = py.allow_threads(move || {
        let real_data = load_csv(&csv_owned, sym_owned.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let cmp = core_compare_synthetic_bank(
            &bank_owned,
            &real_data,
            &curve_indices,
            max_overview_points,
            zoom_bars,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&cmp).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
#[pyo3(signature = (bank_path, genome_json, backtest_cfg_json, start_idx=None, end_idx=None))]
fn evaluate_on_synthetic_bank(
    py: Python<'_>,
    bank_path: &str,
    genome_json: &str,
    backtest_cfg_json: &str,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
) -> PyResult<String> {
    let genome: StrategyGenome =
        serde_json::from_str(genome_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bt_cfg: BacktestConfig = serde_json::from_str(backtest_cfg_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bank_owned = bank_path.to_string();

    let json_res = py.allow_threads(move || {
        let (_meta, curves) = load_synthetic_bank(&bank_owned)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let reg = IndicatorRegistry::with_builtins();
        let res = evaluate_genome_on_bank(&curves, &genome, &bt_cfg, &reg, start_idx, end_idx)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
#[pyo3(signature = (bank_path, genomes_json, backtest_cfg_json, start_idx=None, end_idx=None))]
fn evaluate_batch_on_synthetic_bank(
    py: Python<'_>,
    bank_path: &str,
    genomes_json: &str,
    backtest_cfg_json: &str,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
) -> PyResult<String> {
    let genomes: Vec<StrategyGenome> =
        serde_json::from_str(genomes_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bt_cfg: BacktestConfig = serde_json::from_str(backtest_cfg_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bank_owned = bank_path.to_string();

    let json_res = py.allow_threads(move || {
        let (_meta, curves) = load_synthetic_bank(&bank_owned)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let reg = IndicatorRegistry::with_builtins();
        let mut results = Vec::with_capacity(genomes.len());
        for g in &genomes {
            let res = evaluate_genome_on_bank(&curves, g, &bt_cfg, &reg, start_idx, end_idx)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            results.push(res);
        }
        serde_json::to_string(&results).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pyfunction]
#[pyo3(signature = (csv_path, genome_json, backtest_cfg_json, bench_cfg_json, start_idx=None, end_idx=None, symbol=None))]
fn run_benchmarks(
    py: Python<'_>,
    csv_path: &str,
    genome_json: &str,
    backtest_cfg_json: &str,
    bench_cfg_json: &str,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
    symbol: Option<&str>,
) -> PyResult<String> {
    let genome: StrategyGenome =
        serde_json::from_str(genome_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bt_cfg: BacktestConfig =
        serde_json::from_str(backtest_cfg_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bench_cfg: BenchmarkConfig =
        serde_json::from_str(bench_cfg_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let csv_owned = csv_path.to_string();
    let sym_owned = symbol.map(|s| s.to_string());

    let json_res = py.allow_threads(move || {
        let md = load_sliced(&csv_owned, sym_owned.as_deref(), start_idx, end_idx)?;
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let res = core_benchmarks(&md, &cache, &reg, &genome, &bt_cfg, &bench_cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok(json_res)
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(list_indicators, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_csv, m)?)?;
    m.add_function(wrap_pyfunction!(split_dataset_indices, m)?)?;
    m.add_function(wrap_pyfunction!(run_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(run_evolution, m)?)?;
    m.add_function(wrap_pyfunction!(run_walk_forward, m)?)?;
    m.add_function(wrap_pyfunction!(run_monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(run_sensitivity, m)?)?;
    m.add_function(wrap_pyfunction!(run_benchmarks, m)?)?;
    m.add_function(wrap_pyfunction!(generate_synthetic_bank, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_synthetic_bank, m)?)?;
    m.add_function(wrap_pyfunction!(compare_synthetic_bank, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_on_synthetic_bank, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_batch_on_synthetic_bank, m)?)?;
    Ok(())
}
