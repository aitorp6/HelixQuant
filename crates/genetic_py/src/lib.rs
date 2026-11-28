use genetic_core::backtest::engine::{run_backtest as core_run_backtest, BacktestConfig};
use genetic_core::backtest::metrics::TradeRecord;
use genetic_core::config::InstrumentSpec;
use genetic_core::data::csv_loader::load_csv;
use genetic_core::data::MarketData;
use genetic_core::evolution::engine::{EvolutionConfig, EvolutionEngine};
use genetic_core::genome::ast::StrategyGenome;
use genetic_core::indicators::{IndicatorCache, IndicatorRegistry};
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
    let splits = md
        .split_chronological(train_pct, val_pct)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t_len = splits.train.len();
    let (val_range, test_start) = if let Some(v) = &splits.val {
        (Some([t_len, t_len + v.len()]), t_len + v.len())
    } else {
        (None, t_len)
    };
    let out = serde_json::json!({
        "total_rows": md.len(),
        "train": [0usize, t_len],
        "val": val_range,
        "test": [test_start, md.len()],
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
    Ok(())
}
