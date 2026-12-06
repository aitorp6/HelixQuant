pub mod builtins;

use crate::data::MarketData;
use crate::error::{GeneticError, Result};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, RwLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SeriesDomain {
    Price,
    Oscillator100,
    OscillatorCentered,
    Volatility,
    Volume,
    Pattern,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndicatorKey {
    pub name: String,
    pub params_q: Vec<i64>,
}

impl IndicatorKey {
    pub fn from_parts(name: &str, params: &[f64]) -> Self {
        let params_q = params
            .iter()
            .map(|&p| (p * 1000.0).round() as i64)
            .collect();
        Self {
            name: name.to_string(),
            params_q,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamSpec {
    pub name: String,
    pub min: f64,
    pub max: f64,
    pub is_int: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorMetadata {
    pub name: String,
    pub domain: SeriesDomain,
    pub param_names: Vec<String>,
    pub default_param_sets: Vec<Vec<f64>>,
    pub min_warmup_hint: usize,
    #[serde(default)]
    pub param_specs: Vec<ParamSpec>,
}

pub trait IndicatorPlugin: Send + Sync {
    fn metadata(&self) -> IndicatorMetadata;
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64>;

    fn validate_params(&self, params: &[f64]) -> Result<()> {
        let meta = self.metadata();
        if params.len() != meta.param_names.len() {
            return Err(GeneticError::InvalidParams {
                indicator: meta.name,
                message: format!(
                    "Expected {} params, got {}",
                    meta.param_names.len(),
                    params.len()
                ),
            });
        }
        for (i, &val) in params.iter().enumerate() {
            if !val.is_finite() {
                return Err(GeneticError::InvalidParams {
                    indicator: meta.name,
                    message: format!("Parameter {i} is not finite"),
                });
            }
            if let Some(spec) = meta.param_specs.get(i) {
                if val < spec.min || val > spec.max {
                    return Err(GeneticError::InvalidParams {
                        indicator: meta.name,
                        message: format!(
                            "Parameter '{}'={val} outside [{}, {}]",
                            spec.name, spec.min, spec.max
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

pub struct IndicatorRegistry {
    plugins: FxHashMap<String, Box<dyn IndicatorPlugin>>,
    order: Vec<String>,
}

impl Default for IndicatorRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl IndicatorRegistry {
    pub fn empty() -> Self {
        Self {
            plugins: FxHashMap::default(),
            order: Vec::new(),
        }
    }

    pub fn with_builtins() -> Self {
        let mut reg = Self::empty();
        builtins::register_all(&mut reg);
        reg
    }

    pub fn register(&mut self, plugin: Box<dyn IndicatorPlugin>) {
        let name = plugin.metadata().name;
        if !self.plugins.contains_key(&name) {
            self.order.push(name.clone());
        }
        self.plugins.insert(name, plugin);
    }

    pub fn get(&self, name: &str) -> Option<&dyn IndicatorPlugin> {
        self.plugins.get(name).map(|b| b.as_ref())
    }

    pub fn list_metadata(&self) -> Vec<IndicatorMetadata> {
        self.order
            .iter()
            .filter_map(|name| self.plugins.get(name).map(|p| p.metadata()))
            .collect()
    }

    pub fn by_domain(&self, domain: SeriesDomain) -> Vec<IndicatorMetadata> {
        self.order
            .iter()
            .filter_map(|name| {
                let meta = self.plugins.get(name)?.metadata();
                if meta.domain == domain {
                    Some(meta)
                } else {
                    None
                }
            })
            .collect()
    }
}

#[derive(Default)]
pub struct IndicatorCache {
    series: RwLock<FxHashMap<IndicatorKey, Arc<Vec<f64>>>>,
}

impl IndicatorCache {
    pub fn new() -> Self {
        Self {
            series: RwLock::new(FxHashMap::default()),
        }
    }

    pub fn len(&self) -> usize {
        self.series.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get_or_compute(
        &self,
        data: &MarketData,
        registry: &IndicatorRegistry,
        name: &str,
        params: &[f64],
    ) -> Result<Arc<Vec<f64>>> {
        let key = IndicatorKey::from_parts(name, params);
        {
            let guard = self.series.read().expect("IndicatorCache lock poisoned");
            if let Some(found) = guard.get(&key) {
                return Ok(Arc::clone(found));
            }
        }
        let plugin = registry
            .get(name)
            .ok_or_else(|| GeneticError::UnknownIndicator(name.to_string()))?;
        plugin.validate_params(params)?;
        let computed = Arc::new(plugin.compute(data, params));
        let mut guard = self.series.write().expect("IndicatorCache lock poisoned");
        let entry = guard.entry(key).or_insert_with(|| Arc::clone(&computed));
        Ok(Arc::clone(entry))
    }

    pub fn prewarm_defaults(&self, data: &MarketData, registry: &IndicatorRegistry) -> Result<()> {
        for meta in registry.list_metadata() {
            for params in &meta.default_param_sets {
                self.get_or_compute(data, registry, &meta.name, params)?;
            }
        }
        Ok(())
    }
}
