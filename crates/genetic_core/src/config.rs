use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InstrumentSpec {
    pub symbol: String,
    pub tick_size: f64,
    pub point_value: f64,
    #[serde(default = "default_commission")]
    pub commission_per_side: f64,
    #[serde(default = "default_slippage")]
    pub slippage_ticks: u32,
}

fn default_commission() -> f64 {
    0.62
}

fn default_slippage() -> u32 {
    1
}

impl InstrumentSpec {
    pub fn mes() -> Self {
        Self {
            symbol: "MES".to_string(),
            tick_size: 0.25,
            point_value: 5.0,
            commission_per_side: 0.62,
            slippage_ticks: 1,
        }
    }

    pub fn mnq() -> Self {
        Self {
            symbol: "MNQ".to_string(),
            tick_size: 0.25,
            point_value: 2.0,
            commission_per_side: 0.62,
            slippage_ticks: 1,
        }
    }

    #[inline]
    pub fn tick_value(&self) -> f64 {
        self.tick_size * self.point_value
    }

    #[inline]
    pub fn round_to_tick(&self, price: f64) -> f64 {
        if self.tick_size <= 0.0 {
            return price;
        }
        (price / self.tick_size).round() * self.tick_size
    }
}
