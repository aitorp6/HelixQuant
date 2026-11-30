pub mod csv_loader;
pub mod synthetic;

use crate::error::{GeneticError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct MarketData {
    pub symbol: String,
    pub timeframe_minutes: u32,
    pub timestamps: Vec<i64>,
    pub day_index: Vec<u32>,
    pub minutes_of_day: Vec<u16>,
    pub day_of_week: Vec<u8>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct DataSplits {
    pub train: MarketData,
    pub val: Option<MarketData>,
    pub test: MarketData,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct WfWindow {
    pub fold: usize,
    pub train_start: usize,
    pub train_end: usize,
    pub test_start: usize,
    pub test_end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsvSummary {
    pub symbol: String,
    pub rows: usize,
    pub timeframe_minutes: u32,
    pub first_timestamp: i64,
    pub last_timestamp: i64,
    pub trading_days: u32,
}

impl MarketData {
    pub fn len(&self) -> usize {
        self.close.len()
    }

    pub fn is_empty(&self) -> bool {
        self.close.is_empty()
    }

    pub fn summary(&self) -> CsvSummary {
        let first_timestamp = self.timestamps.first().copied().unwrap_or(0);
        let last_timestamp = self.timestamps.last().copied().unwrap_or(0);
        let trading_days = self.day_index.last().map(|d| d + 1).unwrap_or(0);
        CsvSummary {
            symbol: self.symbol.clone(),
            rows: self.len(),
            timeframe_minutes: self.timeframe_minutes,
            first_timestamp,
            last_timestamp,
            trading_days,
        }
    }

    pub fn slice(&self, start: usize, end: usize) -> Result<MarketData> {
        if start > end || end > self.len() {
            return Err(GeneticError::InvalidData(format!(
                "Invalid slice range {start}..{end} for len {}",
                self.len()
            )));
        }
        if start == end {
            return Err(GeneticError::InvalidData(
                "Slice cannot be empty".to_string(),
            ));
        }

        let base_day = self.day_index[start];
        let day_index = self.day_index[start..end]
            .iter()
            .map(|&d| d - base_day)
            .collect();

        Ok(MarketData {
            symbol: self.symbol.clone(),
            timeframe_minutes: self.timeframe_minutes,
            timestamps: self.timestamps[start..end].to_vec(),
            day_index,
            minutes_of_day: self.minutes_of_day[start..end].to_vec(),
            day_of_week: self.day_of_week[start..end].to_vec(),
            open: self.open[start..end].to_vec(),
            high: self.high[start..end].to_vec(),
            low: self.low[start..end].to_vec(),
            close: self.close[start..end].to_vec(),
            volume: self.volume[start..end].to_vec(),
        })
    }

    pub fn split_chronological(&self, train_pct: f64, val_pct: f64) -> Result<DataSplits> {
        if train_pct <= 0.0 || val_pct < 0.0 || train_pct + val_pct >= 1.0 {
            return Err(GeneticError::InvalidConfig(format!(
                "Invalid split percentages: train={train_pct}, val={val_pct}"
            )));
        }
        let n = self.len();
        if n < 10 {
            return Err(GeneticError::InvalidData(
                "Dataset too small to split".to_string(),
            ));
        }
        let train_end = ((n as f64) * train_pct).round() as usize;
        let val_end = if val_pct > 0.0 {
            ((n as f64) * (train_pct + val_pct)).round() as usize
        } else {
            train_end
        };
        if train_end == 0 || val_end >= n || (val_pct > 0.0 && val_end <= train_end) {
            return Err(GeneticError::InvalidData(
                "Split boundaries produce empty partition".to_string(),
            ));
        }
        let train = self.slice(0, train_end)?;
        let val = if val_pct > 0.0 {
            Some(self.slice(train_end, val_end)?)
        } else {
            None
        };
        let test = self.slice(val_end, n)?;
        Ok(DataSplits { train, val, test })
    }

    pub fn walk_forward_windows(
        &self,
        n_splits: usize,
        train_bars: usize,
        test_bars: usize,
        anchored: bool,
    ) -> Result<Vec<WfWindow>> {
        if n_splits == 0 || train_bars == 0 || test_bars == 0 {
            return Err(GeneticError::InvalidConfig(
                "n_splits, train_bars and test_bars must be > 0".to_string(),
            ));
        }
        let needed = train_bars + n_splits * test_bars;
        if needed > self.len() {
            return Err(GeneticError::InvalidData(format!(
                "Walk-forward needs {needed} bars, dataset has {}",
                self.len()
            )));
        }
        let mut windows = Vec::with_capacity(n_splits);
        for fold in 0..n_splits {
            let test_start = train_bars + fold * test_bars;
            let test_end = test_start + test_bars;
            let train_start = if anchored { 0 } else { test_start - train_bars };
            windows.push(WfWindow {
                fold,
                train_start,
                train_end: test_start,
                test_start,
                test_end,
            });
        }
        Ok(windows)
    }

    pub fn from_bars(
        symbol: impl Into<String>,
        timeframe_minutes: u32,
        bars: Vec<(i64, u32, u16, u8, f64, f64, f64, f64, f64)>,
    ) -> Result<Self> {
        let n = bars.len();
        if n == 0 {
            return Err(GeneticError::InvalidData("Empty bars".to_string()));
        }
        let mut timestamps = Vec::with_capacity(n);
        let mut day_index = Vec::with_capacity(n);
        let mut minutes_of_day = Vec::with_capacity(n);
        let mut day_of_week = Vec::with_capacity(n);
        let mut open = Vec::with_capacity(n);
        let mut high = Vec::with_capacity(n);
        let mut low = Vec::with_capacity(n);
        let mut close = Vec::with_capacity(n);
        let mut volume = Vec::with_capacity(n);

        for (ts, di, mod_, dow, o, h, l, c, v) in bars {
            timestamps.push(ts);
            day_index.push(di);
            minutes_of_day.push(mod_);
            day_of_week.push(dow);
            open.push(o);
            high.push(h);
            low.push(l);
            close.push(c);
            volume.push(v);
        }

        Ok(Self {
            symbol: symbol.into(),
            timeframe_minutes,
            timestamps,
            day_index,
            minutes_of_day,
            day_of_week,
            open,
            high,
            low,
            close,
            volume,
        })
    }
}
