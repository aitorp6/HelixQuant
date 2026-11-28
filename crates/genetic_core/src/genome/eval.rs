use crate::data::MarketData;
use crate::error::Result;
use crate::genome::ast::{BoolExpr, CmpOp, CrossDir, Operand, SeriesRef};
use crate::genome::bitset::BitSeries;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use std::sync::Arc;

fn get_series(
    s: &SeriesRef,
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
) -> Result<Arc<Vec<f64>>> {
    cache.get_or_compute(data, registry, &s.indicator, &s.params)
}

#[inline]
fn val_at(series: &[f64], idx: usize, shift: u8) -> Option<f64> {
    let sh = shift as usize;
    if idx < sh {
        return None;
    }
    let v = series[idx - sh];
    if v.is_finite() { Some(v) } else { None }
}

pub fn eval_bool_expr(
    expr: &BoolExpr,
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
) -> Result<BitSeries> {
    let n = data.len();
    match expr {
        BoolExpr::And(a, b) => {
            let ba = eval_bool_expr(a, data, cache, registry)?;
            let bb = eval_bool_expr(b, data, cache, registry)?;
            Ok(ba.bit_and(&bb))
        }
        BoolExpr::Or(a, b) => {
            let ba = eval_bool_expr(a, data, cache, registry)?;
            let bb = eval_bool_expr(b, data, cache, registry)?;
            Ok(ba.bit_or(&bb))
        }
        BoolExpr::Not(a) => {
            let ba = eval_bool_expr(a, data, cache, registry)?;
            Ok(ba.bit_not())
        }
        BoolExpr::Cmp { left, op, right } => {
            let ls = get_series(left, data, cache, registry)?;
            let mut bits = BitSeries::zeros(n);
            match right {
                Operand::Series(rs_ref) => {
                    let rs = get_series(rs_ref, data, cache, registry)?;
                    let start = (left.shift as usize).max(rs_ref.shift as usize);
                    for i in start..n {
                        if let (Some(lv), Some(rv)) =
                            (val_at(&ls, i, left.shift), val_at(&rs, i, rs_ref.shift))
                        {
                            let ok = match op {
                                CmpOp::Gt => lv > rv,
                                CmpOp::Lt => lv < rv,
                            };
                            if ok {
                                bits.set(i);
                            }
                        }
                    }
                }
                Operand::Const(c) => {
                    let start = left.shift as usize;
                    for i in start..n {
                        if let Some(lv) = val_at(&ls, i, left.shift) {
                            let ok = match op {
                                CmpOp::Gt => lv > *c,
                                CmpOp::Lt => lv < *c,
                            };
                            if ok {
                                bits.set(i);
                            }
                        }
                    }
                }
            }
            Ok(bits)
        }
        BoolExpr::Cross { left, dir, right } => {
            let ls = get_series(left, data, cache, registry)?;
            let mut bits = BitSeries::zeros(n);
            match right {
                Operand::Series(rs_ref) => {
                    let rs = get_series(rs_ref, data, cache, registry)?;
                    let start = (left.shift as usize).max(rs_ref.shift as usize) + 1;
                    for i in start..n {
                        if let (Some(l_prev), Some(r_prev), Some(l_cur), Some(r_cur)) = (
                            val_at(&ls, i - 1, left.shift),
                            val_at(&rs, i - 1, rs_ref.shift),
                            val_at(&ls, i, left.shift),
                            val_at(&rs, i, rs_ref.shift),
                        ) {
                            let ok = match dir {
                                CrossDir::Above => l_prev <= r_prev && l_cur > r_cur,
                                CrossDir::Below => l_prev >= r_prev && l_cur < r_cur,
                            };
                            if ok {
                                bits.set(i);
                            }
                        }
                    }
                }
                Operand::Const(c) => {
                    let start = (left.shift as usize) + 1;
                    for i in start..n {
                        if let (Some(l_prev), Some(l_cur)) =
                            (val_at(&ls, i - 1, left.shift), val_at(&ls, i, left.shift))
                        {
                            let ok = match dir {
                                CrossDir::Above => l_prev <= *c && l_cur > *c,
                                CrossDir::Below => l_prev >= *c && l_cur < *c,
                            };
                            if ok {
                                bits.set(i);
                            }
                        }
                    }
                }
            }
            Ok(bits)
        }
        BoolExpr::Rising { series, bars } => {
            let s = get_series(series, data, cache, registry)?;
            let mut bits = BitSeries::zeros(n);
            let b = (*bars).max(1) as usize;
            let start = (series.shift as usize) + b;
            for i in start..n {
                let mut ok = true;
                for k in 0..b {
                    match (
                        val_at(&s, i - k, series.shift),
                        val_at(&s, i - k - 1, series.shift),
                    ) {
                        (Some(cur), Some(prev)) if cur > prev => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    bits.set(i);
                }
            }
            Ok(bits)
        }
        BoolExpr::Falling { series, bars } => {
            let s = get_series(series, data, cache, registry)?;
            let mut bits = BitSeries::zeros(n);
            let b = (*bars).max(1) as usize;
            let start = (series.shift as usize) + b;
            for i in start..n {
                let mut ok = true;
                for k in 0..b {
                    match (
                        val_at(&s, i - k, series.shift),
                        val_at(&s, i - k - 1, series.shift),
                    ) {
                        (Some(cur), Some(prev)) if cur < prev => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    bits.set(i);
                }
            }
            Ok(bits)
        }
    }
}
