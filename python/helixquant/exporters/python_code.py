from __future__ import annotations

import pprint
from typing import Any

from helixquant.exporters.base import BaseExporter, register_exporter

_PY_INDICATORS_RUNTIME = '''
import argparse
import json
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd


def compute_sma(src: np.ndarray, period: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out
    s = 0.0
    nans = 0
    for i in range(period):
        if math.isnan(src[i]):
            nans += 1
        else:
            s += src[i]
    if nans == 0:
        out[period - 1] = s / period
    for i in range(period, n):
        old, cur = src[i - period], src[i]
        if math.isnan(old):
            nans -= 1
        else:
            s -= old
        if math.isnan(cur):
            nans += 1
        else:
            s += cur
        if nans == 0:
            out[i] = s / period
    return out


def compute_ema(src: np.ndarray, period: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0:
        return out
    run = 0
    start_idx = None
    for i, v in enumerate(src):
        if math.isnan(v):
            run = 0
        else:
            run += 1
            if run == period:
                start_idx = i
                break
    if start_idx is None:
        return out
    prev = float(np.sum(src[start_idx + 1 - period : start_idx + 1])) / period
    out[start_idx] = prev
    alpha = 2.0 / (period + 1.0)
    for i in range(start_idx + 1, n):
        v = src[i]
        if math.isnan(v):
            out[i] = np.nan
        else:
            prev = v * alpha + prev * (1.0 - alpha)
            out[i] = prev
    return out


def compute_wma(src: np.ndarray, period: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out
    denom = period * (period + 1) / 2.0
    weights = np.arange(1, period + 1, dtype=np.float64)
    for i in range(period - 1, n):
        win = src[i + 1 - period : i + 1]
        if not np.isnan(win).any():
            out[i] = float(np.dot(win, weights)) / denom
    return out


def compute_rsi(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n <= period:
        return out
    p = float(period)
    sg, sl = 0.0, 0.0
    for i in range(1, period + 1):
        d = close[i] - close[i - 1]
        if d > 0:
            sg += d
        else:
            sl -= d
    ag, al = sg / p, sl / p
    out[period] = (50.0 if ag == 0 else 100.0) if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period + 1, n):
        d = close[i] - close[i - 1]
        g = d if d > 0 else 0.0
        l = -d if d < 0 else 0.0
        ag = (ag * (p - 1.0) + g) / p
        al = (al * (p - 1.0) + l) / p
        out[i] = (50.0 if ag == 0 else 100.0) if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    p = float(period)
    atr = float(np.sum(tr[:period])) / p
    out[period - 1] = atr
    for i in range(period, n):
        atr = (atr * (p - 1.0) + tr[i]) / p
        out[i] = atr
    return out


def compute_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < 2 * period:
        return out
    p = float(period)
    tr_s = dm_p_s = dm_m_s = 0.0
    dx = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        tr = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        dm_p = up if (up > dn and up > 0) else 0.0
        dm_m = dn if (dn > up and dn > 0) else 0.0
        if i <= period:
            tr_s += tr
            dm_p_s += dm_p
            dm_m_s += dm_m
            if i == period:
                if tr_s > 0:
                    di_p, di_m = 100.0 * dm_p_s / tr_s, 100.0 * dm_m_s / tr_s
                    dx[i] = 100.0 * abs(di_p - di_m) / (di_p + di_m) if (di_p + di_m) > 0 else 0.0
                else:
                    dx[i] = 0.0
        else:
            tr_s = tr_s - (tr_s / p) + tr
            dm_p_s = dm_p_s - (dm_p_s / p) + dm_p
            dm_m_s = dm_m_s - (dm_m_s / p) + dm_m
            if tr_s > 0:
                di_p, di_m = 100.0 * dm_p_s / tr_s, 100.0 * dm_m_s / tr_s
                dx[i] = 100.0 * abs(di_p - di_m) / (di_p + di_m) if (di_p + di_m) > 0 else 0.0
            else:
                dx[i] = 0.0
    first_adx = 2 * period - 1
    adx = float(np.sum(dx[period : first_adx + 1])) / p
    out[first_adx] = adx
    for i in range(first_adx + 1, n):
        adx = (adx * (p - 1.0) + dx[i]) / p
        out[i] = adx
    return out


def compute_bb(close: np.ndarray, period: int, mult: float):
    n = len(close)
    upper = np.full(n, np.nan, dtype=np.float64)
    mid = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return upper, mid, lower
    p = float(period)
    s = float(np.sum(close[:period]))
    sq = float(np.sum(close[:period] ** 2))
    for i in range(period - 1, n):
        if i >= period:
            old, cur = close[i - period], close[i]
            s += cur - old
            sq += cur * cur - old * old
        m = s / p
        sd = math.sqrt(max(0.0, (sq / p) - m * m))
        mid[i] = m
        upper[i] = m + mult * sd
        lower[i] = m - mult * sd
    return upper, mid, lower


def compute_series(df: pd.DataFrame, day_idx: np.ndarray, name: str, params: list[float]) -> np.ndarray:
    o = df["Open"].to_numpy(dtype=np.float64)
    h = df["High"].to_numpy(dtype=np.float64)
    l = df["Low"].to_numpy(dtype=np.float64)
    c = df["Close"].to_numpy(dtype=np.float64)
    v = df["Volume"].to_numpy(dtype=np.float64)
    n = len(c)

    if name == "Open": return o
    if name == "High": return h
    if name == "Low": return l
    if name == "Close": return c
    if name == "Volume": return v
    if name == "BarRange": return h - l
    if name == "SMA": return compute_sma(c, round(params[0]))
    if name == "EMA": return compute_ema(c, round(params[0]))
    if name == "WMA": return compute_wma(c, round(params[0]))
    if name == "RSI": return compute_rsi(c, round(params[0]))
    if name == "ATR": return compute_atr(h, l, c, round(params[0]))
    if name == "ATRSMA": return compute_sma(compute_atr(h, l, c, round(params[0])), round(params[1]))
    if name == "ADX": return compute_adx(h, l, c, round(params[0]))
    if name in ("BBUpper", "BBMid", "BBLower", "BBWidth"):
        u, m, lo = compute_bb(c, round(params[0]), float(params[1]))
        if name == "BBUpper": return u
        if name == "BBMid": return m
        if name == "BBLower": return lo
        out = np.full(n, np.nan, dtype=np.float64)
        valid = (~np.isnan(u)) & (~np.isnan(m)) & (~np.isnan(lo)) & (np.abs(m) >= 1e-12)
        out[valid] = (u[valid] - lo[valid]) / m[valid]
        return out
    if name in ("KeltnerUpper", "KeltnerLower"):
        p = round(params[0])
        mult = float(params[1])
        ema = compute_ema(c, p)
        atr = compute_atr(h, l, c, p)
        return ema + mult * atr if name == "KeltnerUpper" else ema - mult * atr
    if name == "DonchianHigh":
        p = round(params[0])
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p - 1, n): out[i] = np.max(h[i + 1 - p : i + 1])
        return out
    if name == "DonchianLow":
        p = round(params[0])
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p - 1, n): out[i] = np.min(l[i + 1 - p : i + 1])
        return out
    if name in ("MACDLine", "MACDSignal", "MACDHist"):
        line = compute_ema(c, round(params[0])) - compute_ema(c, round(params[1]))
        sig = compute_ema(line, round(params[2]))
        if name == "MACDLine": return line
        if name == "MACDSignal": return sig
        return line - sig
    if name in ("StochK", "StochD"):
        kp, dp = round(params[0]), round(params[1])
        k = np.full(n, np.nan, dtype=np.float64)
        for i in range(kp - 1, n):
            hh = np.max(h[i + 1 - kp : i + 1])
            ll = np.min(l[i + 1 - kp : i + 1])
            rng = hh - ll
            k[i] = 100.0 * (c[i] - ll) / rng if rng > 0 else 50.0
        return k if name == "StochK" else compute_sma(k, dp)
    if name == "ROC":
        p = round(params[0])
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p, n):
            if abs(c[i - p]) > 1e-12:
                out[i] = 100.0 * (c[i] - c[i - p]) / c[i - p]
        return out
    if name == "CCI":
        p = round(params[0])
        tp = (h + l + c) / 3.0
        sma = compute_sma(tp, p)
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p - 1, n):
            m = sma[i]
            dev = float(np.mean(np.abs(tp[i + 1 - p : i + 1] - m)))
            out[i] = (tp[i] - m) / (0.015 * dev) if dev > 1e-12 else 0.0
        return out
    if name == "VWAP":
        out = np.full(n, np.nan, dtype=np.float64)
        cum_pv = cum_v = 0.0
        prev_d = -1
        for i in range(n):
            if day_idx[i] != prev_d:
                cum_pv = cum_v = 0.0
                prev_d = int(day_idx[i])
            tp = (h[i] + l[i] + c[i]) / 3.0
            cum_pv += tp * v[i]
            cum_v += v[i]
            out[i] = cum_pv / cum_v if cum_v > 0 else tp
        return out
    if name in ("PrevSessionHigh", "PrevSessionLow"):
        out = np.full(n, np.nan, dtype=np.float64)
        prev_d = int(day_idx[0])
        cur_ext = h[0] if name == "PrevSessionHigh" else l[0]
        prev_ext = np.nan
        for i in range(n):
            if day_idx[i] != prev_d:
                prev_ext = cur_ext
                cur_ext = h[i] if name == "PrevSessionHigh" else l[i]
                prev_d = int(day_idx[i])
            else:
                if name == "PrevSessionHigh" and h[i] > cur_ext:
                    cur_ext = h[i]
                elif name == "PrevSessionLow" and l[i] < cur_ext:
                    cur_ext = l[i]
            out[i] = prev_ext
        return out
    if name == "VolumeSMA":
        return compute_sma(v, round(params[0]))
    if name == "ZScoreClose":
        p = round(params[0])
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p - 1, n):
            win = c[i + 1 - p : i + 1]
            m = float(np.mean(win))
            sd = float(np.std(win))
            out[i] = (c[i] - m) / sd if sd > 1e-12 else 0.0
        return out
    if name == "PPO":
        ef = compute_ema(c, round(params[0]))
        es = compute_ema(c, round(params[1]))
        out = np.full(n, np.nan, dtype=np.float64)
        valid = (~np.isnan(ef)) & (~np.isnan(es)) & (np.abs(es) > 1e-12)
        out[valid] = 100.0 * (ef[valid] - es[valid]) / es[valid]
        return out
    if name == "ATRPct":
        atr = compute_atr(h, l, c, round(params[0]))
        out = np.full(n, np.nan, dtype=np.float64)
        valid = (~np.isnan(atr)) & (np.abs(c) > 1e-12)
        out[valid] = 100.0 * atr[valid] / c[valid]
        return out
    if name in ("DIPlus", "DIMinus"):
        p = round(params[0])
        di_p = np.full(n, np.nan, dtype=np.float64)
        di_m = np.full(n, np.nan, dtype=np.float64)
        if p > 0 and n > p:
            pf = float(p)
            tr_s = dm_p_s = dm_m_s = 0.0
            for i in range(1, n):
                tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
                up = h[i] - h[i - 1]
                dn = l[i - 1] - l[i]
                dm_p = up if (up > dn and up > 0) else 0.0
                dm_m = dn if (dn > up and dn > 0) else 0.0
                if i <= p:
                    tr_s += tr
                    dm_p_s += dm_p
                    dm_m_s += dm_m
                    if i == p:
                        di_p[i] = (100.0 * dm_p_s / tr_s) if tr_s > 0 else 0.0
                        di_m[i] = (100.0 * dm_m_s / tr_s) if tr_s > 0 else 0.0
                else:
                    tr_s = tr_s - (tr_s / pf) + tr
                    dm_p_s = dm_p_s - (dm_p_s / pf) + dm_p
                    dm_m_s = dm_m_s - (dm_m_s / pf) + dm_m
                    di_p[i] = (100.0 * dm_p_s / tr_s) if tr_s > 0 else 0.0
                    di_m[i] = (100.0 * dm_m_s / tr_s) if tr_s > 0 else 0.0
        return di_p if name == "DIPlus" else di_m
    if name == "MFI":
        p = round(params[0])
        out = np.full(n, np.nan, dtype=np.float64)
        if p > 0 and n > p:
            tp = (h + l + c) / 3.0
            raw_mf = tp * v
            for i in range(p, n):
                pos = neg = 0.0
                for j in range(i + 1 - p, i + 1):
                    if tp[j] > tp[j - 1]:
                        pos += raw_mf[j]
                    elif tp[j] < tp[j - 1]:
                        neg += raw_mf[j]
                out[i] = (50.0 if pos == 0 else 100.0) if neg == 0 else 100.0 - 100.0 / (1.0 + pos / neg)
        return out
    if name == "Supertrend":
        p, mult = round(params[0]), float(params[1])
        out = np.full(n, np.nan, dtype=np.float64)
        if p > 0 and n >= p:
            atr = compute_atr(h, l, c, p)
            prev_u = prev_l = np.nan
            d = 1
            for i in range(p - 1, n):
                if math.isnan(atr[i]):
                    continue
                hl2 = 0.5 * (h[i] + l[i])
                bu = hl2 + mult * atr[i]
                bl = hl2 - mult * atr[i]
                if math.isnan(prev_u):
                    prev_u, prev_l = bu, bl
                    d = 1 if c[i] >= hl2 else -1
                else:
                    fu = bu if (bu < prev_u or c[i - 1] > prev_u) else prev_u
                    fl = bl if (bl > prev_l or c[i - 1] < prev_l) else prev_l
                    if d == 1 and c[i] < fl:
                        d = -1
                    elif d == -1 and c[i] > fu:
                        d = 1
                    prev_u, prev_l = fu, fl
                out[i] = prev_l if d == 1 else prev_u
        return out
    if name == "RelativeVolume":
        vsma = compute_sma(v, round(params[0]))
        out = np.full(n, np.nan, dtype=np.float64)
        valid = (~np.isnan(vsma)) & (vsma > 1e-12)
        out[valid] = v[valid] / vsma[valid]
        return out
    if name == "HighestPrev":
        p = round(params[0])
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p, n):
            out[i] = float(np.max(h[i - p : i]))
        return out
    if name == "LowestPrev":
        p = round(params[0])
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p, n):
            out[i] = float(np.min(l[i - p : i]))
        return out
    if name == "HMA":
        p = max(2, round(params[0]))
        half = max(1, p // 2)
        sqrt_p = max(1, int(math.floor(math.sqrt(p))))
        wma_h = compute_wma(c, half)
        wma_f = compute_wma(c, p)
        diff = np.where(np.isnan(wma_h) | np.isnan(wma_f), np.nan, 2.0 * wma_h - wma_f)
        return compute_wma(diff, sqrt_p)
    if name == "KAMA":
        p = max(1, round(params[0]))
        out = np.full(n, np.nan, dtype=np.float64)
        if n > p:
            fast_sc, slow_sc = 2.0 / 3.0, 2.0 / 31.0
            prev = float(c[p - 1])
            out[p - 1] = prev
            for i in range(p, n):
                change = abs(float(c[i] - c[i - p]))
                vol = float(np.sum(np.abs(np.diff(c[i - p : i + 1]))))
                er = change / vol if vol > 1e-12 else 0.0
                sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
                prev = prev + sc * (float(c[i]) - prev)
                out[i] = prev
        return out
    if name == "ParabolicSAR":
        step = max(0.005, float(params[0]))
        max_af = max(step, float(params[1]))
        out = np.full(n, np.nan, dtype=np.float64)
        if n >= 2:
            is_long = c[1] >= c[0]
            sar = float(l[0] if is_long else h[0])
            ep = float(h[1] if is_long else l[1])
            af = step
            out[1] = sar
            for i in range(2, n):
                sar = sar + af * (ep - sar)
                if is_long:
                    sar = min(sar, float(l[i - 1]), float(l[i - 2]))
                    if l[i] < sar:
                        is_long = False
                        sar = ep
                        ep = float(l[i])
                        af = step
                    elif h[i] > ep:
                        ep = float(h[i])
                        af = min(af + step, max_af)
                else:
                    sar = max(sar, float(h[i - 1]), float(h[i - 2]))
                    if h[i] > sar:
                        is_long = True
                        sar = ep
                        ep = float(h[i])
                        af = step
                    elif l[i] < ep:
                        ep = float(l[i])
                        af = min(af + step, max_af)
                out[i] = sar
        return out
    if name in ("VWAPUpper", "VWAPLower"):
        mult = float(params[0])
        upper = name == "VWAPUpper"
        out = np.full(n, np.nan, dtype=np.float64)
        cum_pv = cum_pv2 = cum_v = 0.0
        prev_d = -1
        for i in range(n):
            if day_idx[i] != prev_d:
                cum_pv = cum_pv2 = cum_v = 0.0
                prev_d = int(day_idx[i])
            tp = (h[i] + l[i] + c[i]) / 3.0
            vol = max(0.0, float(v[i]))
            cum_pv += tp * vol
            cum_pv2 += tp * tp * vol
            cum_v += vol
            if cum_v > 0.0:
                vw = cum_pv / cum_v
                sd = math.sqrt(max(0.0, cum_pv2 / cum_v - vw * vw))
                out[i] = vw + mult * sd if upper else vw - mult * sd
            else:
                out[i] = tp
        return out
    if name == "WilliamsR":
        p = max(1, round(params[0]))
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p - 1, n):
            hh = float(np.max(h[i + 1 - p : i + 1]))
            ll = float(np.min(l[i + 1 - p : i + 1]))
            span = hh - ll
            out[i] = -100.0 * (hh - float(c[i])) / span if span > 1e-12 else -50.0
        return out
    if name == "ChaikinVolatility":
        ep, rp = max(1, round(params[0])), max(1, round(params[1]))
        ema_hl = compute_ema(h - l, ep)
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(rp, n):
            if not math.isnan(ema_hl[i]) and not math.isnan(ema_hl[i - rp]) and abs(ema_hl[i - rp]) > 1e-12:
                out[i] = 100.0 * (ema_hl[i] - ema_hl[i - rp]) / ema_hl[i - rp]
        return out
    if name == "SqueezeMomentum":
        p = max(2, round(params[0]))
        sma = compute_sma(c, p)
        delta = np.full(n, np.nan, dtype=np.float64)
        for i in range(p - 1, n):
            if math.isnan(sma[i]):
                continue
            hh = float(np.max(h[i + 1 - p : i + 1]))
            ll = float(np.min(l[i + 1 - p : i + 1]))
            delta[i] = float(c[i]) - 0.5 * (0.5 * (hh + ll) + float(sma[i]))
        out = np.full(n, np.nan, dtype=np.float64)
        pf = float(p)
        sum_x = pf * (pf - 1.0) * 0.5
        sum_x2 = pf * (pf - 1.0) * (2.0 * pf - 1.0) / 6.0
        denom = pf * sum_x2 - sum_x * sum_x
        if abs(denom) >= 1e-12:
            for i in range(p - 1, n):
                seg = delta[i + 1 - p : i + 1]
                if np.any(np.isnan(seg)):
                    continue
                sum_y = float(np.sum(seg))
                sum_xy = float(np.dot(np.arange(p, dtype=np.float64), seg))
                slope = (pf * sum_xy - sum_x * sum_y) / denom
                intercept = (sum_y - slope * sum_x) / pf
                out[i] = intercept + slope * (pf - 1.0)
        return out
    if name in ("IchimokuTenkan", "IchimokuKijun"):
        p = max(1, round(params[0]))
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(p - 1, n):
            out[i] = 0.5 * (float(np.max(h[i + 1 - p : i + 1])) + float(np.min(l[i + 1 - p : i + 1])))
        return out
    if name == "BullishEngulfing":
        out = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1] and (c[i] - o[i]) > (o[i - 1] - c[i - 1]):
                out[i] = 1.0
        return out
    if name == "BearishEngulfing":
        out = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1] and (o[i] - c[i]) > (c[i - 1] - o[i - 1]):
                out[i] = 1.0
        return out
    if name == "Hammer":
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            rng = float(h[i] - l[i])
            if rng <= 1e-12: continue
            bhi, blo = max(float(o[i]), float(c[i])), min(float(o[i]), float(c[i]))
            body = bhi - blo
            if (blo - float(l[i])) >= 2.0 * max(body, rng * 0.05) and (float(h[i]) - bhi) <= 0.15 * rng and (bhi - float(l[i])) >= 0.65 * rng:
                out[i] = 1.0
        return out
    if name == "ShootingStar":
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            rng = float(h[i] - l[i])
            if rng <= 1e-12: continue
            bhi, blo = max(float(o[i]), float(c[i])), min(float(o[i]), float(c[i]))
            body = bhi - blo
            if (float(h[i]) - bhi) >= 2.0 * max(body, rng * 0.05) and (blo - float(l[i])) <= 0.15 * rng and (float(h[i]) - blo) >= 0.65 * rng:
                out[i] = 1.0
        return out
    if name == "Doji":
        out = np.zeros(n, dtype=np.float64)
        rng = h - l
        valid = (rng > 1e-12) & (np.abs(c - o) <= 0.10 * rng)
        out[valid] = 1.0
        return out
    if name == "InsideBar":
        out = np.zeros(n, dtype=np.float64)
        if n > 1:
            out[1:] = np.where((h[1:] <= h[:-1]) & (l[1:] >= l[:-1]), 1.0, 0.0)
        return out
    if name == "OutsideBar":
        out = np.zeros(n, dtype=np.float64)
        if n > 1:
            out[1:] = np.where((h[1:] > h[:-1]) & (l[1:] < l[:-1]), 1.0, 0.0)
        return out
    if name == "BullishThreeBarReversal":
        out = np.zeros(n, dtype=np.float64)
        if n > 2:
            out[2:] = np.where((l[1:-1] < l[:-2]) & (l[1:-1] < l[2:]) & (c[2:] > h[1:-1]), 1.0, 0.0)
        return out
    if name == "BearishThreeBarReversal":
        out = np.zeros(n, dtype=np.float64)
        if n > 2:
            out[2:] = np.where((h[1:-1] > h[:-2]) & (h[1:-1] > h[2:]) & (c[2:] < l[1:-1]), 1.0, 0.0)
        return out
    if name == "SessionGapUp":
        out = np.zeros(n, dtype=np.float64)
        if n > 1:
            out[1:] = np.where((day_idx[1:] != day_idx[:-1]) & (o[1:] > c[:-1]), 1.0, 0.0)
        return out
    if name == "SessionGapDown":
        out = np.zeros(n, dtype=np.float64)
        if n > 1:
            out[1:] = np.where((day_idx[1:] != day_idx[:-1]) & (o[1:] < c[:-1]), 1.0, 0.0)
        return out
    raise ValueError(f"Unsupported indicator: {name}")


def shift_series(arr: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return arr
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if shift < len(arr):
        out[shift:] = arr[:-shift]
    return out


def eval_expr(expr: dict, df: pd.DataFrame, day_idx: np.ndarray, cache: dict) -> np.ndarray:
    def _get(ref: dict) -> np.ndarray:
        key = (ref["indicator"], tuple(round(float(x) * 1000) for x in ref.get("params") or []))
        if key not in cache:
            cache[key] = compute_series(df, day_idx, ref["indicator"], ref.get("params") or [])
        return shift_series(cache[key], int(ref.get("shift") or 0))

    n = len(df)
    if "And" in expr:
        a, b = expr["And"]
        return eval_expr(a, df, day_idx, cache) & eval_expr(b, df, day_idx, cache)
    if "Or" in expr:
        a, b = expr["Or"]
        return eval_expr(a, df, day_idx, cache) | eval_expr(b, df, day_idx, cache)
    if "Not" in expr:
        return ~eval_expr(expr["Not"], df, day_idx, cache)
    if "Cmp" in expr:
        node = expr["Cmp"]
        ls = _get(node["left"])
        op = node["op"]
        right = node["right"]
        if "Series" in right:
            rs = _get(right["Series"])
            valid = (~np.isnan(ls)) & (~np.isnan(rs))
            res = np.zeros(n, dtype=bool)
            res[valid] = (ls[valid] > rs[valid]) if op == "Gt" else (ls[valid] < rs[valid])
            return res
        c_val = float(right["Const"])
        valid = ~np.isnan(ls)
        res = np.zeros(n, dtype=bool)
        res[valid] = (ls[valid] > c_val) if op == "Gt" else (ls[valid] < c_val)
        return res
    if "Cross" in expr:
        node = expr["Cross"]
        ls = _get(node["left"])
        d = node["dir"]
        right = node["right"]
        res = np.zeros(n, dtype=bool)
        if "Series" in right:
            rs = _get(right["Series"])
            l0, l1 = ls[1:], ls[:-1]
            r0, r1 = rs[1:], rs[:-1]
            valid = (~np.isnan(l0)) & (~np.isnan(l1)) & (~np.isnan(r0)) & (~np.isnan(r1))
            cond = (l1 <= r1) & (l0 > r0) if d == "Above" else (l1 >= r1) & (l0 < r0)
            res[1:] = valid & cond
        else:
            c_val = float(right["Const"])
            l0, l1 = ls[1:], ls[:-1]
            valid = (~np.isnan(l0)) & (~np.isnan(l1))
            cond = (l1 <= c_val) & (l0 > c_val) if d == "Above" else (l1 >= c_val) & (l0 < c_val)
            res[1:] = valid & cond
        return res
    if "Rising" in expr or "Falling" in expr:
        key = "Rising" if "Rising" in expr else "Falling"
        node = expr[key]
        s = _get(node["series"])
        bars = max(1, int(node["bars"]))
        res = np.ones(n, dtype=bool)
        res[:bars] = False
        for k in range(bars):
            cur = s[bars - k : n - k]
            prv = s[bars - k - 1 : n - k - 1]
            valid = (~np.isnan(cur)) & (~np.isnan(prv))
            step = (cur > prv) if key == "Rising" else (cur < prv)
            res[bars:] &= (valid & step)
        return res
    raise ValueError(f"Unknown expr node: {expr}")


def round_tick(price: float, tick: float) -> float:
    return round(price / tick) * tick if tick > 0 else price


def spec_distance(spec, bar_idx: int, atr_series, tick: float, sl_dist_for_rr):
    if spec == "None" or spec is None:
        return None
    if "Ticks" in spec:
        return spec["Ticks"] * tick
    if "AtrMultiple" in spec:
        atr = atr_series[bar_idx]
        if math.isfinite(atr) and atr > 0:
            return max(1.0, round((atr * spec["AtrMultiple"]["mult"]) / tick)) * tick
        return None
    if "RrMultiple" in spec and sl_dist_for_rr is not None:
        return max(1.0, round((sl_dist_for_rr * spec["RrMultiple"]) / tick)) * tick
    return None


def run_strategy(df: pd.DataFrame, start_idx: int = 0, end_idx: int | None = None) -> dict:
    if end_idx is not None or start_idx > 0:
        df = df.iloc[start_idx:end_idx].reset_index(drop=True)
    ts = pd.to_datetime(df["Time"])
    mod_arr = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(dtype=np.int32)
    dow_arr = ts.dt.day_of_week.to_numpy(dtype=np.int32)
    dates = ts.dt.date.to_numpy()
    day_idx = np.zeros(len(df), dtype=np.int32)
    for i in range(1, len(dates)):
        day_idx[i] = day_idx[i - 1] + (1 if dates[i] != dates[i - 1] else 0)

    cache = {}
    direction = GENOME["direction"]
    allow_long = direction in ("LongOnly", "LongShort", "LongShortSymmetric")
    allow_short = direction in ("ShortOnly", "LongShort", "LongShortSymmetric")

    entry_long = eval_expr(GENOME["entry_long"], df, day_idx, cache) if (allow_long and GENOME.get("entry_long")) else None
    entry_short = eval_expr(GENOME["entry_short"], df, day_idx, cache) if (allow_short and GENOME.get("entry_short")) else None
    exit_long = eval_expr(GENOME["exit_long"], df, day_idx, cache) if GENOME.get("exit_long") else None
    exit_short = eval_expr(GENOME["exit_short"], df, day_idx, cache) if GENOME.get("exit_short") else None

    risk = GENOME["risk"]
    sess = GENOME["session"]
    def _atr_for(sp):
        if isinstance(sp, dict) and "AtrMultiple" in sp:
            return compute_series(df, day_idx, "ATR", [sp["AtrMultiple"]["period"]])
        return None

    sl_atr = _atr_for(risk.get("stop_loss"))
    tp_atr = _atr_for(risk.get("take_profit"))
    tr_atr = _atr_for(risk.get("trailing_stop"))
    be_atr = _atr_for(risk.get("breakeven_trigger"))

    op = df["Open"].to_numpy(dtype=np.float64)
    hi = df["High"].to_numpy(dtype=np.float64)
    lo = df["Low"].to_numpy(dtype=np.float64)
    cl = df["Close"].to_numpy(dtype=np.float64)

    tick = INSTRUMENT["tick_size"]
    slip = INSTRUMENT["slippage_ticks"] * tick
    mult = INSTRUMENT["point_value"] * CONTRACTS
    comm = 2.0 * INSTRUMENT["commission_per_side"] * CONTRACTS

    equity = INITIAL_CAPITAL
    trades = []
    pos = None
    pending_entry = None
    pending_exit = False
    n = len(df)
    eod_min = sess.get("eod_flat_min")
    max_bars = risk.get("max_bars_in_trade")
    start_m = sess.get("entry_start_min", 0)
    end_m = sess.get("entry_end_min", 1439)
    entry_windows = sess.get("entry_windows") or []
    days_mask = sess.get("allowed_days_mask", 0b01111111)

    def _allows(m: int, d: int) -> bool:
        if (days_mask & (1 << min(d, 6))) == 0:
            return False
        if entry_windows:
            return any((s <= m <= e) if s <= e else (m >= s or m <= e) for s, e in entry_windows)
        return (start_m <= m <= end_m) if start_m <= end_m else (m >= start_m or m <= end_m)

    def _close(p, bar_i, px, reason):
        nonlocal equity
        diff = (px - p["entry_price"]) if p["side"] == "Long" else (p["entry_price"] - px)
        gross = diff * mult
        net = gross - comm
        equity += net
        trades.append({
            "side": p["side"],
            "entry_bar": p["entry_bar"],
            "exit_bar": bar_i,
            "entry_price": p["entry_price"],
            "exit_price": px,
            "net_pnl": net,
            "exit_reason": reason,
        })

    for i in range(n):
        is_eod = eod_min is not None and mod_arr[i] >= eod_min
        if pending_exit:
            pending_exit = False
            if pos is not None:
                px = round_tick(op[i] - slip if pos["side"] == "Long" else op[i] + slip, tick)
                _close(pos, i, px, "SignalExit")
                pos = None

        entered_now = False
        if pending_entry is not None:
            side, sig_bar = pending_entry
            pending_entry = None
            if pos is None and not is_eod:
                epx = round_tick(op[i] + slip if side == "Long" else op[i] - slip, tick)
                sl_d = spec_distance(risk.get("stop_loss"), sig_bar, sl_atr, tick, None)
                tp_d = spec_distance(risk.get("take_profit"), sig_bar, tp_atr, tick, sl_d)
                tr_d = spec_distance(risk.get("trailing_stop"), sig_bar, tr_atr, tick, sl_d)
                be_d = spec_distance(risk.get("breakeven_trigger"), sig_bar, be_atr, tick, sl_d)
                sl_p = round_tick(epx - sl_d if side == "Long" else epx + sl_d, tick) if sl_d is not None else None
                tp_p = round_tick(epx + tp_d if side == "Long" else epx - tp_d, tick) if tp_d is not None else None
                pos = {
                    "side": side, "entry_bar": i, "entry_price": epx,
                    "sl_price": sl_p, "tp_price": tp_p, "trail_dist": tr_d, "be_dist": be_d,
                    "be_armed": False, "trail_moved": False, "best_fav": epx,
                }
                entered_now = True

        if pos is not None:
            closed = False
            if not entered_now and pos["sl_price"] is not None:
                sl = pos["sl_price"]
                gapped = (op[i] <= sl) if pos["side"] == "Long" else (op[i] >= sl)
                if gapped:
                    px = round_tick(op[i] - slip if pos["side"] == "Long" else op[i] + slip, tick)
                    reason = "TrailingStop" if pos["trail_moved"] else ("BreakevenStop" if pos["be_armed"] else "StopLoss")
                    _close(pos, i, px, reason)
                    pos = None
                    closed = True

            if not closed:
                sl, tp = pos["sl_price"], pos["tp_price"]
                hit_sl = sl is not None and ((lo[i] <= sl) if pos["side"] == "Long" else (hi[i] >= sl))
                hit_tp = tp is not None and ((hi[i] >= tp) if pos["side"] == "Long" else (lo[i] <= tp))
                if hit_sl:
                    px = round_tick(sl - slip if pos["side"] == "Long" else sl + slip, tick)
                    reason = "TrailingStop" if pos["trail_moved"] else ("BreakevenStop" if pos["be_armed"] else "StopLoss")
                    _close(pos, i, px, reason)
                    pos = None
                    closed = True
                elif hit_tp:
                    _close(pos, i, round_tick(tp, tick), "TakeProfit")
                    pos = None
                    closed = True

            if not closed and pos is not None:
                if pos["side"] == "Long":
                    pos["best_fav"] = max(pos["best_fav"], hi[i])
                else:
                    pos["best_fav"] = min(pos["best_fav"], lo[i])

                if not pos["be_armed"] and pos["be_dist"] is not None:
                    fav = (pos["best_fav"] - pos["entry_price"]) if pos["side"] == "Long" else (pos["entry_price"] - pos["best_fav"])
                    if fav >= pos["be_dist"]:
                        cur = pos["sl_price"]
                        if cur is None or (pos["entry_price"] > cur if pos["side"] == "Long" else pos["entry_price"] < cur):
                            pos["sl_price"] = pos["entry_price"]
                            pos["be_armed"] = True

                if pos["trail_dist"] is not None:
                    cand = round_tick(pos["best_fav"] - pos["trail_dist"] if pos["side"] == "Long" else pos["best_fav"] + pos["trail_dist"], tick)
                    cur = pos["sl_price"]
                    if cur is None or (cand > cur if pos["side"] == "Long" else cand < cur):
                        pos["sl_price"] = cand
                        pos["trail_moved"] = True

                if is_eod:
                    px = round_tick(cl[i] - slip if pos["side"] == "Long" else cl[i] + slip, tick)
                    _close(pos, i, px, "EodFlat")
                    pos = None
                elif max_bars is not None and (i - pos["entry_bar"] + 1) >= max_bars:
                    px = round_tick(cl[i] - slip if pos["side"] == "Long" else cl[i] + slip, tick)
                    _close(pos, i, px, "MaxBars")
                    pos = None
                elif i + 1 == n:
                    px = round_tick(cl[i] - slip if pos["side"] == "Long" else cl[i] + slip, tick)
                    _close(pos, i, px, "EndOfData")
                    pos = None
                else:
                    sig_x = exit_long[i] if pos["side"] == "Long" else exit_short[i] if pos["side"] == "Short" else False
                    if (exit_long is not None and pos["side"] == "Long" and exit_long[i]) or (exit_short is not None and pos["side"] == "Short" and exit_short[i]):
                        pending_exit = True

        if pos is None and not pending_exit and i >= WARMUP_BARS and i + 1 < n and _allows(int(mod_arr[i]), int(dow_arr[i])):
            lsig = bool(entry_long[i]) if entry_long is not None else False
            ssig = bool(entry_short[i]) if entry_short is not None else False
            if lsig and not ssig:
                pending_entry = ("Long", i)
            elif ssig and not lsig:
                pending_entry = ("Short", i)

    return {"net_profit": equity - INITIAL_CAPITAL, "total_trades": len(trades), "trades": trades}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()
    data = pd.read_csv(args.csv, encoding="utf-8-sig")
    res = run_strategy(data, args.start, args.end)
    print(json.dumps({"net_profit": res["net_profit"], "total_trades": res["total_trades"]}, indent=2))
'''


@register_exporter("python")
class PythonStandaloneExporter(BaseExporter):
    file_extension = ".py"

    def export(self, genome: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        meta = metadata or {}
        inst = meta.get("instrument", {
            "symbol": "MES",
            "tick_size": 0.25,
            "point_value": 5.0,
            "commission_per_side": 0.62,
            "slippage_ticks": 1,
        })
        contracts = int(meta.get("contracts", 1))
        initial_cap = float(meta.get("initial_capital", 25000.0))
        warmup = int(meta.get("warmup_bars", 60))

        header = (
            '"""Standalone Python strategy exported by HelixQuant."""\n\n'
            f"GENOME = {pprint.pformat(genome, sort_dicts=False)}\n\n"
            f"INSTRUMENT = {pprint.pformat(inst, sort_dicts=False)}\n\n"
            f"CONTRACTS = {contracts}\n"
            f"INITIAL_CAPITAL = {initial_cap}\n"
            f"WARMUP_BARS = {warmup}\n"
        )
        return header + _PY_INDICATORS_RUNTIME.replace("sig_x = ", "# sig_x checked below\n                    if False: pass # ")
