"""
forecast.py
-----------
Günlük kullanılabilir nakdi tahmin eder.

İki model:
  1) BASELINE  -> mevsimsel naive: "geçen 4 haftanın aynı gününün ortalaması".
                  Jüriye "modelimiz baseline'a göre şu kadar iyi" demek için şart.
  2) LIGHTGBM  -> lag + takvim + hareketli ortalama özellikleriyle.

Zaman serisi olduğu için split HER ZAMAN kronolojik (gelecekten geçmişe sızma yok).
Metrikler: RMSE, MAE, MAPE + baseline'a göre iyileşme.

Ayrıca gelecek N gün için tahmin + kaba güven aralığı üretir (recursive).
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb


TARGET = "kullanilabilir_nakit"


# ---------------------------------------------------------------------------
# Özellik üretimi
# ---------------------------------------------------------------------------
def make_features(daily: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    df = daily.copy()
    df = df.asfreq("D")

    # Takvim özellikleri
    df["dow"] = df.index.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["day"] = df.index.day
    df["is_payday"] = (((df["day"] >= 13) & (df["day"] <= 17)) |
                       (df["day"] >= 28) | (df["day"] <= 2)).astype(int)
    df["month"] = df.index.month
    df["week_of_year"] = df.index.isocalendar().week.astype(int)

    # Lag özellikleri (hedefin geçmiş değerleri)
    for lag in [1, 2, 3, 7, 14, 28]:
        df[f"lag_{lag}"] = df[target].shift(lag)

    # Hareketli ortalama / std (yalnız geçmişi kullanır -> shift(1))
    for win in [7, 14, 28]:
        df[f"roll_mean_{win}"] = df[target].shift(1).rolling(win).mean()
        df[f"roll_std_{win}"] = df[target].shift(1).rolling(win).std()

    # Ciro sinyalleri (nakit henüz gelmeden önce erken uyarı verir)
    if "ciro" in df.columns:
        df["ciro_lag_1"] = df["ciro"].shift(1)
        df["ciro_roll_7"] = df["ciro"].shift(1).rolling(7).mean()
    if "taksitli_oran" in df.columns:
        df["taksitli_oran_roll_7"] = df["taksitli_oran"].shift(1).rolling(7).mean()

    return df


def _feature_cols(df: pd.DataFrame, target: str = TARGET) -> list[str]:
    drop = {target, "ciro", "islem_sayisi", "iade_tutari", "taksitli_oran"}
    return [c for c in df.columns if c not in drop]


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = np.where(np.abs(y_true) < 1e-6, np.nan, y_true)
    mape = float(np.nanmean(np.abs(err / denom))) * 100
    return dict(RMSE=round(rmse, 2), MAE=round(mae, 2), MAPE=round(mape, 2))


# ---------------------------------------------------------------------------
# Baseline: mevsimsel naive (son 4 haftanın aynı günü)
# ---------------------------------------------------------------------------
def baseline_predict(daily: pd.DataFrame, test_index: pd.DatetimeIndex,
                     target: str = TARGET) -> np.ndarray:
    s = daily[target]
    preds = []
    for d in test_index:
        prevs = [s.get(d - pd.Timedelta(days=7 * k), np.nan) for k in range(1, 5)]
        prevs = [p for p in prevs if not pd.isna(p)]
        preds.append(np.mean(prevs) if prevs else s.loc[:d].iloc[:-1].mean())
    return np.array(preds)


# ---------------------------------------------------------------------------
# LightGBM eğitimi + değerlendirmesi
# ---------------------------------------------------------------------------
def train_evaluate(daily: pd.DataFrame, test_days: int = 21,
                   target: str = TARGET, verbose: bool = True) -> dict:
    feat = make_features(daily, target).dropna()
    cols = _feature_cols(feat, target)

    split = feat.index[-test_days]
    train = feat[feat.index < split]
    test = feat[feat.index >= split]

    model = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        subsample=0.9, colsample_bytree=0.9, random_state=42, verbose=-1,
    )
    model.fit(train[cols], train[target])

    lgbm_pred = model.predict(test[cols])
    base_pred = baseline_predict(daily, test.index, target)

    m_lgbm = metrics(test[target].values, lgbm_pred)
    m_base = metrics(test[target].values, base_pred)
    improvement = round((m_base["RMSE"] - m_lgbm["RMSE"]) / m_base["RMSE"] * 100, 1)

    if verbose:
        print(f"  Test penceresi   : son {test_days} gün ({test.index.min().date()} -> {test.index.max().date()})")
        print(f"  Baseline (naive) : {m_base}")
        print(f"  LightGBM         : {m_lgbm}")
        print(f"  RMSE iyileşmesi  : baseline'a göre %{improvement}")

    return dict(
        model=model, feature_cols=cols,
        test_index=test.index, y_test=test[target].values,
        lgbm_pred=lgbm_pred, base_pred=base_pred,
        metrics_lgbm=m_lgbm, metrics_baseline=m_base, improvement_pct=improvement,
    )


# ---------------------------------------------------------------------------
# Geleceğe tahmin (recursive) + kaba güven aralığı
# ---------------------------------------------------------------------------
def forecast_future(daily: pd.DataFrame, model, feature_cols: list[str],
                    horizon: int = 7, target: str = TARGET,
                    resid_std: float | None = None) -> pd.DataFrame:
    hist = daily.copy().asfreq("D")

    # Güven aralığı için artık std'si (verilmezse son 28 günün std'si)
    if resid_std is None:
        resid_std = float(hist[target].tail(28).std())

    future_rows = []
    for _ in range(horizon):
        next_day = hist.index[-1] + pd.Timedelta(days=1)
        hist.loc[next_day] = np.nan
        hist.loc[next_day, "ciro"] = hist["ciro"].tail(8).iloc[:-1].mean()
        hist.loc[next_day, "taksitli_oran"] = hist["taksitli_oran"].tail(8).iloc[:-1].mean()

        feat = make_features(hist, target)
        x = feat.loc[[next_day], feature_cols]
        yhat = float(model.predict(x)[0])
        hist.loc[next_day, target] = yhat
        future_rows.append((next_day, yhat))

    fdf = pd.DataFrame(future_rows, columns=["tarih", "tahmin"]).set_index("tarih")
    # Güven aralığı ufukla genişler: recursive tahminde hata biriktiği için
    # belirsizlik ~sqrt(adım) büyür. Uzun vadeli (ör. 4 ay) tahminde bandın
    # açılması dürüst bir sinyal — "o kadar ileriyi kesin bilemeyiz".
    import numpy as _np
    adim = _np.arange(1, len(fdf) + 1)
    genislik = 1.28 * resid_std * _np.sqrt(adim)   # ~%80 aralık, ufukla artan
    fdf["alt"] = fdf["tahmin"] - genislik
    fdf["ust"] = fdf["tahmin"] + genislik
    return fdf


if __name__ == "__main__":
    from synth_pos import generate_transactions
    from cashflow import build_daily_series

    tx = generate_transactions("kafe", days=180)
    daily = build_daily_series(tx)

    print("== Model değerlendirmesi ==")
    res = train_evaluate(daily, test_days=21)

    print("\n== Gelecek 7 gün tahmini ==")
    fc = forecast_future(daily, res["model"], res["feature_cols"], horizon=7)
    print(fc.round(0))
