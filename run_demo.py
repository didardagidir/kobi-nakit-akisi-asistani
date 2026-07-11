"""
run_demo.py
-----------
Uçtan uca demo senaryosunu üretir (kafe örneği):

  1) Sentetik POS verisi
  2) Ciro vs kullanılabilir nakit ayrımı
  3) Gelecek 7 gün nakit tahmini (baseline + LightGBM)
  4) Nakit açığı / runway uyarısı  <- ekonomi ortağının modülü
  5) Çalışma sermayesi avansı önerisi

Çıktı: konsola özet + forecast.png grafiği + gunluk_seri.csv

Bu dosya jüri sunumundaki "sahne akışının" kod karşılığıdır.
Streamlit'e taşırken bu fonksiyonları olduğu gibi çağırabilirsiniz.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from synth_pos import generate_transactions
from cashflow import build_daily_series, cash_vs_ciro_gap
from forecast import train_evaluate, forecast_future
from advance_model import make_offer


# ---------------------------------------------------------------------------
# 4) Nakit açığı / runway  (ortağının finansal modülü — basit ama gerçekçi)
# ---------------------------------------------------------------------------
def cash_gap_alert(forecast_df: pd.DataFrame, gunluk_sabit_gider: float,
                   baslangic_kasa: float) -> dict:
    """
    Tahmini nakit girişini günlük sabit giderle (kira/maaş/tedarikçi) kıyaslar,
    projeksiyon kasa pozisyonunu çıkarır ve ilk açık gününü bulur.
    """
    proj = forecast_df.copy()
    proj["net_gun"] = proj["tahmin"] - gunluk_sabit_gider
    proj["kasa"] = baslangic_kasa + proj["net_gun"].cumsum()

    acik_gunler = proj.index[proj["kasa"] < 0]
    ilk_acik = acik_gunler.min() if len(acik_gunler) else None
    runway = (ilk_acik - proj.index[0]).days if ilk_acik is not None else None

    return dict(
        projeksiyon=proj,
        ilk_acik_gunu=ilk_acik,
        runway_gun=runway,
        min_kasa=round(proj["kasa"].min(), 2),
    )


# ---------------------------------------------------------------------------
def plot_scenario(daily, res, fc, path="forecast.png", history_days=60):
    hist = daily.tail(history_days)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(hist.index, hist["kullanilabilir_nakit"], label="Gerçekleşen nakit",
            color="#1f4fd8", lw=1.6)
    ax.plot(hist.index, hist["ciro"], label="Ciro (görünen)",
            color="#b9c4e6", lw=1.2, ls="--")
    ax.plot(fc.index, fc["tahmin"], label="Tahmin (LightGBM)",
            color="#12b886", lw=2.2, marker="o", ms=4)
    ax.fill_between(fc.index, fc["alt"], fc["ust"], color="#12b886", alpha=0.15,
                    label="~%80 aralık")
    ax.set_title("KOBİ nakit akışı: ciro ne diyor, kasaya ne giriyor, gelecek ne?",
                 fontsize=12, weight="bold")
    ax.set_ylabel("TL / gün")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\n[grafik kaydedildi -> {path}]")


# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("MOKA CASHFLOW — uçtan uca demo (kafe senaryosu)")
    print("=" * 70)

    # 1) Veri
    tx = generate_transactions("kafe", start="2025-01-01", days=180, seed=7)
    daily = build_daily_series(tx)
    daily.to_csv("gunluk_seri.csv")
    print(f"\n[1] {len(tx):,} işlem üretildi -> {len(daily)} günlük seri "
          f"({daily.index.min().date()} .. {daily.index.max().date()})")

    # 2) Ciro vs kullanılabilir nakit (son 7 günün satış kohortu)
    gap = cash_vs_ciro_gap(tx, window_days=7, within_days=7)
    print("\n[2] Ciro vs kullanılabilir nakit (son 7 günün satışları):")
    print(f"    Bu hafta satılan ciro : {gap['ciro']:>12,.0f} TL")
    print(f"    ~7 gün içinde gelecek : {gap['yakinda_gelen']:>12,.0f} TL")
    print(f"    Aylara sarkan         : {gap['sonraya_sarkan']:>12,.0f} TL  "
          f"(satışın %{gap['sarkan_orani']*100:.1f}'i henüz elde değil)")

    # 3) Tahmin
    print("\n[3] Model değerlendirmesi:")
    res = train_evaluate(daily, test_days=21)
    fc = forecast_future(daily, res["model"], res["feature_cols"], horizon=7)
    print("\n    Gelecek 7 gün nakit tahmini:")
    for d, r in fc.iterrows():
        print(f"      {d.date()} ({['Pzt','Sal','Çar','Per','Cum','Cmt','Paz'][d.weekday()]}): "
              f"{r['tahmin']:>10,.0f} TL   [{r['alt']:,.0f} – {r['ust']:,.0f}]")

    # 4) Nakit açığı uyarısı
    gunluk_gider = float(daily["kullanilabilir_nakit"].tail(28).mean()) * 1.05  # gideri gelirin biraz üstünde tut
    gap_info = cash_gap_alert(fc, gunluk_sabit_gider=gunluk_gider, baslangic_kasa=15000)
    print("\n[4] Nakit açığı / runway:")
    print(f"    Günlük sabit gider varsayımı: {gunluk_gider:,.0f} TL")
    if gap_info["ilk_acik_gunu"] is not None:
        print(f"    ⚠ İlk nakit açığı: {gap_info['ilk_acik_gunu'].date()} "
              f"(~{gap_info['runway_gun']} gün runway), min kasa {gap_info['min_kasa']:,.0f} TL")
    else:
        print(f"    ✓ Önümüzdeki 7 günde açık öngörülmüyor (min kasa {gap_info['min_kasa']:,.0f} TL)")

    # 5) Avans önerisi (gerçek finansal model)
    offer = make_offer(daily, fc, gap_info, tx=tx)
    print("\n[5] Çalışma sermayesi avansı önerisi:")
    if offer.get("teklif_var"):
        e = offer["birim_ekonomi"]
        print(f"    Risk skoru          : {offer['risk_skoru']}/100 (PD %{offer['pd']*100:.0f})")
        print(f"    Önerilen avans      : {offer['avans']:,.0f} TL (factor {offer['factor']})")
        print(f"    Ücret / toplam geri : {offer['ucret']:,.0f} / {offer['toplam']:,.0f} TL")
        print(f"    Geri ödeme          : günlük kart cirosunun %{offer['holdback']*100:.0f}'i, "
              f"~{offer['vade_gun']} günde biter")
        print(f"    Moka net bekl. kâr  : {e['net_beklenen_kar']:,.0f} TL "
              f"(avans getirisi %{e['avans_getirisi']*100:.1f})")
    else:
        print(f"    Teklif yok — {offer.get('sebep','')}")
        for r in offer.get("red_nedenleri", []):
            print(f"      • {r}")

    plot_scenario(daily, res, fc)
    print("\n" + "=" * 70)
    print("Bitti. Dosyalar: gunluk_seri.csv, forecast.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
