"""
advance_model.py
----------------
Çalışma sermayesi (köprü avansı) finansal modeli.
Bu, run_demo/streamlit içindeki basit placeholder'ın yerine geçer.

Ekonomi ortağının sahnesi: tüm kaldıraçlar AdvanceParams içinde parametre olarak
açık. Değerleri değiştirerek ürünün davranışını ayarlayabilir ve jüriye
"şu varsayımı değiştirirsem şu olur" diye gösterebilir.

Merchant cash advance mantığı (faiz DEĞİL):
  1) Uygunluk   -> kapı şartları (tenure, ciro, oynaklık, iade/chargeback, trend)
  2) Risk skoru -> 0..100 (yüksek = iyi) + temerrüt olasılığı (PD) proxy
  3) Boyut      -> tahmini aylık cironun riske göre ayarlı katsayısı
  4) Fiyat      -> factor rate (riske göre); ücret = avans*(factor-1)
  5) Geri ödeme -> günlük kart cirosunun %'si (holdback); vade buradan çıkar
  6) Birim ekonomi -> Moka için beklenen kâr (ücret - beklenen kayıp - fon maliyeti)

UYARI: Gerçek üründe fiyatlama/uygunluk mevzuata (BDDK, faktoring/finansman) ve
kredi riski validasyonuna tabidir. Bu prototip illüstratiftir.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Ürün parametreleri — ORTAĞIN AYAR PANELİ
# ---------------------------------------------------------------------------
@dataclass
class AdvanceParams:
    # --- Uygunluk kapıları ---
    min_gecmis_ay: float = 3.0
    min_aylik_ciro: float = 50_000.0
    max_oynaklik_cv: float = 0.60      # haftalık ciro CV'si (std/mean) üst sınırı
    max_iade_orani: float = 0.10
    min_trend: float = -0.20           # son 30g/önceki 30g; -%20'den kötüyse ele

    # --- Boyutlandırma ---
    baz_katsayi: float = 0.50          # avans = tahmini aylık ciro * katsayı
    max_katsayi: float = 1.00          # tavan
    min_avans: float = 5_000.0

    # --- Fiyatlama (factor rate) ---
    # Not: Türkiye'de fon maliyeti yüksek (~%45/yıl) olduğu için factor de yüksek
    # olmak zorunda; aksi halde ürün zarar eder. Bu, ürünün doğasında olan bir
    # gerçek — sunumda "neden bu kadar pahalı?" sorusunun cevabı fon maliyeti.
    baz_factor: float = 1.15           # en iyi risk için toplam geri ödeme çarpanı
    max_risk_primi: float = 0.25       # en kötü riske eklenen (factor 1.15 -> 1.40)

    # --- Geri ödeme (holdback) ---
    hedef_vade_gun: int = 90           # kısa vade = düşük fon maliyeti = kârlı ürün
    min_holdback: float = 0.08         # günlük cironun min %'si
    max_holdback: float = 0.20         # işletmeyi boğmamak için tavan
    max_vade_gun: int = 270

    # --- Risk / birim ekonomi ---
    min_pd: float = 0.02               # en iyi işletme temerrüt olasılığı
    max_pd: float = 0.25               # en kötü
    kurtarma_orani: float = 0.40       # temerrütte holdback'ten kurtarılan pay
    fon_maliyeti_yillik: float = 0.45  # Moka'nın sermaye maliyeti (yıllık)


# ---------------------------------------------------------------------------
# Özellik çıkarımı (daily + opsiyonel tx'ten)
# ---------------------------------------------------------------------------
def build_features(daily: pd.DataFrame, tx: pd.DataFrame | None = None) -> dict:
    ciro = daily["ciro"]
    son30 = ciro.tail(30)
    onceki30 = ciro.tail(60).head(30)

    gunluk_ciro = float(son30.mean())
    aylik_ciro = float(son30.sum())

    # Haftalık ciro oynaklığı (CV)
    haftalik = ciro.resample("W").sum()
    cv = float(haftalik.std() / haftalik.mean()) if haftalik.mean() else 0.0

    trend = float(son30.mean() / onceki30.mean() - 1) if onceki30.mean() else 0.0
    iade_orani = float(daily["iade_tutari"].tail(30).sum() / son30.sum()) if son30.sum() else 0.0
    tenure_ay = len(daily) / 30.0

    # chargeback: tx varsa gerçek, yoksa iadeyle yaklaşık
    if tx is not None and "chargeback" in tx.columns:
        cb_orani = float(tx["chargeback"].mean())
    else:
        cb_orani = iade_orani * 0.1

    return dict(gunluk_ciro=gunluk_ciro, aylik_ciro=aylik_ciro, oynaklik_cv=cv,
                trend=trend, iade_orani=iade_orani, chargeback_orani=cb_orani,
                tenure_ay=tenure_ay)


# ---------------------------------------------------------------------------
# 1) Uygunluk
# ---------------------------------------------------------------------------
def assess_eligibility(f: dict, p: AdvanceParams) -> tuple[bool, list[str]]:
    red = []
    if f["tenure_ay"] < p.min_gecmis_ay:
        red.append(f"Geçmiş çok kısa ({f['tenure_ay']:.1f} ay < {p.min_gecmis_ay:.0f})")
    if f["aylik_ciro"] < p.min_aylik_ciro:
        red.append(f"Aylık ciro düşük ({f['aylik_ciro']:,.0f} < {p.min_aylik_ciro:,.0f})")
    if f["oynaklik_cv"] > p.max_oynaklik_cv:
        red.append(f"Ciro çok oynak (CV {f['oynaklik_cv']:.2f} > {p.max_oynaklik_cv:.2f})")
    if f["iade_orani"] > p.max_iade_orani:
        red.append(f"İade oranı yüksek (%{f['iade_orani']*100:.1f})")
    if f["trend"] < p.min_trend:
        red.append(f"Ciro sert düşüşte (%{f['trend']*100:.0f})")
    return (len(red) == 0), red


# ---------------------------------------------------------------------------
# 2) Risk skoru (0..100, yüksek=iyi) + PD
# ---------------------------------------------------------------------------
def risk_score(f: dict, p: AdvanceParams) -> tuple[float, float]:
    # Her sinyali 0..1'e ölçekle (1 = iyi), ağırlıklı ortalama al.
    s_tenure = np.clip(f["tenure_ay"] / 12.0, 0, 1)                 # 12 ay+ tam puan
    s_oynak = np.clip(1 - f["oynaklik_cv"] / p.max_oynaklik_cv, 0, 1)
    s_trend = np.clip((f["trend"] + 0.2) / 0.4, 0, 1)              # -%20..+%20 -> 0..1
    s_iade = np.clip(1 - f["iade_orani"] / p.max_iade_orani, 0, 1)
    s_cb = np.clip(1 - f["chargeback_orani"] / 0.02, 0, 1)

    skor = 100 * (0.25 * s_tenure + 0.30 * s_oynak +
                  0.20 * s_trend + 0.15 * s_iade + 0.10 * s_cb)
    # PD: iyi skor -> min_pd, kötü skor -> max_pd (doğrusal)
    pd_ = p.max_pd - (skor / 100) * (p.max_pd - p.min_pd)
    return float(skor), float(pd_)


# ---------------------------------------------------------------------------
# 3-4-5) Boyut + fiyat + geri ödeme
# ---------------------------------------------------------------------------
def build_terms(f: dict, skor: float, pd_: float, fc: pd.DataFrame,
                p: AdvanceParams) -> dict:
    # Boyut: TAHMİN edilen aylık ciro (modelin girdiği yer)
    tahmini_aylik = float(fc["tahmin"].mean()) * 30
    risk_carpani = 0.5 + 0.5 * (skor / 100)                  # kötü risk -> yarıya
    katsayi = min(p.baz_katsayi * risk_carpani, p.max_katsayi)
    avans = max(round(tahmini_aylik * katsayi, -2), p.min_avans)

    # Fiyat: factor rate (kötü risk -> yüksek)
    factor = p.baz_factor + p.max_risk_primi * (1 - skor / 100)
    ucret = avans * (factor - 1)
    toplam = avans * factor

    # Geri ödeme: hedef vadeye göre holdback çöz, sınırla, vadeyi yeniden hesapla
    gunluk_ciro = f["gunluk_ciro"]
    ham_holdback = toplam / (p.hedef_vade_gun * gunluk_ciro) if gunluk_ciro else p.max_holdback
    holdback = float(np.clip(ham_holdback, p.min_holdback, p.max_holdback))
    gunluk_geri = holdback * gunluk_ciro
    vade = int(np.ceil(toplam / gunluk_geri)) if gunluk_geri else None
    if vade and vade > p.max_vade_gun:
        vade = p.max_vade_gun   # sunumda "tavana takıldı" diye gösterilebilir

    return dict(avans=round(avans, 2), factor=round(factor, 3),
                ucret=round(ucret, 2), toplam=round(toplam, 2),
                holdback=round(holdback, 3), gunluk_geri=round(gunluk_geri, 2),
                vade_gun=vade, katsayi=round(katsayi, 3))


# ---------------------------------------------------------------------------
# 6) Moka için birim ekonomi
# ---------------------------------------------------------------------------
def unit_economics(terms: dict, pd_: float, p: AdvanceParams) -> dict:
    avans, ucret, vade = terms["avans"], terms["ucret"], terms["vade_gun"] or 0
    beklenen_kayip = avans * pd_ * (1 - p.kurtarma_orani)
    fon_maliyeti = avans * p.fon_maliyeti_yillik * (vade / 365)
    net_kar = ucret - beklenen_kayip - fon_maliyeti
    getiri = net_kar / avans if avans else 0.0
    return dict(gelir_ucret=round(ucret, 2),
                beklenen_kayip=round(beklenen_kayip, 2),
                fon_maliyeti=round(fon_maliyeti, 2),
                net_beklenen_kar=round(net_kar, 2),
                avans_getirisi=round(getiri, 4))


# ---------------------------------------------------------------------------
# Tek giriş noktası — placeholder advance_offer'ın yerine
# ---------------------------------------------------------------------------
def make_offer(daily: pd.DataFrame, fc: pd.DataFrame, gap_info: dict,
               tx: pd.DataFrame | None = None,
               params: AdvanceParams | None = None,
               sadece_acik_varsa: bool = True) -> dict:
    p = params or AdvanceParams()
    f = build_features(daily, tx)

    # Açık riski yoksa teklif üretme (isteğe bağlı)
    if sadece_acik_varsa and gap_info.get("runway_gun") is None:
        return dict(teklif_var=False, sebep="Nakit açığı riski görünmüyor.", ozellikler=f)

    uygun, redler = assess_eligibility(f, p)
    if not uygun:
        return dict(teklif_var=False, sebep="Uygunluk şartları sağlanmadı.",
                    red_nedenleri=redler, ozellikler=f)

    skor, pd_ = risk_score(f, p)
    terms = build_terms(f, skor, pd_, fc, p)
    econ = unit_economics(terms, pd_, p)

    return dict(teklif_var=True, ozellikler=f,
                risk_skoru=round(skor, 1), pd=round(pd_, 3),
                **terms, birim_ekonomi=econ, params=asdict(p))


if __name__ == "__main__":
    from synth_pos import generate_transactions
    from cashflow import build_daily_series
    from forecast import train_evaluate, forecast_future

    for arch in ["kafe", "eticaret", "b2b_bayi"]:
        tx = generate_transactions(arch, days=180, seed=7)
        daily = build_daily_series(tx)
        res = train_evaluate(daily, verbose=False)
        fc = forecast_future(daily, res["model"], res["feature_cols"], horizon=7)
        # açık varmış gibi davran (demo)
        gi = {"runway_gun": 5, "min_kasa": -3600}
        offer = make_offer(daily, fc, gi, tx=tx)
        print(f"\n=== {arch} ===")
        if not offer["teklif_var"]:
            print("  teklif yok:", offer["sebep"], offer.get("red_nedenleri", ""))
            continue
        print(f"  risk skoru: {offer['risk_skoru']}  PD: {offer['pd']}")
        print(f"  avans: {offer['avans']:,.0f}  factor: {offer['factor']}  "
              f"ücret: {offer['ucret']:,.0f}")
        print(f"  holdback: %{offer['holdback']*100:.0f} cirodan  vade: {offer['vade_gun']} gün")
        print(f"  Moka net beklenen kâr: {offer['birim_ekonomi']['net_beklenen_kar']:,.0f} "
              f"(getiri %{offer['birim_ekonomi']['avans_getirisi']*100:.1f})")
