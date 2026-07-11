"""
cashflow.py
-----------
Fikrin ÖZGÜN çekirdeği burada.

"Ciro" ile "kullanılabilir nakit" aynı şey değildir:
  - CİRO: satışın yapıldığı gün tanınan tutar. İşletme sahibinin ekranda gördüğü.
  - KULLANILABİLİR NAKİT: paranın işletmenin hesabına GERÇEKTEN geçtiği gün ve tutar.

Farkı yaratan üç şey:
  1) Valör / T+1: peşin satışlar bir sonraki iş günü hesaba geçer.
  2) Taksit: 6 taksitli bir satışta işletme parayı 6 aya yayılı alır.
  3) İade / chargeback: settlement'tan düşülür + komisyon (MDR) kesilir.

Bu modül işlem verisini alıp iki günlük seri üretir:
  - günlük ciro
  - günlük net kullanılabilir nakit (settlement bazlı)
"""

from __future__ import annotations
import numpy as np
import pandas as pd


# Ortalama komisyon (Merchant Discount Rate). Gerçek oran sektöre/anlaşmaya göre
# değişir; mentor görüşmesinde Moka'nın gerçek aralığını teyit edin.
DEFAULT_MDR = 0.018   # ~%1.8


def build_settlement_events(
    tx_df: pd.DataFrame,
    mdr: float = DEFAULT_MDR,
    valor_days: int = 1,
    installment_period_days: int = 30,
) -> pd.DataFrame:
    """
    Her işlemi, hesaba para giriş(ler)ine ("settlement event") dönüştürür.

    Peşin (taksit=1): tek seferde, satış + valor_days gününde.
    Taksitli (k):     tutar/k, k ayrı tarihte (ilki ~T+1, sonrakiler ~aylık).
    İade:             o işlemin settlement'ları net sıfırlanır (para geri gider).
    Chargeback:       settlement'lardan düşülür (negatif etki).

    Dönen kolonlar: settlement_tarih, net_nakit
    """
    events = []
    for row in tx_df.itertuples(index=False):
        k = int(row.taksit)
        tutar_net = row.tutar * (1.0 - mdr)         # komisyon kesilmiş
        pay = tutar_net / k

        for j in range(k):
            gun_offset = valor_days if j == 0 else j * installment_period_days
            s_date = (row.tarih + pd.Timedelta(days=gun_offset)).normalize()

            if row.iade:
                net = 0.0                            # iade: bu satırdan nakit yok
            elif row.chargeback:
                net = -pay                           # ters ibra: nakit çıkışı
            else:
                net = pay

            events.append((s_date, net))

    ev = pd.DataFrame(events, columns=["settlement_tarih", "net_nakit"])
    ev = ev.groupby("settlement_tarih", as_index=False)["net_nakit"].sum()
    return ev


def build_daily_series(
    tx_df: pd.DataFrame,
    mdr: float = DEFAULT_MDR,
    trim_to_sales: bool = True,
) -> pd.DataFrame:
    """
    İşlem verisinden günlük seri üretir.

    Dönen kolonlar (tarih index'li):
        ciro                 -> satış günü bazında brüt ciro
        islem_sayisi
        taksitli_oran        -> o gün taksitli satışların ciro payı
        iade_tutari
        kullanilabilir_nakit -> settlement bazlı net nakit (asıl tahmin hedefi)
    """
    # --- Ciro tarafı (satış günü bazında) ---
    g = tx_df.groupby("tarih")
    ciro = g["tutar"].sum().rename("ciro")
    islem = g.size().rename("islem_sayisi")
    iade = g.apply(lambda x: x.loc[x["iade"], "tutar"].sum(),
                   include_groups=False).rename("iade_tutari")
    taksitli_ciro = g.apply(
        lambda x: x.loc[x["taksit"] > 1, "tutar"].sum(),
        include_groups=False,
    )
    taksitli_oran = (taksitli_ciro / ciro).fillna(0.0).rename("taksitli_oran")

    ciro_df = pd.concat([ciro, islem, iade, taksitli_oran], axis=1)

    # --- Kullanılabilir nakit tarafı (settlement günü bazında) ---
    ev = build_settlement_events(tx_df, mdr=mdr)
    ev = ev.set_index("settlement_tarih")["net_nakit"].rename("kullanilabilir_nakit")

    # İki seriyi ortak takvimde birleştir
    full_idx = pd.date_range(
        min(ciro_df.index.min(), ev.index.min()),
        max(ciro_df.index.max(), ev.index.max()),
        freq="D",
    )
    out = pd.DataFrame(index=full_idx)
    out.index.name = "tarih"
    out = out.join(ciro_df).join(ev)
    out[["ciro", "islem_sayisi", "iade_tutari", "kullanilabilir_nakit"]] = \
        out[["ciro", "islem_sayisi", "iade_tutari", "kullanilabilir_nakit"]].fillna(0.0)
    out["taksitli_oran"] = out["taksitli_oran"].fillna(0.0)

    # Taksitli satışların settlement'ı, satışlar bittikten aylar sonrasına sarkar.
    # Bu yapay kuyruk demoyu bozar (son günlerde ciro=0 görünür). Her settlement
    # zaten kendi gününe doğru atandığı için, son satış gününe kadar kırpmak
    # veriyi bozmaz; sadece geleceğe sarkan settlement günlerini atar.
    if trim_to_sales:
        son_satis = out.index[out["ciro"] > 0].max()
        out = out.loc[:son_satis]
    return out


def cash_vs_ciro_gap(
    tx_df: pd.DataFrame,
    window_days: int = 7,
    within_days: int = 7,
    mdr: float = DEFAULT_MDR,
    valor_days: int = 1,
    installment_period_days: int = 30,
) -> dict:
    """
    Demo'nun can alıcı cümlesi.

    "Steady-state'te haftalık ciro ≈ haftalık nakit" olduğu için oradan hikâye
    çıkmaz. Asıl mesele ZAMANLAMA: son 'window_days' günün SATIŞ kohortunu alıp,
    bu satışların parasının ne kadarının 'within_days' gün içinde geldiğini,
    ne kadarının aylara sarktığını izliyoruz.

    Bu, "ne sattığını görüyorsun ama paranı ne zaman göreceğini görmüyorsun"
    cümlesinin sayısal kanıtı.
    """
    son_satis = tx_df["tarih"].max()
    kohort_baslangic = son_satis - pd.Timedelta(days=window_days - 1)
    kohort = tx_df[tx_df["tarih"] >= kohort_baslangic]

    esik = son_satis + pd.Timedelta(days=within_days)   # "yakında" sınırı
    toplam_ciro = 0.0
    net_toplam = 0.0
    erken = 0.0   # within_days içinde gelen
    gec = 0.0     # sonraya sarkan

    for row in kohort.itertuples(index=False):
        toplam_ciro += row.tutar
        if row.iade:
            continue
        k = int(row.taksit)
        pay = row.tutar * (1.0 - mdr) / k
        for j in range(k):
            off = valor_days if j == 0 else j * installment_period_days
            s_date = row.tarih + pd.Timedelta(days=off)
            val = -pay if row.chargeback else pay
            net_toplam += val
            if s_date <= esik:
                erken += val
            else:
                gec += val

    return dict(
        pencere_gun=window_days,
        yakinda_gun=within_days,
        ciro=round(toplam_ciro, 2),
        net_beklenen=round(net_toplam, 2),
        yakinda_gelen=round(erken, 2),
        sonraya_sarkan=round(gec, 2),
        sarkan_orani=round(gec / net_toplam, 4) if net_toplam else 0.0,
    )


if __name__ == "__main__":
    from synth_pos import generate_transactions
    tx = generate_transactions("eticaret", days=180)
    daily = build_daily_series(tx)
    print(daily.tail(10).round(0))
    print("\nCiro vs kullanılabilir nakit (son 7 günün satış kohortu):")
    for k, v in cash_vs_ciro_gap(tx).items():
        print(f"  {k}: {v}")
