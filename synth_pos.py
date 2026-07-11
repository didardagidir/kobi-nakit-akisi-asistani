"""
synth_pos.py
------------
Gerçek Moka verisi elimizde olmadığı için, işletmelerin POS işlem akışını
gerçekçi desenlerle taklit eden sentetik veri üretir.

Üretilen deseni bilinçli kuruyoruz ki demo'da "gelecek hafta tahsilatın düşecek"
uyarısını gösterebilelim:
  - haftalık mevsimsellik (kafe hafta sonu yüksek, B2B hafta içi yüksek)
  - aylık maaş günü etkisi (15'i ve ay sonu civarı zıplama)
  - hafif yukarı trend + gürültü
  - taksitli satış oranı (ciro vs kullanılabilir nakit ayrımını yaratan şey)
  - iade / chargeback
  - son 7-10 günde bilinçli bir DÜŞÜŞ (demo senaryosu için)

Ana fonksiyon: generate_transactions(...)
"""

from __future__ import annotations
import numpy as np
import pandas as pd


# Her işletme arketipi için "kişilik" ayarları.
# Bunları değiştirerek farklı işletmeler üretebilirsiniz.
ARCHETYPES = {
    "kafe": dict(
        avg_daily_tx=70,          # günde ortalama işlem sayısı
        avg_ticket=180.0,         # ortalama sepet tutarı (TL)
        ticket_sd=90.0,
        weekday_weights=[0.9, 0.9, 0.95, 1.0, 1.25, 1.6, 1.4],  # Pzt..Paz
        installment_probs={1: 0.85, 2: 0.08, 3: 0.05, 6: 0.02}, # kafe çoğunlukla peşin
        channel_probs={"fiziki": 0.9, "sanal": 0.1},
        refund_rate=0.015,
        chargeback_rate=0.002,
        trend_per_day=0.0006,     # günlük ~%0.06 büyüme
    ),
    "eticaret": dict(
        avg_daily_tx=45,
        avg_ticket=650.0,
        ticket_sd=400.0,
        weekday_weights=[1.1, 1.05, 1.0, 1.05, 1.1, 1.25, 1.2],
        installment_probs={1: 0.45, 2: 0.15, 3: 0.20, 6: 0.15, 9: 0.05},  # bol taksit
        channel_probs={"fiziki": 0.0, "sanal": 1.0},
        refund_rate=0.06,         # e-ticarette iade yüksek
        chargeback_rate=0.008,
        trend_per_day=0.001,
    ),
    "b2b_bayi": dict(
        avg_daily_tx=18,
        avg_ticket=4200.0,
        ticket_sd=2500.0,
        weekday_weights=[1.3, 1.25, 1.2, 1.2, 1.15, 0.4, 0.2],  # hafta sonu ölü
        installment_probs={1: 0.55, 2: 0.10, 3: 0.20, 6: 0.15},
        channel_probs={"fiziki": 0.3, "sanal": 0.7},
        refund_rate=0.01,
        chargeback_rate=0.001,
        trend_per_day=0.0004,
    ),
}

CARD_TYPES = ["kredi", "banka"]


def _month_day_multiplier(day_of_month: int) -> float:
    """Maaş günü etkisi: 15'i ve ay sonu (28-31) civarı harcama artar."""
    m = 1.0
    if 13 <= day_of_month <= 17:
        m += 0.25
    if day_of_month >= 28 or day_of_month <= 2:
        m += 0.20
    return m


def generate_transactions(
    archetype: str = "kafe",
    start: str = "2025-01-01",
    days: int = 180,
    seed: int = 42,
    inject_dip: bool = True,
    dip_last_n_days: int = 8,
    dip_strength: float = 0.45,   # 0.45 => son günlerde ~%45 düşüş
) -> pd.DataFrame:
    """
    İşlem seviyesinde (her satır = 1 ödeme) sentetik POS verisi üretir.

    Dönen kolonlar:
        tx_id, tarih (gün), datetime, tutar, taksit, kart_tipi, kanal,
        iade (bool), chargeback (bool)
    """
    if archetype not in ARCHETYPES:
        raise ValueError(f"Bilinmeyen arketip: {archetype}. Seçenekler: {list(ARCHETYPES)}")

    cfg = ARCHETYPES[archetype]
    rng = np.random.default_rng(seed)

    dates = pd.date_range(start=start, periods=days, freq="D")
    inst_values = list(cfg["installment_probs"].keys())
    inst_probs = np.array(list(cfg["installment_probs"].values()), dtype=float)
    inst_probs /= inst_probs.sum()

    rows = []
    tx_counter = 0
    for i, d in enumerate(dates):
        # Günlük işlem sayısı beklentisini desenlere göre ölçekle
        wd_w = cfg["weekday_weights"][d.weekday()]
        month_w = _month_day_multiplier(d.day)
        trend_w = 1.0 + cfg["trend_per_day"] * i

        dip_w = 1.0
        if inject_dip and i >= days - dip_last_n_days:
            # Son günlerde kademeli düşüş (demo'daki "neden düştü?" senaryosu)
            depth = (i - (days - dip_last_n_days) + 1) / dip_last_n_days
            dip_w = 1.0 - dip_strength * depth

        lam = cfg["avg_daily_tx"] * wd_w * month_w * trend_w * dip_w
        n_tx = rng.poisson(max(lam, 0.1))

        for _ in range(n_tx):
            tx_counter += 1
            amount = float(np.clip(
                rng.normal(cfg["avg_ticket"], cfg["ticket_sd"]),
                cfg["avg_ticket"] * 0.15, None,
            ))
            taksit = int(rng.choice(inst_values, p=inst_probs))
            kanal = rng.choice(list(cfg["channel_probs"].keys()),
                               p=list(cfg["channel_probs"].values()))
            kart = rng.choice(CARD_TYPES, p=[0.7, 0.3])
            # banka kartıyla taksit olmaz -> düzelt
            if kart == "banka":
                taksit = 1

            iade = rng.random() < cfg["refund_rate"]
            chargeback = (not iade) and (rng.random() < cfg["chargeback_rate"])

            # gün içine rastgele saat dağıt
            hour = int(np.clip(rng.normal(14, 4), 8, 23))
            minute = int(rng.integers(0, 60))
            dt = d + pd.Timedelta(hours=hour, minutes=minute)

            rows.append(dict(
                tx_id=tx_counter,
                tarih=d.normalize(),
                datetime=dt,
                tutar=round(amount, 2),
                taksit=taksit,
                kart_tipi=kart,
                kanal=kanal,
                iade=iade,
                chargeback=chargeback,
            ))

    df = pd.DataFrame(rows)
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_transactions("kafe", days=180)
    print(df.head())
    print(f"\nToplam işlem: {len(df):,}")
    print(f"Tarih aralığı: {df['tarih'].min().date()} -> {df['tarih'].max().date()}")
    print(f"Taksit dağılımı:\n{df['taksit'].value_counts().sort_index()}")
    print(f"İade oranı: {df['iade'].mean():.3f} | Chargeback: {df['chargeback'].mean():.4f}")
