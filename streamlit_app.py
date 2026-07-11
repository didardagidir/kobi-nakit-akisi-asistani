"""
streamlit_app.py
----------------
KOBİ Akıllı Nakit Akışı Asistanı — demo paneli.

Çalıştırma:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Tek sayfa: ciro↔nakit farkı, nakit tahmini, açık uyarısı, avans kartı,
ve basit bir soru kutusu. Ağır işler cache'li fonksiyonlarda; arayüz onları çağırır.

NOT: Soru kutusu şu an deterministik (veriden hesaplıyor). RAG/LLM katmanı
answer_question() içine bağlanacak — nereye gireceği yorumla işaretli.
"""

from __future__ import annotations
import os
import base64
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from synth_pos import generate_transactions
from cashflow import build_daily_series, cash_vs_ciro_gap
from forecast import train_evaluate, forecast_future
from advance_model import make_offer, AdvanceParams
import assistant


st.set_page_config(page_title="Moka Cashflow", layout="wide",
                   initial_sidebar_state="expanded")

WD = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]


def tl(x: float) -> str:
    """Türkçe binlik ayraçlı TL formatı."""
    return f"{x:,.0f}".replace(",", ".") + " TL"


# ---------------------------------------------------------------------------
# Ağır hesaplar — cache'li (arayüz her etkileşimde yeniden hesaplamasın)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_pipeline(archetype: str, days: int, seed: int, mdr: float):
    tx = generate_transactions(archetype, start="2025-01-01", days=days, seed=seed)
    daily = build_daily_series(tx, mdr=mdr)
    gap = cash_vs_ciro_gap(tx, window_days=7, within_days=7, mdr=mdr)
    return tx, daily, gap


@st.cache_data(show_spinner=False)
def run_model(daily: pd.DataFrame, test_days: int, horizon: int):
    res = train_evaluate(daily, test_days=test_days, verbose=False)
    fc = forecast_future(daily, res["model"], res["feature_cols"], horizon=horizon)
    return res, fc


def cash_gap_alert(fc: pd.DataFrame, gunluk_gider: float, baslangic_kasa: float):
    proj = fc.copy()
    proj["net_gun"] = proj["tahmin"] - gunluk_gider
    proj["kasa"] = baslangic_kasa + proj["net_gun"].cumsum()
    acik = proj.index[proj["kasa"] < 0]
    ilk = acik.min() if len(acik) else None
    return dict(projeksiyon=proj, ilk_acik_gunu=ilk,
                runway_gun=(ilk - proj.index[0]).days if ilk is not None else None,
                min_kasa=float(proj["kasa"].min()))




# ---------------------------------------------------------------------------
# Sohbet asistanı (popup) — tıklayınca açılan, geçmişi tutan chatbot
# ---------------------------------------------------------------------------
def _init_chat():
    st.session_state.setdefault("chat_history", [])   # (rol, mesaj, meta)
    st.session_state.setdefault("chat_open", False)


@st.cache_data(show_spinner=False)
def _logo_b64():
    """Moka logosunu base64'e çevirir (CSS arka planı için)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moka_logo.png")
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return None


def floating_chat_button():
    """Sağ alt köşede sabit, dönen Moka logosu — tıklayınca sohbet açılır."""
    b64 = _logo_b64()
    bg = (f"background-image:url('data:image/png;base64,{b64}');"
          if b64 else "")
    st.markdown(f"""
    <style>
    .st-key-chatfab {{
        position: fixed; bottom: 26px; right: 26px; z-index: 9999;
        width: 82px; height: 82px;
    }}
    .st-key-chatfab button {{
        width: 82px !important; height: 82px !important;
        border-radius: 50% !important;
        background-color: #FFFFFF !important;
        {bg} background-size: 66%; background-repeat: no-repeat; background-position: center;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 8px 22px rgba(10,37,64,0.22) !important;
        color: transparent !important; font-size: 0 !important;
        animation: mokaspin 7s linear infinite;
    }}
    .st-key-chatfab button:hover {{ animation-play-state: paused; box-shadow: 0 10px 26px rgba(10,37,64,0.32) !important; }}
    @keyframes mokaspin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
    </style>
    """, unsafe_allow_html=True)
    if st.button("Asistanı aç", key="chatfab"):
        st.session_state.chat_open = True
        st.rerun()


@st.dialog("💬 Nakit Asistanı")
def chat_dialog(ctx):
    st.caption("Verine dayalı asistan — sayılar hep hesaplanır, uydurulmaz.")

    # Sohbet geçmişi (baloncuklar)
    for rol, msg, meta in st.session_state.chat_history:
        with st.chat_message(rol, avatar="💬" if rol == "assistant" else "🧑"):
            st.markdown(msg)
            if meta:
                st.caption(meta)

    # Örnek soru çipleri
    ornekler = ["Nakit neden düştü?", "Nakit açığım hangi gün?",
                "Ne kadar avans alabilirim?", "Valör ne demek?"]
    chip = st.columns(2)
    tiklanan = None
    for i, o in enumerate(ornekler):
        if chip[i % 2].button(o, key=f"chip_{i}", width='stretch'):
            tiklanan = o

    # Mesaj kutusu (form: Enter ile gönderilir)
    with st.form("chat_form", clear_on_submit=True):
        yazi = st.text_input("Mesaj", placeholder="Bir şey sor...",
                             label_visibility="collapsed")
        gonder = st.form_submit_button("Gönder", width='stretch')

    soru = tiklanan or (yazi if gonder else None)
    if soru:
        cevap = assistant.answer(soru, *ctx)
        rozet = "🟢 LLM" if cevap["kaynak"] == "llm" else "⚪ Offline"
        kdoc = ", ".join(cevap["kullanilan_dokumanlar"])
        meta = rozet + (f" · {kdoc}" if kdoc else "")
        st.session_state.chat_history.append(("user", soru, ""))
        st.session_state.chat_history.append(("assistant", cevap["text"], meta))
        st.rerun()

    b1, b2 = st.columns(2)
    if b1.button("🗑️ Temizle", width='stretch'):
        st.session_state.chat_history = []
        st.rerun()
    if b2.button("Kapat", width='stretch'):
        st.session_state.chat_open = False
        st.rerun()


# ---------------------------------------------------------------------------
# ARAYÜZ
# ---------------------------------------------------------------------------
def main():
    _init_chat()
    st.title("💸 KOBİ Akıllı Nakit Akışı Asistanı")
    st.caption("Satışlarınızı takip etmek yetmez; paranızın kasaya ne zaman gireceğini de bilmelisiniz.")

    with st.sidebar:
        st.header("İşletme & varsayımlar")
        archetype = st.selectbox("İşletme tipi", ["kafe", "eticaret", "b2b_bayi"], index=0)
        days = st.slider("Geçmiş veri (gün)", 90, 365, 180, 30)
        seed = st.number_input("Seed", 0, 9999, 7)
        mdr = st.slider("Komisyon (MDR) %", 0.0, 4.0, 1.8, 0.1) / 100
        st.divider()
        gider = st.number_input("Günlük sabit gider (TL)", 0, 100000, 16000, 500)
        kasa = st.number_input("Başlangıç kasa (TL)", 0, 500000, 10000, 1000)
        horizon = st.slider("Tahmin ufku (gün)", 3, 120, 7,
                            help="120 gün = ~4 ay. Uzun ufukta model ortalamaya "
                                 "yaklaşır ve güven aralığı genişler (belirsizlik artar).")
        if horizon > 30:
            st.caption("⏳ Uzun ufuk: tahmin daha belirsiz, güven aralığı geniş. "
                       "Kısa vadeli (7–14 gün) tahmin en güvenilir olanı.")

    tx, daily, gap = load_pipeline(archetype, days, int(seed), mdr)
    res, fc = run_model(daily, test_days=21, horizon=horizon)
    gap_info = cash_gap_alert(fc, gider, kasa)
    ciro_gunluk = float(daily["ciro"].tail(7).mean())
    offer = make_offer(daily, fc, gap_info, tx=tx)

    # --- Üst metrik satırı: ciro vs nakit ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bu hafta ciro", tl(gap["ciro"]))
    c2.metric("~7 günde gelecek", tl(gap["yakinda_gelen"]))
    c3.metric("Aylara sarkan", tl(gap["sonraya_sarkan"]),
              f"%{gap['sarkan_orani']*100:.0f} henüz elde değil", delta_color="inverse")
    c4.metric("Model isabeti (MAPE)", f"%{res['metrics_lgbm']['MAPE']:.1f}",
              f"baseline'a göre %{res['improvement_pct']:.0f} iyi")

    # --- Grafik ---
    hist = daily.tail(60)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist["ciro"], name="Ciro (görünen)",
                             line=dict(color="#b9c4e6", dash="dash")))
    fig.add_trace(go.Scatter(x=hist.index, y=hist["kullanilabilir_nakit"],
                             name="Gerçekleşen nakit", line=dict(color="#1f4fd8", width=2)))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["ust"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["alt"], fill="tonexty",
                             fillcolor="rgba(18,184,134,0.15)", line=dict(width=0),
                             name="~%80 aralık", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["tahmin"], name="Tahmin",
                             line=dict(color="#12b886", width=3), mode="lines+markers"))
    fig.update_layout(height=420, margin=dict(t=30, b=10),
                      legend=dict(orientation="h", y=1.1), yaxis_title="TL / gün")
    st.plotly_chart(fig, width='stretch')

    # --- Alt: açık uyarısı + avans + soru ---
    left, right = st.columns([1, 1])

    with left:
        st.subheader("⚠️ Nakit açığı")
        if gap_info["ilk_acik_gunu"] is not None:
            d = gap_info["ilk_acik_gunu"]
            st.error(f"**{d.date()} ({WD[d.weekday()]})** gününde nakit açığı bekleniyor "
                     f"(~{gap_info['runway_gun']} gün runway). Min kasa: {tl(gap_info['min_kasa'])}.")
        else:
            st.success(f"Önümüzdeki {horizon} günde açık öngörülmüyor "
                       f"(min kasa {tl(gap_info['min_kasa'])}).")
        st.caption("Sağ alttaki Moka logosuna tıklayıp asistana soru sorabilirsin. 💬")

    with right:
        st.subheader("💳 Çalışma sermayesi avansı")
        if offer.get("teklif_var"):
            st.info(f"**{tl(offer['avans'])}** avans öneriliyor "
                    f"(risk skoru **{offer['risk_skoru']}/100**, factor {offer['factor']}).\n\n"
                    f"Geri ödeme: günlük kart cirosunun **%{offer['holdback']*100:.0f}**'i "
                    f"otomatik kesilir, ~**{offer['vade_gun']} günde** biter.\n\n"
                    f"Ücret {tl(offer['ucret'])} · toplam geri ödeme {tl(offer['toplam'])}.")
            econ = offer["birim_ekonomi"]
            with st.expander("📊 Moka için birim ekonomi (iş etkisi)"):
                e1, e2, e3 = st.columns(3)
                e1.metric("Gelir (ücret)", tl(econ["gelir_ucret"]))
                e2.metric("Beklenen kayıp", tl(econ["beklenen_kayip"]))
                e3.metric("Fon maliyeti", tl(econ["fon_maliyeti"]))
                st.metric("Net beklenen kâr / avans",
                          tl(econ["net_beklenen_kar"]),
                          f"getiri %{econ['avans_getirisi']*100:.1f}")
                st.caption("Placeholder değil — risk-bazlı fiyatlama + holdback modeli. "
                           "Gerçek üründe mevzuat (BDDK) ve kredi riski validasyonu gerekir.")
        else:
            st.write(f"Avans önerilmedi — {offer.get('sebep','')}")
            for r in offer.get("red_nedenleri", []):
                st.caption(f"• {r}")

    with st.expander("Model detayı"):
        st.write(f"Baseline (naive): {res['metrics_baseline']}")
        st.write(f"LightGBM: {res['metrics_lgbm']}")
        st.dataframe(fc.round(0))

    # Sağ alt köşede dönen Moka logosu + sohbet popup'ı
    floating_chat_button()
    if st.session_state.chat_open:
        chat_dialog((daily, gap, res, fc, gap_info, offer))


if __name__ == "__main__":
    main()
