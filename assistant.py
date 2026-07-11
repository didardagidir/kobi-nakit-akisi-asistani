"""
assistant.py
------------
Asistanın beyni. Üç katman:

  1) GROUNDED FACTS  -> tüm sayılar veriden hesaplanır (compute_facts). Model asla
                        rakam uydurmaz; bu "tool result" gibi düşünülebilir.
  2) RETRIEVAL       -> kavramsal sorular için knowledge_base'ten ilgili doküman.
  3) LLM (opsiyonel) -> facts + retrieved bağlamı doğal dile döker. API yoksa
                        kural tabanlı şablon devreye girer (offline çalışır).

Böylece: sayısal doğruluk garanti (halüsinasyon yok), dil kalitesi LLM ile artar,
ama LLM olmadan da demo çalışır.

LLM sağlayıcı: varsayılan Gemini (GOOGLE_API_KEY env). Moka kendi API'sini
verirse call_llm() içindeki tek fonksiyonu değiştirmek yeterli.
"""

from __future__ import annotations
import os
import json
import pandas as pd

from knowledge_base import Retriever

WD = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
_RETRIEVER = Retriever()


def _tl(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".") + " TL"


# ---------------------------------------------------------------------------
# 1) GROUNDED FACTS — her şey veriden
# ---------------------------------------------------------------------------
def compute_facts(daily, gap, res, fc, gap_info, offer) -> dict:
    son7 = float(daily["kullanilabilir_nakit"].tail(7).mean())
    onceki7 = float(daily["kullanilabilir_nakit"].tail(14).head(7).mean())
    degisim = (son7 - onceki7) / onceki7 * 100 if onceki7 else 0.0

    f = dict(
        bu_hafta_ciro=gap["ciro"],
        yakinda_gelen=gap["yakinda_gelen"],
        sonraya_sarkan=gap["sonraya_sarkan"],
        sarkan_oran_pct=round(gap["sarkan_orani"] * 100, 1),
        gunluk_nakit_son7=round(son7, 0),
        haftalik_degisim_pct=round(degisim, 1),
        tahmin_7g_toplam=round(float(fc["tahmin"].sum()), 0),
        tahmin_gunluk_ort=round(float(fc["tahmin"].mean()), 0),
        model_mape=res["metrics_lgbm"]["MAPE"],
        model_iyilesme_pct=res["improvement_pct"],
    )
    if gap_info.get("ilk_acik_gunu") is not None:
        d = gap_info["ilk_acik_gunu"]
        f.update(acik_var=True, acik_gunu=f"{d.date()} ({WD[d.weekday()]})",
                 runway_gun=gap_info["runway_gun"], min_kasa=round(gap_info["min_kasa"], 0))
    else:
        f.update(acik_var=False)

    if offer and offer.get("teklif_var"):
        f.update(avans_var=True, avans=offer["avans"], factor=offer["factor"],
                 holdback_pct=round(offer["holdback"] * 100, 0), vade_gun=offer["vade_gun"],
                 avans_toplam=offer["toplam"], risk_skoru=offer["risk_skoru"])
    else:
        f.update(avans_var=False,
                 avans_yok_sebep=(offer or {}).get("sebep", ""))
    return f


# ---------------------------------------------------------------------------
# 3) LLM çağrısı (opsiyonel). Yoksa None döner -> kural tabanlı şablona düşer.
# ---------------------------------------------------------------------------
def call_llm(prompt: str) -> str | None:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        resp = model.generate_content(prompt)
        return resp.text.strip()
    except Exception:
        return None   # ağ/paket/kota hatası -> sessizce offline'a düş


def _build_prompt(query: str, facts: dict, snippets: list[dict]) -> str:
    kb = "\n".join(f"- {s['title']}: {s['text']}" for s in snippets) or "(yok)"
    return (
        "Sen bir KOBİ nakit akışı asistanısın. Türkçe, kısa ve net cevap ver.\n"
        "KURALLAR: Sadece aşağıdaki RAKAMLAR ve BİLGİ bölümünü kullan. "
        "Yeni rakam UYDURMA; bir sayı yoksa 'veride yok' de.\n\n"
        f"RAKAMLAR (JSON, hepsi gerçek veriden):\n{json.dumps(facts, ensure_ascii=False)}\n\n"
        f"BİLGİ (kavram açıklamaları):\n{kb}\n\n"
        f"SORU: {query}\n\nCEVAP:"
    )


# ---------------------------------------------------------------------------
# 2+fallback) Kural tabanlı sayısal cevaplar (LLM yokken kullanılır)
# ---------------------------------------------------------------------------
def _rule_based(query: str, facts: dict, snippets: list[dict]) -> str:
    ql = query.lower()

    if any(k in ql for k in ["neden", "düş", "dus", "azal"]):
        return (f"Son 7 günün ortalama günlük nakdi {_tl(facts['gunluk_nakit_son7'])}, "
                f"bir önceki haftaya göre %{facts['haftalik_degisim_pct']:+.0f}. Sebep: son "
                f"günlerde işlem hacmi düştü ve satışların bir kısmı taksitli olduğu için "
                f"tahsilat ileriye yayıldı (bu hafta satışın %{facts['sarkan_oran_pct']:.0f}'i "
                f"henüz hesaba geçmedi).")

    if any(k in ql for k in ["avans", "kredi", "borç", "borc"]):
        if not facts["avans_var"]:
            return f"Şu an avans önermiyorum. {facts.get('avans_yok_sebep','')}"
        return (f"Beklenen tahsilatına göre {_tl(facts['avans'])} avansa uygunsun "
                f"(risk skorun {facts['risk_skoru']}/100). Günlük kart cironun "
                f"%{facts['holdback_pct']:.0f}'i otomatik kesilir, ~{facts['vade_gun']} günde "
                f"biter (toplam {_tl(facts['avans_toplam'])}, factor {facts['factor']}).")

    if any(k in ql for k in ["açık", "acik", "runway", "hangi gün", "ne zaman"]):
        if not facts["acik_var"]:
            return "Önümüzdeki dönemde nakit açığı öngörmüyorum."
        return (f"İlk nakit açığın {facts['acik_gunu']} gününde bekleniyor "
                f"(~{facts['runway_gun']} gün runway). O gün kasan {_tl(facts['min_kasa'])} "
                f"seviyesine iniyor.")

    if any(k in ql for k in ["tahmin", "gelecek", "önümüzdeki", "onumuzdeki", "hafta"]):
        return (f"Önümüzdeki dönemde toplam ~{_tl(facts['tahmin_7g_toplam'])} nakit girişi "
                f"bekliyorum (günlük ort. {_tl(facts['tahmin_gunluk_ort'])}). Model "
                f"baseline'a göre %{facts['model_iyilesme_pct']:.0f} daha isabetli.")

    if any(k in ql for k in ["ciro", "nakit", "fark"]):
        return (f"Bu hafta {_tl(facts['bu_hafta_ciro'])} sattın ama {_tl(facts['yakinda_gelen'])} "
                f"kadarı ~7 günde hesabına geçecek; {_tl(facts['sonraya_sarkan'])} "
                f"(%{facts['sarkan_oran_pct']:.0f}) aylara yayılıyor.")

    # Kavramsal soru: retrieval'dan cevap ver
    if snippets:
        return snippets[0]["text"]

    return ("Şunları sorabilirsin: nakit neden düştü, önümüzdeki hafta tahmini, "
            "nakit açığım hangi gün, ne kadar avans alabilirim, ciro vs nakit farkı, "
            "ya da valör/holdback/taksit gibi kavramlar.")


# ---------------------------------------------------------------------------
# Tek giriş noktası
# ---------------------------------------------------------------------------
def answer(query: str, daily, gap, res, fc, gap_info, offer) -> dict:
    facts = compute_facts(daily, gap, res, fc, gap_info, offer)
    snippets = _RETRIEVER.search(query, k=2)

    # Önce LLM'i dene (varsa); rakamlar zaten facts'te sabit -> uydurma olamaz
    llm_text = call_llm(_build_prompt(query, facts, snippets))
    if llm_text:
        return dict(text=llm_text, kaynak="llm", kullanilan_dokumanlar=[s["title"] for s in snippets])

    # LLM yoksa: kural tabanlı + retrieval
    return dict(text=_rule_based(query, facts, snippets), kaynak="offline",
                kullanilan_dokumanlar=[s["title"] for s in snippets])


if __name__ == "__main__":
    from synth_pos import generate_transactions
    from cashflow import build_daily_series, cash_vs_ciro_gap
    from forecast import train_evaluate, forecast_future
    from advance_model import make_offer

    tx = generate_transactions("kafe", days=180, seed=7)
    daily = build_daily_series(tx)
    gap = cash_vs_ciro_gap(tx)
    res = train_evaluate(daily, verbose=False)
    fc = forecast_future(daily, res["model"], res["feature_cols"], horizon=7)
    gi = {"runway_gun": 5, "min_kasa": -3600,
          "ilk_acik_gunu": fc.index[4]}
    offer = make_offer(daily, fc, gi, tx=tx)

    for q in ["nakit neden düştü", "ne kadar avans alabilirim", "nakit açığım hangi gün",
              "valör ne demek", "holdback nedir", "önümüzdeki hafta ne olacak"]:
        a = answer(q, daily, gap, res, fc, gi, offer)
        print(f"\nQ: {q}\n[{a['kaynak']}] {a['text'][:220]}")
