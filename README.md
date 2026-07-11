# 💸 KOBİ Akıllı Nakit Akışı Asistanı

> **Satışlarınızı takip etmek yetmez; paranızın kasaya ne zaman gireceğini de bilmelisiniz.**

KOBİ'ler için AI destekli bir nakit akışı asistanı. POS işlem geçmişinden gelecek
**gerçek nakit girişini** tahmin eder, olası **nakit açıklarını önceden uyarır**,
riske göre boyutlandırılmış bir **çalışma sermayesi avansı** önerir ve tüm bunları
işletme sahibinin doğal dille soru sorabildiği bir **asistan** üzerinden sunar.

🏆 **Moka United AI Hackathon** için geliştirildi — *Grup Likidite*.

---

## 🎯 Çözdüğümüz problem

Bir işletme ne kadar sattığını anında görür; ama o paranın **ne zaman ve ne kadarının**
gerçekten kasasına gireceğini göremez. Taksit, valör (T+1) ve iadeler yüzünden
**ciro ≠ kullanılabilir nakit**:

- Bir haftalık satışın aylara sarkan payı **e-ticarette ~%28**, **kafede ~%5** (ölçümümüz).
- Bu görünmezlik yüzünden çok satan bir işletme bile kısa vadede **nakitsiz kalabilir**.

Bu, Moka United'ın da işaret ettiği **parçalı raporlama, geciken tahsilat ve
finansal görünürlük eksikliği** sorununa doğrudan değiyor.

---

## ✨ Ne yapıyor?

| Yetenek | Açıklama |
|---|---|
| 📈 **Nakit tahmini** | POS geçmişinden gelecek günlerin gerçek nakit girişini öngörür (LightGBM). |
| 🔔 **Nakit açığı uyarısı** | Gider projeksiyonuyla kıyaslar, açığın hangi gün başlayacağını önceden söyler. |
| 💳 **Akıllı çalışma sermayesi** | Riske göre boyutlanmış, günlük cirodan geri ödenen avans önerir + Moka için birim ekonomi. |
| 💬 **Konuşan asistan** | "Nakit neden düştü?", "Valör ne demek?" gibi soruları doğal dille yanıtlar. |

<img width="1916" height="868" alt="Screenshot 2026-07-09 172255" src="https://github.com/user-attachments/assets/f0cff153-5f03-412a-9143-496d27f9638f" />

*Görünen ciro (kesikli) vs gerçekleşen nakit (mavi) vs tahmin + güven aralığı (yeşil).*



---

## 🧠 AI'ı nasıl ve nerede kullandık?

1. **Tahmin motoru** — POS işlem geçmişinden gelecek nakit girişini öngören bir
   **LightGBM** zaman serisi modeli (lag/takvim özellikleri, açıklanabilirlik).
   Basit mevsimsel baseline'a göre **RMSE'de ~%54 iyileşme**, **~%8 MAPE**.
2. **Asistan katmanı** — işletme verisi ve ödeme kavramları üzerinde **retrieval (RAG)**
   ile çalışan, doğal dildeki soruları yanıtlayan katman. Opsiyonel LLM (Gemini);
   anahtar yoksa kural + retrieval ile **offline** çalışır.

> **Kritik tasarım kararı:** Asistanın verdiği **her sayı doğrudan veriden hesaplanır**;
> dil modeli yalnızca cümleyi kurar. Yani model **rakam uydurmaz** — bir fintech
> ürününde güven açısından belirleyici. Avans limiti de geçmiş değil, modelin
> öngördüğü **gelecek** nakit girişine göre risk-ayarlı belirlenir.

---

## 🏗️ Mimari / akış

```
POS verisi → Ciro/Nakit ayrımı → LightGBM tahmini → Açık uyarısı → Risk-bazlı avans → Asistan (RAG + LLM)
```

| Dosya | Sorumluluk |
|---|---|
| `synth_pos.py` | Gerçekçi sentetik POS işlem üreteci (kafe / e-ticaret / b2b). |
| `cashflow.py` | **Ciro ↔ kullanılabilir nakit** ayrımı (valör, taksit, iade, komisyon). |
| `forecast.py` | Baseline + LightGBM tahmini, metrikler, güven aralığı. |
| `advance_model.py` | Avans finansal modeli: uygunluk, risk skoru, fiyatlama, holdback, birim ekonomi. |
| `knowledge_base.py` | Ödeme kavramları bilgi tabanı + TF-IDF retriever. |
| `assistant.py` | Konuşma katmanı: grounded facts + retrieval + opsiyonel LLM. |
| `streamlit_app.py` | Demo paneli (grafik, uyarı, avans kartı, sohbet popup'ı). |
| `run_demo.py` | Uçtan uca akışın konsol versiyonu. |

---

## 🚀 Nasıl çalıştırılır?

```bash
# 1) Gereksinimler
pip install -r requirements.txt

# 2) Demo paneli (tarayıcıda açılır)
streamlit run streamlit_app.py

# 3) Konsol versiyonu (aynı akış, metinsel)
python run_demo.py
```

Asistanı doğal dil moduna almak için (opsiyonel):

```bash
pip install google-generativeai
export GOOGLE_API_KEY=...        # Windows: set GOOGLE_API_KEY=...
```

Anahtar yoksa asistan **offline** (kural + retrieval) çalışır; demo yine tam işler.

---

## 📊 Sonuçlar

- **Ciro ≠ nakit, üstelik işletmeye göre değişiyor:** haftalık satışın aylara sarkan payı
  kafede ~%5, e-ticarette ~%28.
- **Tahmin:** LightGBM, mevsimsel naive baseline'a göre **RMSE'de ~%54** daha iyi, **MAPE ~%8**.
- **Avans birim ekonomisi:** risk-bazlı fiyatlama ile avans başına pozitif net katkı
  (fon maliyeti, beklenen kayıp ve ücret dengelenerek).

---

## 🎯 Pazar & etki

Hedef kitle: Türkiye'deki kart kabul eden **KOBİ ve esnaf** — ek donanım ya da yeni
müşteri gerektirmeden, zaten POS kullanan her işletmeye açılabilir. Ödeme kuruluşu
için iki gelir kapısı: çalışma sermayesi avansından **risk-bazlı gelir** ve artan
**işletme bağlılığı** (retention). Ürün, ödeme kuruluşunu salt işlem aracından
işletmenin **finansal karar ortağına** dönüştürür.

---

## ⚠️ Dürüst sınırlar (bilinçli)

- Gerçek Moka verisi olmadığı için **sentetik veri** kullanıldı; mimari, Moka'nın gerçek
  API'sine (JSON-POST, `DealerAuthentication`, `GetDealer` komisyonları) bağlanacak
  şekilde tasarlandı.
- Valör (T+1), taksit periyodu ve komisyon (MDR) varsayımları illüstratiftir; gerçek
  Moka değerleriyle kalibre edilecektir.
- Avans modeli bir prototiptir; gerçek üründe **mevzuat (BDDK) ve kredi riski
  validasyonu** gerekir.

## 🗺️ Yol haritası

- Gerçek Moka API'sinden işlem verisi + komisyon entegrasyonu
- Asistana tam RAG/LLM (BM25 → dense → hybrid + rerank) ve çok işletmeli panel
- Avans risk modelinin saha verisiyle kalibrasyonu

---

## 👥 Ekip — Grup Likidite

- **Didar Irmak Dağıdır** — İstatistik
- **Yağmur Esma Gündar** — Ekonomi

---

## 📄 Lisans

MIT — bkz. [LICENSE](LICENSE).
