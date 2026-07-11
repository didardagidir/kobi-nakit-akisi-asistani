"""
knowledge_base.py
-----------------
Asistanın "bildiği" kavramlar + hafif bir retriever (TF-IDF).

İki tür soru var:
  - SAYISAL ("nakit açığım hangi gün?") -> veriden hesaplanır (assistant.py)
  - KAVRAMSAL ("valör ne demek?", "holdback nedir?") -> buradan retrieve edilir

Not: Dokümanlar genel ödeme kavramlarını KENDİ sözcüklerimizle anlatır
(Moka'nın metinleri kopyalanmaz). Gerçek sürümde Moka'nın ürün dokümantasyonu
buraya eklenir.

Retriever şu an TF-IDF (offline, bağımsız). Didar'ın gerçek projesindeki
BM25 -> dense -> hybrid + rerank pipeline'ı `Retriever.search` içine takılabilir
(işaretli).
"""

from __future__ import annotations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCS = [
    dict(id="valor", title="Valör / T+1",
         text="Valör, bir kart işleminin tutarının işletmenin hesabına geçtiği "
              "gündür. Peşin satışlarda para genellikle işlemi izleyen ilk iş günü "
              "(T+1) hesaba geçer. Bu yüzden bugün yapılan satışın nakdi bugün değil, "
              "ertesi gün elde olur."),
    dict(id="taksit", title="Taksitli satış ve tahsilatın yayılması",
         text="Taksitli bir satışta işletme parayı tek seferde değil, taksit sayısı "
              "kadar aya yayılı olarak alır. Örneğin 6 taksitli bir satışta tutarın "
              "yaklaşık altıda biri her ay hesaba geçer. Bu nedenle ciro (satış anında "
              "görünen tutar) ile kullanılabilir nakit (hesaba gerçekten geçen tutar) "
              "aynı gün ve aynı miktarda olmaz."),
    dict(id="ciro_nakit", title="Ciro ile kullanılabilir nakit farkı",
         text="Ciro, yapılan satışların toplamıdır ve panelde hemen görünür. "
              "Kullanılabilir nakit ise valör, taksit yayılımı, iade ve komisyon "
              "sonrası hesaba fiilen geçen tutardır. İşletme çok sattığı halde "
              "kısa vadede elindeki nakit düşük olabilir; asistanın amacı bu farkı "
              "önceden göstermektir."),
    dict(id="chargeback", title="Chargeback (ters ibraz)",
         text="Chargeback, bir kart sahibinin işleme itiraz etmesi sonucu tutarın "
              "işletmeden geri alınmasıdır. Nakit girişi değil, çıkışı yaratır ve "
              "yüksek chargeback oranı işletmenin risk profilini bozar."),
    dict(id="mdr", title="Komisyon (MDR)",
         text="MDR, her kart işleminden kesilen komisyon oranıdır. İşletmenin eline "
              "geçen net tutar, satış tutarından bu komisyon düşülerek bulunur. "
              "Komisyon oranı sektöre ve anlaşmaya göre değişir."),
    dict(id="holdback", title="Holdback ile çalışma sermayesi avansı",
         text="Holdback, avansın geri ödemesinin sabit taksitle değil, günlük kart "
              "cirosunun bir yüzdesi otomatik kesilerek yapılması yöntemidir. Ciro "
              "yüksek günlerde daha çok, düşük günlerde daha az kesilir; bu işletmeyi "
              "boğmaz ve temerrüt riskini azaltır. Toplam borç bitene kadar sürer."),
    dict(id="factor", title="Factor rate (çarpan)",
         text="Çalışma sermayesi avansları genellikle faizle değil factor rate ile "
              "fiyatlanır. Toplam geri ödeme, avansın factor ile çarpımıdır; örneğin "
              "1.20 factor, 100 birim avans için 120 birim geri ödeme demektir. "
              "Riski yüksek işletmeye daha yüksek factor uygulanır."),
    dict(id="runway", title="Nakit açığı ve runway",
         text="Runway, mevcut kasa ve beklenen nakit girişiyle işletmenin kaç gün "
              "gideri karşılayabileceğidir. Beklenen nakit girişi sabit giderlerin "
              "altına inince nakit açığı oluşur; asistan bu açığın hangi gün "
              "başlayacağını önceden tahmin eder."),
]


class Retriever:
    """TF-IDF tabanlı basit retriever. search() en ilgili dokümanları döner."""

    def __init__(self, docs=DOCS):
        self.docs = docs
        corpus = [f"{d['title']}. {d['text']}" for d in docs]
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 2, min_score: float = 0.05):
        # >>> Didar'ın BM25->dense->hybrid+rerank pipeline'ı buraya takılabilir <<<
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [dict(self.docs[i], score=float(sims[i]))
                for i in order if sims[i] >= min_score]


if __name__ == "__main__":
    r = Retriever()
    for q in ["valör ne demek", "holdback nedir", "neden param geç geliyor", "hava durumu"]:
        hits = r.search(q)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  [{h['score']:.2f}] {h['title']}")
        if not hits:
            print("  (ilgili doküman yok)")
