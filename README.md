# Otel ve Restoran Geri Bildirimleri - Rol 2

Bu klasor, ekipteki 2. uye icin on isleme ve oznitelik cikarma adimini hazirlar.

Bu rol kapsaminda pipeline artik hem Turkce hem de Ingilizce metinleri isleyebilir.

## Beklenen veri formati

CSV dosyasi en az su sutunlara sahip olmali:

- `text`: Musteri yorumu
- `label`: `pozitif`, `negatif` veya `notr`

Ingilizce etiketler de otomatik desteklenir:

- `positive` -> `pozitif`
- `negative` -> `negatif`
- `neutral` -> `notr`

Sistem su yaygin sutun adlarini da otomatik taniyabilir:

- Metin icin: `text`, `yorum`, `comment`, `review`, `sentence`, `cumle`, `metin`
- Etiket icin: `label`, `etiket`, `sentiment`, `duygu`, `sinif`, `class`

## Yapilan islemler

- Metni kucuk harfe cevirme ve noktalama temizligi
- Tokenization
- Otomatik dil tespiti (`tr` / `en`)
- Dile uygun stop-word removal
- Basit stemming
- TF-IDF veya Bag-of-Words ile sayisallastirma
- CSV ayiracini otomatik algilama
- Etiket dogrulama
- Vectorizer ve sparse matrix kaydetme

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Calistirma

Ornek veri ile TF-IDF:

```bash
python3 src/preprocessing_pipeline.py --input data/veriseti_ornek.csv --method tfidf
```

Bag-of-Words ile:

```bash
python3 src/preprocessing_pipeline.py --input data/veriseti_ornek.csv --method bow
```

Gercek veri geldiginde, 1. uyenin hazirladigi dosyayi `data/veriseti.csv` olarak koyup su komutu calistirabilirsiniz:

```bash
python3 src/preprocessing_pipeline.py --input data/veriseti.csv --method tfidf
```

Istersen dili acikca da verebilirsin:

```bash
python3 src/preprocessing_pipeline.py --input data/veriseti.csv --language en --method tfidf
```

Eger sutun adlari farkliysa acikca verebilirsiniz:

```bash
python3 src/preprocessing_pipeline.py --input data/veriseti.csv --text-column yorum --label-column etiket --method tfidf
```

## Uretilen ciktilar

- `outputs/processed_dataset.csv`: temizlenmis metinler
- `outputs/tfidf_features.csv` veya `outputs/bow_features.csv`: sayisal oz nitelikler
- `outputs/tfidf_features_sparse.npz` veya `outputs/bow_features_sparse.npz`: ML tarafina uygun sparse matris
- `outputs/tfidf_vocabulary.txt` veya `outputs/bow_vocabulary.txt`: sozluk
- `outputs/tfidf_vectorizer.pkl` veya `outputs/bow_vectorizer.pkl`: tekrar kullanilabilir vectorizer
- `outputs/preprocessing_summary.json`: veri ve etiket ozet bilgisi

## Veri geldigi an yapilacak tek sey

1. `data/veriseti.csv` dosyasini kendi verinle degistir.
2. `python3 src/preprocessing_pipeline.py --input data/veriseti.csv --method tfidf` komutunu calistir.
3. ML asamasi icin `outputs/` altindaki dosyalari kullan.

## Not

Bu stemming yaklasimi hafif bir heuristik tabanlidir. Daha akademik bir genisletme istenirse Turkce icin Zemberek veya Zeyrek, Ingilizce icin NLTK ya da spaCy tabanli gercek lemmatization eklenebilir.
