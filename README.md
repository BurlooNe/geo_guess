# Sokak Fotoğrafından Ülke Tahmini

Derin Öğrenmeye Giriş dersi projesi.

Model, sokak düzeyinde çekilmiş bir fotoğrafın hangi ülkede çekildiğini tahmin
eder ve **kararını görüntünün neresine dayandırdığını** ısı haritasıyla gösterir.

## Neden bu problem ilginç

İnsan bu işi yaparken bilinçsizce ipuçlarına bakar: yolun hangi tarafından
gidildiği, tabela alfabesi, direk tipi, bitki örtüsü, güneşin açısı. Model de
kendi ipuçlarını bulur, ama hangilerini bulduğunu söylemez. Grad-CAM tam da
bunu açar: modelin nereye baktığını görürsün. Projenin en öğretici kısmı
doğruluk oranı değil, modelin neye takıldığıdır.

## Genişletme merdiveni

Çekirdek çalıştıktan sonra sırayla eklenebilir. Her basamak kendi başına
çalışır, yani yarıda kalsa da proje bütün kalır.

| # | Basamak | Durum |
|---|---|---|
| 1 | Ülke sınıflandırma (sıfırdan CNN) | **hazır** |
| 2 | ROC, karmaşıklık matrisi, ülke bazında başarı | **hazır** |
| 3 | Grad-CAM: modelin neye baktığı | **hazır** |
| 4 | Hazır eğitilmiş modelle karşılaştırma | **hazır** (`--model hazir`) |
| 5 | İnsanla yarışma arayüzü | **hazır** |
| 6 | Bölge/kıta tahminine inme (hiyerarşik sınıflandırma) | eklenebilir |
| 7 | Enlem-boylam regresyonu, harita üzerinde hata mesafesi | eklenebilir |
| 8 | Tabela yazısını okuyup ipucu olarak kullanma | eklenebilir |

## Veri

Klasör-başına-ülke düzenindeki her veri setiyle çalışır:

```
veri/
  Turkey/   0001.jpg ...
  Japan/    ...
```

Seçenekler:
- **GeoLocation - GeoGuessr Images (50K)** — Kaggle, ~150 ülke, 6,74 GB
- **ASEAN / GeoSEAN11K** — 11 ülke, ülke başına 1.000 görsel, dengeli, ~1 GB
- Başka bir sokak görüntüsü seti de aynı düzende olduğu sürece çalışır

`--ulke-sayisi` ve `--ulke-basina` ile veriyi küçültüp dengeleyebilirsin.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt

python3 veri_hazirla.py --klasor veri --boyut 128 --en-az 200
python3 egit.py --katman 4                 # sıfırdan CNN
python3 egit.py --model hazir --etiket hazir   # karşılaştırma
python3 grafikler.py                       # ROC, karmaşıklık matrisi, ülke başarısı
python3 aciklama.py --model modeller/cnn.pt --ornek 8   # ısı haritaları
python3 deneyler.py --epok 15              # katman / optimizer / dropout
python3 arayuz.py                          # http://127.0.0.1:5000
```

## Dosyalar

| Dosya | İş |
|---|---|
| `veri_hazirla.py` | Klasör tarama, kırpma, yeniden boyutlandırma, dengeli bölme |
| `modeller.py` | Sıfırdan evrişim blokları ve CNN; karşılaştırma için hazır model |
| `egit.py` | Eğitim, veri çoğaltma, erken durdurma, top-1/top-3, makro AUC |
| `grafikler.py` | ROC, karmaşıklık matrisi, ülke bazında başarı, eğitim eğrileri |
| `aciklama.py` | Grad-CAM: kararın hangi bölgeye dayandığı |
| `deneyler.py` | Hiperparametre deneyleri ve tablo |
| `arayuz.py` | Fotoğraf yükleme ve modelle yarışma |

## Tasarım kararları

- **Kare kırpma:** Sokak görüntüleri çok geniştir. Ortadan kare kırpmak
  gökyüzü-zemin oranını korur, kenardaki panorama bozulmasını atar.
- **Yatay çevirme var, dikey yok:** Yol sağ/sol şerit dışında simetriktir,
  ama gökyüzünün yukarıda olması modelin en güvenilir ipucudur.
- **Küresel ortalama havuzlama:** Girdi boyutundan bağımsız çalışır ve
  Grad-CAM için temiz bir kanal-ağırlık ilişkisi kurar.
- **Sınıf dengesi:** Bölme her ülke içinde ayrı yapılır, böylece az görseli
  olan ülkeler test kümesinden düşmez.

## Not
Apple Silicon'da MPS otomatik kullanılır.
