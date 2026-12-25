"""
Sokak Goruntusunden Ulke Tahmini - Veri Hazirlama
==================================================
Klasor-basina-ulke duzenindeki her veri setiyle calisir:

    veri/
      Turkey/   0001.jpg 0002.jpg ...
      Japan/    ...
      Brazil/   ...

Yaptiklari:
  - klasorleri tarar, az ornegi olan ulkeleri eler
  - gorselleri tek boyuta getirip onbellege alir (egitim bundan sonra hizli)
  - egitim/dogrulama/test bolmesini SINIF DENGESINI KORUYARAK yapar
  - sinif dagilimini ve ornek goruntuleri raporlar

Kullanim:
    python3 veri_hazirla.py --klasor veri --boyut 128 --en-az 200
    python3 veri_hazirla.py --klasor veri --ulke-sayisi 12     # en kalabalik 12 ulke
"""

import argparse, json, os, random, sys
import numpy as np

UZANTILAR = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
CIKTI = "goruntuler.npz"
RASTGELE_TOHUM = 42


def klasorleri_tara(kok):
    """Her alt klasoru bir ulke sayar, icindeki gorsellerin yolunu toplar."""
    if not os.path.isdir(kok):
        sys.exit(f"Klasor yok: {kok}")
    siniflar = {}
    for ad in sorted(os.listdir(kok)):
        yol = os.path.join(kok, ad)
        if not os.path.isdir(yol):
            continue
        dosyalar = []
        for dizin, _, icerik in os.walk(yol):
            for d in icerik:
                if d.lower().endswith(UZANTILAR):
                    dosyalar.append(os.path.join(dizin, d))
        if dosyalar:
            siniflar[ad] = sorted(dosyalar)
    if not siniflar:
        sys.exit(f"{kok} altinda ulke klasoru bulunamadi. Duzen: veri/<Ulke>/<gorsel>.jpg")
    return siniflar


def sinif_sec(siniflar, en_az, ulke_sayisi, ulke_basina_tavan):
    """Az ornegi olan ulkeleri eler, istenirse en kalabalik N ulkeyi tutar."""
    secili = {a: d for a, d in siniflar.items() if len(d) >= en_az}
    atilan = len(siniflar) - len(secili)
    if atilan:
        print(f"[eleme] {en_az} gorselden az olan {atilan} ulke cikarildi")
    if ulke_sayisi:
        sirali = sorted(secili.items(), key=lambda x: -len(x[1]))[:ulke_sayisi]
        secili = dict(sirali)
        print(f"[eleme] en kalabalik {ulke_sayisi} ulke tutuldu")
    if ulke_basina_tavan:
        rng = random.Random(RASTGELE_TOHUM)
        for a in secili:
            if len(secili[a]) > ulke_basina_tavan:
                secili[a] = rng.sample(secili[a], ulke_basina_tavan)
        print(f"[denge] her ulke en fazla {ulke_basina_tavan} gorsele indirildi")
    return dict(sorted(secili.items()))


def gorsel_oku(yol, boyut):
    """Gorseli kare boyuta getirir. Genis panoramalarda ortadan kirpar."""
    import cv2
    g = cv2.imread(yol, cv2.IMREAD_COLOR)
    if g is None:
        return None
    y, x = g.shape[:2]
    # Sokak goruntuleri genelde cok genistir; ortadaki kareyi almak
    # gokyuzu-zemin oranini korur ve kenarlardaki bozulmayi atar.
    if x > y:
        bas = (x - y) // 2
        g = g[:, bas:bas + y]
    elif y > x:
        bas = (y - x) // 2
        g = g[bas:bas + x, :]
    g = cv2.resize(g, (boyut, boyut), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(g, cv2.COLOR_BGR2RGB)


def bol(n, oranlar=(0.70, 0.15, 0.15), tohum=RASTGELE_TOHUM):
    """Tek bir sinifin orneklerini uc kumeye dagitir."""
    idx = np.arange(n)
    np.random.default_rng(tohum).shuffle(idx)
    n1 = int(n * oranlar[0]); n2 = int(n * (oranlar[0] + oranlar[1]))
    kume = np.empty(n, dtype=np.int8)
    kume[idx[:n1]] = 0; kume[idx[n1:n2]] = 1; kume[idx[n2:]] = 2
    return kume


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--klasor", default="veri")
    a.add_argument("--boyut", type=int, default=128)
    a.add_argument("--en-az", type=int, default=200, help="bir ulkenin en az kac gorseli olmali")
    a.add_argument("--ulke-sayisi", type=int, help="yalnizca en kalabalik N ulkeyi kullan")
    a.add_argument("--ulke-basina", type=int, help="her ulkeden en fazla kac gorsel (denge icin)")
    a.add_argument("--cikti", default=CIKTI)
    k = a.parse_args()

    siniflar = klasorleri_tara(k.klasor)
    print(f"[tarama] {len(siniflar)} ulke, {sum(len(d) for d in siniflar.values())} gorsel")
    siniflar = sinif_sec(siniflar, k.en_az, k.ulke_sayisi, k.ulke_basina)

    ulkeler = list(siniflar)
    toplam = sum(len(d) for d in siniflar.values())
    print(f"[secim] {len(ulkeler)} ulke, {toplam} gorsel -> {k.boyut}x{k.boyut} olarak okunuyor")

    X = np.zeros((toplam, k.boyut, k.boyut, 3), dtype=np.uint8)
    y = np.zeros(toplam, dtype=np.int64)
    bolme = np.zeros(toplam, dtype=np.int8)

    yaz = 0
    bozuk = 0
    for sinif_no, ulke in enumerate(ulkeler):
        dosyalar = siniflar[ulke]
        kume = bol(len(dosyalar))
        for i, yol in enumerate(dosyalar):
            g = gorsel_oku(yol, k.boyut)
            if g is None:
                bozuk += 1
                continue
            X[yaz] = g; y[yaz] = sinif_no; bolme[yaz] = kume[i]
            yaz += 1
        print(f"  {ulke:<28} {len(dosyalar):>6} gorsel")
    X, y, bolme = X[:yaz], y[:yaz], bolme[:yaz]
    if bozuk:
        print(f"[uyari] {bozuk} gorsel okunamadi, atlandi")

    np.savez_compressed(k.cikti, X=X, y=y, bolme=bolme,
                        ulkeler=np.array(ulkeler), boyut=k.boyut)

    print("\n--- OZET ---")
    print(f"Ulke sayisi : {len(ulkeler)}")
    print(f"Gorsel      : {len(y)}")
    print(f"Egitim/Dogrulama/Test : {(bolme==0).sum()} / {(bolme==1).sum()} / {(bolme==2).sum()}")
    sayim = np.bincount(y, minlength=len(ulkeler))
    print(f"En kalabalik: {ulkeler[int(sayim.argmax())]} ({sayim.max()})")
    print(f"En az       : {ulkeler[int(sayim.argmin())]} ({sayim.min()})")
    print(f"Rastgele tahmin basarisi: %{100/len(ulkeler):.1f}")
    print(f"Kaydedildi  : {k.cikti}  ({os.path.getsize(k.cikti)/1e6:.0f} MB)")
    json.dump({"ulkeler": ulkeler, "boyut": k.boyut,
               "sayim": {u: int(s) for u, s in zip(ulkeler, sayim)}},
              open("ulkeler.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
