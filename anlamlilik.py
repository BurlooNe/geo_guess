"""
Modeller Arasindaki Farkin Istatistiksel Anlamliligi
=====================================================
Iki model ayni test kumesinde degerlendirildigi icin karsilastirma
ESLESMIS'tir. Esleşmis karsilastirmada dogru arac McNemar testidir:
yalnizca iki modelin AYRISTIGI ornekler sayilir.

    b = A dogru, B yanlis
    c = A yanlis, B dogru
    H0: b ve c ayni dagilimdan gelir (modeller esit)

Kucuk orneklemde kesin binom testi, buyukte surekliluk duzeltmeli
ki-kare kullanilir.

Ayrica her modelin dogrulugu icin %95 guven araligi (Wilson) verilir.

Kullanim:  python3 anlamlilik.py
Cikti   :  sonuclar/anlamlilik.txt
"""

import glob, itertools, math, os
import numpy as np

SONUC = "sonuclar"


def wilson(basari, n, z=1.96):
    """Oran icin Wilson guven araligi (normal yaklasimdan daha guvenilir)."""
    if n == 0:
        return (0.0, 0.0)
    p = basari / n
    payda = 1 + z * z / n
    merkez = (p + z * z / (2 * n)) / payda
    yari = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / payda
    return (merkez - yari, merkez + yari)


def binom_kuyruk(k, n, p=0.5):
    """Iki yanli kesin binom testi p-degeri."""
    if n == 0:
        return 1.0
    def tekil(i):
        return math.comb(n, i) * p ** i * (1 - p) ** (n - i)
    gozlenen = tekil(k)
    toplam = sum(tekil(i) for i in range(n + 1) if tekil(i) <= gozlenen + 1e-12)
    return min(1.0, toplam)


def mcnemar(dogru_a, dogru_b):
    b = int(np.sum(dogru_a & ~dogru_b))     # yalnizca A dogru
    c = int(np.sum(~dogru_a & dogru_b))     # yalnizca B dogru
    n = b + c
    if n == 0:
        return b, c, 1.0, "fark yok"
    if n < 25:
        p = binom_kuyruk(min(b, c), n)
        yontem = "kesin binom"
    else:
        ki = (abs(b - c) - 1) ** 2 / n      # sureklilik duzeltmeli
        p = math.erfc(math.sqrt(ki / 2))
        yontem = "ki-kare (duzeltmeli)"
    return b, c, p, yontem


def main():
    dosyalar = sorted(glob.glob(f"{SONUC}/*_tahmin.npz"))
    if len(dosyalar) < 1:
        raise SystemExit("Tahmin dosyasi yok. Once modelleri egit.")

    modeller = {}
    for yol in dosyalar:
        ad = os.path.basename(yol).replace("_tahmin.npz", "")
        d = np.load(yol, allow_pickle=True)
        modeller[ad] = (d["olasilik"].argmax(1) == d["y"], d["y"])

    satirlar = []
    satirlar.append("MODEL DOGRULUKLARI VE %95 GUVEN ARALIKLARI (Wilson)")
    satirlar.append("-" * 62)
    for ad, (dogru, y) in modeller.items():
        n = len(y); k = int(dogru.sum())
        alt, ust = wilson(k, n)
        satirlar.append(f"{ad:<14} {k}/{n} = %{100*k/n:5.1f}   "
                        f"%95 GA [%{100*alt:.1f}, %{100*ust:.1f}]")

    satirlar.append("")
    satirlar.append("ESLESMIS KARSILASTIRMA (McNemar testi)")
    satirlar.append("-" * 62)
    satirlar.append(f"{'karsilastirma':<28}{'b':>5}{'c':>5}{'p':>10}  sonuc")
    for a, b_ad in itertools.combinations(modeller, 2):
        da, _ = modeller[a]; db, _ = modeller[b_ad]
        if len(da) != len(db):
            satirlar.append(f"{a} vs {b_ad}: test kumeleri farkli, atlandi")
            continue
        bb, cc, p, yontem = mcnemar(da, db)
        karar = "ANLAMLI (p<0.05)" if p < 0.05 else "anlamli degil"
        satirlar.append(f"{a + ' vs ' + b_ad:<28}{bb:>5}{cc:>5}{p:>10.4f}  {karar}")
    satirlar.append("")
    satirlar.append("b = yalnizca birinci model dogru, c = yalnizca ikinci model dogru")

    metin = "\n".join(satirlar)
    print(metin)
    os.makedirs(SONUC, exist_ok=True)
    open(f"{SONUC}/anlamlilik.txt", "w").write(metin + "\n")
    print(f"\n[kaydedildi] {SONUC}/anlamlilik.txt")


if __name__ == "__main__":
    main()
