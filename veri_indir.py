"""
Veri Indirme Yardimcisi
========================
Veri setini indirir ve klasor-basina-ulke duzenindeki kokunu bulur.
Boylece veri_hazirla.py'ye hangi klasoru vereceginizi aramak zorunda kalmazsiniz.

Kullanim:
    # Kaggle (veri seti sayfasinin adresindeki kullanici/isim kismini yapistir)
    python3 veri_indir.py --kaggle sahibi/veri-seti-adi

    # HuggingFace
    python3 veri_indir.py --hf 0xRafie/asean-geolocation

Indirme bitince ekrana "python3 veri_hazirla.py --klasor ..." komutunu yazar.
"""

import argparse, os, sys
from collections import Counter

UZANTILAR = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def gorsel_sayisi(klasor):
    n = 0
    for _, _, dosyalar in os.walk(klasor):
        n += sum(1 for d in dosyalar if d.lower().endswith(UZANTILAR))
    return n


def ulke_kokunu_bul(kok):
    """Alt klasorlerinin cogu dogrudan gorsel iceren dizini arar.

    Veri setleri bazen fazladan bir sarmal klasorle gelir
    (versions/1/images/Turkey/...). Burada 'ulke klasorleri' seviyesini
    kendimiz buluyoruz: en cok sayida gorsel-iceren alt klasore sahip dizin.
    """
    adaylar = []
    for dizin, altlar, _ in os.walk(kok):
        if not altlar:
            continue
        dolu_alt = 0
        toplam = 0
        for a in altlar:
            n = gorsel_sayisi(os.path.join(dizin, a))
            if n > 0:
                dolu_alt += 1
                toplam += n
        if dolu_alt >= 2:
            adaylar.append((dolu_alt, toplam, dizin))
    if not adaylar:
        return None, 0, 0
    dolu_alt, toplam, dizin = max(adaylar)
    return dizin, dolu_alt, toplam


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kaggle", help="ornek: sahibi/veri-seti-adi")
    a.add_argument("--hf", help="ornek: 0xRafie/asean-geolocation")
    a.add_argument("--klasor", help="zaten indirdiysen: sadece kokunu bul")
    k = a.parse_args()

    if k.klasor:
        yol = k.klasor
    elif k.kaggle:
        try:
            import kagglehub
        except ImportError:
            sys.exit("pip install kagglehub")
        print(f"[indirme] Kaggle: {k.kaggle}")
        yol = kagglehub.dataset_download(k.kaggle)
    elif k.hf:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            sys.exit("pip install huggingface_hub")
        print(f"[indirme] HuggingFace: {k.hf}")
        yol = snapshot_download(repo_id=k.hf, repo_type="dataset")
    else:
        sys.exit("--kaggle, --hf ya da --klasor ver")

    print(f"[indirme] klasor: {yol}")
    kok, ulke_sayisi, gorsel = ulke_kokunu_bul(yol)
    if not kok:
        print("\n[uyari] Ulke klasorleri bulunamadi.")
        print("Veri seti 'ulke adi / gorseller' duzeninde olmali. Icerik:")
        for dizin, altlar, dosyalar in os.walk(yol):
            print("  ", dizin, f"({len(altlar)} klasor, {len(dosyalar)} dosya)")
            break
        return

    sayim = Counter()
    for ad in sorted(os.listdir(kok)):
        tam = os.path.join(kok, ad)
        if os.path.isdir(tam):
            n = gorsel_sayisi(tam)
            if n:
                sayim[ad] = n

    print(f"\n--- BULUNDU ---")
    print(f"Kok klasor : {kok}")
    print(f"Ulke       : {ulke_sayisi}")
    print(f"Gorsel     : {gorsel}")
    print("En kalabalik 8 ulke:")
    for ad, n in sayim.most_common(8):
        print(f"   {ad:<28} {n}")
    az = sum(1 for n in sayim.values() if n < 200)
    if az:
        print(f"({az} ulkede 200'den az gorsel var, --en-az ile elenecek)")

    print("\nSimdi su komutu calistir:")
    print(f'   python3 veri_hazirla.py --klasor "{kok}" --boyut 128 --en-az 200')
    if ulke_sayisi > 20:
        print("Daha hizli bir baslangic icin ulke sayisini sinirla:")
        print(f'   python3 veri_hazirla.py --klasor "{kok}" --boyut 128 --ulke-sayisi 15 --ulke-basina 600')


if __name__ == "__main__":
    main()
