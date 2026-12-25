"""
Sokak Goruntusunden Ulke Tahmini - Grafikler
=============================================
Hocanin istedigi gorseller: karmasiklik matrisi ve ROC egrisi.
Cok sinifli oldugu icin ROC her ulke icin ayri cizilir, ustune makro
ortalama konur.

Kullanim: python3 grafikler.py
"""

import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"

SONUC, GRAFIK = "sonuclar", "grafikler"


def roc_noktalari(hedef, skor):
    duzen = np.argsort(-skor)
    h = hedef[duzen]
    dp, yp = np.cumsum(h), np.cumsum(1 - h)
    tpr = np.concatenate([[0], dp / max(h.sum(), 1)])
    fpr = np.concatenate([[0], yp / max((1 - h).sum(), 1)])
    return fpr, tpr


def alan(fpr, tpr):
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))


def karmasiklik(y, tahmin, ulkeler, etiket):
    n = len(ulkeler)
    m = np.zeros((n, n), dtype=int)
    for g, t in zip(y, tahmin):
        m[g, t] += 1
    oran = m / np.maximum(m.sum(axis=1, keepdims=True), 1)

    olcek = max(6.5, 0.45 * n)
    fig, ax = plt.subplots(figsize=(olcek, olcek * 0.92))
    im = ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels=ulkeler, rotation=90, fontsize=7)
    ax.set_yticks(range(n), labels=ulkeler, fontsize=7)
    ax.set_xlabel("Modelin tahmini"); ax.set_ylabel("Gerçek ülke")
    ax.set_title(f"Karmaşıklık Matrisi — {etiket}\n(her satır kendi içinde yüzde)")
    if n <= 14:
        for i in range(n):
            for j in range(n):
                if m[i, j]:
                    ax.text(j, i, f"{100*oran[i,j]:.0f}", ha="center", va="center",
                            fontsize=7, color="white" if oran[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.045, label="satır içi oran")
    plt.tight_layout(); plt.savefig(f"{GRAFIK}/karmasiklik_{etiket}.png", dpi=160)
    plt.close()

    # En cok karistirilan ikililer: raporun en ilginc tablosu
    karisiklik = []
    for i in range(n):
        for j in range(n):
            if i != j and m[i, j] > 0:
                karisiklik.append((oran[i, j], ulkeler[i], ulkeler[j], m[i, j]))
    karisiklik.sort(reverse=True)
    return m, karisiklik[:10]


def roc_grafigi(y, olasilik, ulkeler, etiket):
    n = len(ulkeler)
    plt.figure(figsize=(7.5, 7))
    alanlar = []
    renkler = plt.cm.turbo(np.linspace(0.05, 0.95, n))
    for s in range(n):
        hedef = (y == s).astype(float)
        if hedef.sum() == 0:
            continue
        fpr, tpr = roc_noktalari(hedef, olasilik[:, s])
        a = alan(fpr, tpr); alanlar.append(a)
        plt.plot(fpr, tpr, lw=1.1, color=renkler[s], alpha=0.75,
                 label=f"{ulkeler[s]} ({a:.2f})" if n <= 20 else None)
    makro = float(np.mean(alanlar))
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("Yanlış pozitif oranı"); plt.ylabel("Doğru pozitif oranı")
    plt.title(f"ROC Eğrileri — {etiket}\nher ülke için bire-karşı-hepsi, makro AUC = {makro:.3f}")
    if n <= 20:
        plt.legend(fontsize=8, loc="lower right")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{GRAFIK}/roc_{etiket}.png", dpi=160); plt.close()
    return makro, alanlar


def egitim_egrileri(gecmisler):
    fig, eksen = plt.subplots(1, 3, figsize=(14, 4.2))
    renk = plt.cm.tab10(np.linspace(0, 0.9, max(len(gecmisler), 1)))
    for (etiket, g), c in zip(gecmisler.items(), renk):
        epok = range(1, len(g["egitim_kayip"]) + 1)
        eksen[0].plot(epok, g["egitim_kayip"], ls="--", color=c, alpha=.7)
        eksen[0].plot(epok, g["dogrulama_kayip"], color=c, label=etiket)
        eksen[1].plot(epok, [100 * v for v in g["dogrulama_dogruluk"]], color=c, label=etiket)
        eksen[2].plot(epok, g["dogrulama_auc"], color=c, label=etiket)
    eksen[0].set_title("Kayıp (kesik: eğitim, düz: doğrulama)")
    eksen[1].set_title("Doğrulama doğruluğu (%)")
    eksen[2].set_title("Doğrulama makro AUC")
    for e in eksen:
        e.set_xlabel("Epok"); e.grid(alpha=.3); e.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{GRAFIK}/egitim_egrileri.png", dpi=160); plt.close()


def ulke_basari(y, tahmin, ulkeler, alanlar, etiket):
    """Hangi ulke iyi taniniyor, hangisi zor? Rapora cok yakisan grafik."""
    n = len(ulkeler)
    dogruluk = [float((tahmin[y == s] == s).mean()) if (y == s).sum() else 0.0 for s in range(n)]
    duzen = np.argsort(dogruluk)
    plt.figure(figsize=(8, max(4, 0.32 * n)))
    plt.barh([ulkeler[i] for i in duzen], [100 * dogruluk[i] for i in duzen],
             color="#4878a8")
    plt.axvline(100 / n, color="#d62728", ls="--", lw=1.2,
                label=f"rastgele tahmin (%{100/n:.1f})")
    plt.xlabel("Doğru tanınma oranı (%)"); plt.ylabel("")
    plt.title(f"Ülke bazında başarı — {etiket}")
    plt.yticks(fontsize=7); plt.legend(fontsize=8); plt.grid(alpha=.3, axis="x")
    plt.tight_layout(); plt.savefig(f"{GRAFIK}/ulke_basari_{etiket}.png", dpi=160)
    plt.close()
    return dogruluk


def main():
    os.makedirs(GRAFIK, exist_ok=True)
    tahminler = sorted(glob.glob(f"{SONUC}/*_tahmin.npz"))
    if not tahminler:
        raise SystemExit("Once modeli egit: python3 egit.py")

    gecmisler = {}
    for yol in tahminler:
        etiket = os.path.basename(yol).replace("_tahmin.npz", "")
        d = np.load(yol, allow_pickle=True)
        olasilik, y = d["olasilik"], d["y"]
        ulkeler = [str(u) for u in d["ulkeler"]]
        tahmin = olasilik.argmax(1)

        m, karisiklik = karmasiklik(y, tahmin, ulkeler, etiket)
        makro, alanlar = roc_grafigi(y, olasilik, ulkeler, etiket)
        dogruluk = ulke_basari(y, tahmin, ulkeler, alanlar, etiket)

        g_yol = f"{SONUC}/{etiket}_gecmis.json"
        if os.path.exists(g_yol):
            gecmisler[etiket] = json.load(open(g_yol))

        print(f"\n=== {etiket} ===")
        print(f"Genel dogruluk : %{100*(tahmin==y).mean():.1f}  "
              f"(rastgele %{100/len(ulkeler):.1f})")
        print(f"Makro AUC      : {makro:.3f}")
        en_iyi = int(np.argmax(dogruluk)); en_kotu = int(np.argmin(dogruluk))
        print(f"En iyi taninan : {ulkeler[en_iyi]} (%{100*dogruluk[en_iyi]:.0f})")
        print(f"En zor olan    : {ulkeler[en_kotu]} (%{100*dogruluk[en_kotu]:.0f})")
        if karisiklik:
            print("En cok karistirilan ikililer:")
            for oran, gercek, yanlis, adet in karisiklik[:5]:
                print(f"   {gercek} -> {yanlis}: %{100*oran:.0f} ({adet} gorsel)")

    if gecmisler:
        egitim_egrileri(gecmisler)
    print(f"\n[grafik] {GRAFIK}/ klasorune yazildi:")
    for f in sorted(os.listdir(GRAFIK)):
        print("   ", f)


if __name__ == "__main__":
    main()