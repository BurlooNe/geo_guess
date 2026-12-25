"""
Sokak Goruntusunden Ulke Tahmini - Hiperparametre Deneyleri
============================================================
Her deneyde TEK ayar degistirilir, digerleri temel degerde kalir.
Kullanim: python3 deneyler.py --epok 15
Cikti: sonuclar/deneyler.csv ve grafikler/deneyler.png
"""

import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from egit import cihaz_sec, veriyi_yukle, egit, degerlendir

TEMEL = {"katman_sayisi": 4, "taban_kanal": 32, "dropout": 0.3,
         "optimizer_adi": "adam", "ogrenme_hizi": 1e-3}

DENEYLER = [
    ("Katman sayisi", "katman_sayisi", [2, 3, 4, 5]),
    ("Optimizer",     "optimizer_adi", ["adam", "sgd", "rmsprop"]),
    ("Dropout",       "dropout",       [0.0, 0.3, 0.5]),
    ("Taban kanal",   "taban_kanal",   [16, 32, 64]),
    ("Ogrenme hizi",  "ogrenme_hizi",  [1e-2, 1e-3, 1e-4]),
]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--epok", type=int, default=15)
    a.add_argument("--yigin", type=int, default=64)
    k = a.parse_args()

    os.makedirs("sonuclar", exist_ok=True); os.makedirs("grafikler", exist_ok=True)
    cihaz = cihaz_sec()
    X, y, bolme, ulkeler = veriyi_yukle()
    print(f"[cihaz] {cihaz}  [veri] {len(y)} gorsel, {len(ulkeler)} ulke\n")

    sonuclar = []
    for baslik, anahtar, degerler in DENEYLER:
        print(f"--- {baslik} ---")
        for deger in degerler:
            ayar = dict(TEMEL); ayar[anahtar] = deger
            model_kw = {s: ayar[s] for s in ("katman_sayisi", "taban_kanal", "dropout")}
            model, gecmis = egit("cnn", X, y, bolme, len(ulkeler), cihaz,
                                 epok=k.epok, yigin=k.yigin, sessiz=True,
                                 ogrenme_hizi=ayar["ogrenme_hizi"],
                                 optimizer_adi=ayar["optimizer_adi"], **model_kw)
            test, _ = degerlendir(model, X[bolme == 2], y[bolme == 2], cihaz)
            kayit = {"deney": baslik, "ayar": anahtar, "deger": deger,
                     "dogrulama": round(gecmis["en_iyi_dogrulama"], 4),
                     "test_dogruluk": round(test["dogruluk"], 4),
                     "test_ilk3": round(test["ilk3"], 4),
                     "test_auc": round(test["auc"], 4),
                     "parametre": gecmis["parametre"], "sure": gecmis["sure_saniye"]}
            sonuclar.append(kayit)
            print(f"  {anahtar} = {str(deger):<8} dogrulama %{100*kayit['dogrulama']:.1f}  "
                  f"test %{100*kayit['test_dogruluk']:.1f}  AUC {kayit['test_auc']:.3f}  "
                  f"({kayit['sure']} sn)")
        print()

    json.dump(sonuclar, open("sonuclar/deneyler.json", "w"), indent=2)
    with open("sonuclar/deneyler.csv", "w") as f:
        basliklar = ["deney","ayar","deger","dogrulama","test_dogruluk","test_ilk3",
                     "test_auc","parametre","sure"]
        f.write(",".join(basliklar) + "\n")
        for s in sonuclar:
            f.write(",".join(str(s[b]) for b in basliklar) + "\n")

    fig, eksen = plt.subplots(1, len(DENEYLER), figsize=(4 * len(DENEYLER), 4.2), sharey=True)
    for ax, (baslik, anahtar, _) in zip(np.atleast_1d(eksen), DENEYLER):
        alt = [s for s in sonuclar if s["ayar"] == anahtar]
        etiket = [str(s["deger"]) for s in alt]
        ax.bar(etiket, [100*s["dogrulama"] for s in alt], color="#4878a8", alpha=.85,
               label="dogrulama")
        ax.plot(etiket, [100*s["test_dogruluk"] for s in alt], "o--", color="#d62728",
                label="test")
        ax.set_title(baslik); ax.grid(alpha=.3, axis="y")
        for i, s in enumerate(alt):
            ax.text(i, 100*s["dogrulama"], f"{100*s['dogrulama']:.0f}", ha="center",
                    va="bottom", fontsize=8)
    np.atleast_1d(eksen)[0].set_ylabel("Dogruluk (%)")
    np.atleast_1d(eksen)[0].legend(fontsize=8)
    fig.suptitle("Hiperparametre Deneyleri - sifirdan CNN")
    plt.tight_layout(); plt.savefig("grafikler/deneyler.png", dpi=160)

    en_iyi = max(sonuclar, key=lambda s: s["dogrulama"])
    print(f"[kaydedildi] sonuclar/deneyler.csv ve grafikler/deneyler.png")
    print(f"En iyi: {en_iyi['ayar']} = {en_iyi['deger']}  "
          f"dogrulama %{100*en_iyi['dogrulama']:.1f}, test %{100*en_iyi['test_dogruluk']:.1f}")


if __name__ == "__main__":
    main()
