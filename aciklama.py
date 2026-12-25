"""
Sokak Goruntusunden Ulke Tahmini - Modelin Neye Baktigi
========================================================
Grad-CAM: modelin kararini goruntunun hangi bolgesine dayandirdigini
isi haritasiyla gosterir.

Nasil calisir
-------------
1. Goruntu modelden gecirilir, tahmin edilen ulkenin ham skoru alinir.
2. Bu skorun, son evrisim katmanindaki ozellik haritalarina gore
   turevi hesaplanir. Buyuk turev = o kanal karari cok etkiliyor.
3. Her kanalin turev ortalamasi agirlik olur, ozellik haritalari bu
   agirliklarla toplanir. Negatifler atilir (yalnizca destekleyen
   kanitla ilgileniyoruz) ve goruntu boyutuna buyutulur.

Kullanim:
    python3 aciklama.py --model modeller/cnn.pt --ornek 12
    python3 aciklama.py --model modeller/cnn.pt --gorsel foto.jpg
"""

import argparse, os
import numpy as np
import torch
import torch.nn.functional as F
from modeller import model_kur

ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def model_yukle(yol, cihaz="cpu"):
    kayit = torch.load(yol, map_location=cihaz, weights_only=False)
    ayar = kayit["ayar"]
    model = model_kur(kayit["ad"], len(kayit["ulkeler"]),
                      katman_sayisi=ayar.get("katman_sayisi", 4),
                      taban_kanal=ayar.get("taban_kanal", 32),
                      dropout=ayar.get("dropout", 0.3),
                      govde=ayar.get("govde", "convnext"))
    model.load_state_dict(kayit["durum"])
    model.eval().to(cihaz)
    return model, kayit["ulkeler"], ayar.get("boyut", 128)


def hazirla(gorsel_uint8, cihaz="cpu"):
    x = torch.from_numpy(gorsel_uint8).unsqueeze(0).permute(0, 3, 1, 2).float() / 255.0
    return ((x - ORT) / STD).to(cihaz)


def grad_cam(model, x, sinif=None):
    """Isi haritasi ve sinif olasiliklarini dondurur."""
    model.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    skor = model(x)
    olasilik = torch.softmax(skor, dim=1)[0].detach().cpu().numpy()
    hedef = int(skor.argmax(1).item()) if sinif is None else int(sinif)
    skor[0, hedef].backward()

    ozellik = model.son_ozellik           # (1, K, h, w)
    turev = ozellik.grad
    if turev is None:
        raise RuntimeError("turev alinamadi: modelde son_ozellik saklanmiyor")
    agirlik = turev.mean(dim=(2, 3), keepdim=True)
    isi = F.relu((agirlik * ozellik).sum(dim=1, keepdim=True))
    isi = F.interpolate(isi, size=x.shape[2:], mode="bilinear", align_corners=False)
    isi = isi[0, 0].detach().cpu().numpy()
    if isi.max() > isi.min():
        isi = (isi - isi.min()) / (isi.max() - isi.min())
    return isi, olasilik, hedef


def bindir(gorsel_uint8, isi, saydamlik=0.45):
    """Isi haritasini goruntunun uzerine renkli olarak bindirir."""
    import cv2
    renkli = cv2.applyColorMap((isi * 255).astype(np.uint8), cv2.COLORMAP_JET)
    renkli = cv2.cvtColor(renkli, cv2.COLOR_BGR2RGB)
    return (saydamlik * renkli + (1 - saydamlik) * gorsel_uint8).astype(np.uint8)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    import cv2

    a = argparse.ArgumentParser()
    a.add_argument("--model", default="modeller/cnn.pt")
    a.add_argument("--ornek", type=int, default=8, help="test kumesinden kac ornek")
    a.add_argument("--gorsel", help="tek bir dosya icin isi haritasi")
    a.add_argument("--cikti", default="grafikler/isi_haritasi.png")
    k = a.parse_args()

    model, ulkeler, boyut = model_yukle(k.model)
    os.makedirs(os.path.dirname(k.cikti) or ".", exist_ok=True)

    if k.gorsel:
        from veri_hazirla import gorsel_oku
        g = gorsel_oku(k.gorsel, boyut)
        if g is None:
            raise SystemExit(f"Gorsel okunamadi: {k.gorsel}")
        isi, olasilik, hedef = grad_cam(model, hazirla(g))
        sirali = np.argsort(-olasilik)[:5]
        print(f"\n{os.path.basename(k.gorsel)} icin tahmin:")
        for s in sirali:
            print(f"  {ulkeler[s]:<24} %{100*olasilik[s]:.1f}")
        fig, eksen = plt.subplots(1, 2, figsize=(9, 4.5))
        eksen[0].imshow(g); eksen[0].set_title("Girdi")
        eksen[1].imshow(bindir(g, isi))
        eksen[1].set_title(f"Model nereye baktı\n{ulkeler[hedef]} (%{100*olasilik[hedef]:.1f})")
        for e in eksen: e.axis("off")
        plt.tight_layout(); plt.savefig(k.cikti, dpi=160)
        print(f"[kaydedildi] {k.cikti}")
        return

    d = np.load("goruntuler.npz", allow_pickle=True)
    X, y, bolme = d["X"], d["y"], d["bolme"]
    test_idx = np.where(bolme == 2)[0]
    secim = test_idx[np.linspace(0, len(test_idx) - 1, min(k.ornek, len(test_idx))).astype(int)]

    sutun = min(4, len(secim))
    satir = int(np.ceil(len(secim) / sutun))
    fig, eksen = plt.subplots(satir * 2, sutun, figsize=(3.1 * sutun, 3.3 * satir * 2))
    eksen = np.atleast_2d(eksen)
    for i, idx in enumerate(secim):
        g = X[idx]
        isi, olasilik, hedef = grad_cam(model, hazirla(g))
        dogru = int(y[idx])
        r, c = (i // sutun) * 2, i % sutun
        eksen[r, c].imshow(g); eksen[r, c].axis("off")
        eksen[r, c].set_title(f"gerçek: {ulkeler[dogru]}", fontsize=9)
        eksen[r + 1, c].imshow(bindir(g, isi)); eksen[r + 1, c].axis("off")
        isaret = "doğru" if hedef == dogru else "YANLIŞ"
        eksen[r + 1, c].set_title(f"{ulkeler[hedef]} %{100*olasilik[hedef]:.0f} ({isaret})",
                                  fontsize=9,
                                  color="#2b9159" if hedef == dogru else "#d62728")
    for j in range(len(secim), satir * sutun):
        r, c = (j // sutun) * 2, j % sutun
        eksen[r, c].axis("off"); eksen[r + 1, c].axis("off")
    fig.suptitle("Model kararını görüntünün neresine dayandırıyor?", fontsize=12)
    plt.tight_layout(h_pad=2.2, rect=[0, 0, 1, 0.97])
    plt.savefig(k.cikti, dpi=150)
    print(f"[kaydedildi] {k.cikti}")


if __name__ == "__main__":
    main()