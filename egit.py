"""
Sokak Goruntusunden Ulke Tahmini - Egitim
==========================================
Kullanim:
    python3 egit.py                      # sifirdan CNN
    python3 egit.py --model hazir        # karsilastirma icin hazir model
    python3 egit.py --katman 5 --dropout 0.4 --optimizer rmsprop

Cikti: modeller/<ad>.pt, sonuclar/<ad>_gecmis.json, sonuclar/<ad>_tahmin.npz
"""

import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from modeller import model_kur, parametre_sayisi

VERI = "goruntuler.npz"
MODEL_KLASORU, SONUC_KLASORU = "modeller", "sonuclar"
# ImageNet ortalama/standart sapmasi: hazir model bunu bekler, sifirdan
# kurdugumuz model icin de makul bir olceklemedir.
ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cihaz_sec():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def veriyi_yukle():
    if not os.path.exists(VERI):
        raise SystemExit(f"{VERI} yok. Once: python3 veri_hazirla.py --klasor veri")
    d = np.load(VERI, allow_pickle=True)
    return d["X"], d["y"], d["bolme"], [str(u) for u in d["ulkeler"]]


def olcekle(yigin_uint8, cihaz):
    """uint8 HWC -> normalize edilmis float CHW

    Girdi zaten cihazda bir tensor olabilir; o zaman kopyalama yapilmaz.
    """
    if not torch.is_tensor(yigin_uint8):
        yigin_uint8 = torch.from_numpy(yigin_uint8)
    if yigin_uint8.device != torch.device(cihaz):
        yigin_uint8 = yigin_uint8.to(cihaz)
    x = yigin_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    return (x - ORT.to(cihaz)) / STD.to(cihaz)


def cihaza_tasi(X, cihaz):
    """Goruntuleri bir kez cihaza tasir.

    Eskiden her yiginda numpy dizisinden parca kopyalanip cihaza
    gonderiliyordu; asil darbogaz buydu. Veri uint8 oldugu icin
    9.000 goruntu ~440 MB tutar ve paylasimli bellege rahat sigar.
    Sigmazsa sessizce eski yonteme donulur.
    """
    try:
        return torch.from_numpy(np.ascontiguousarray(X)).to(cihaz)
    except Exception as hata:
        print(f"[uyari] veri cihaza tasinamadi ({hata}); yigin yigin kopyalanacak")
        return X


def cogalt(x):
    """Egitimde cesitlilik: yatay cevirme, kaydirma, parlaklik/kontrast.

    Sokak goruntusunde yatay cevirme guvenlidir (yol sag/sol serit disinda
    simetriktir). Dikey cevirme YAPILMAZ: gokyuzunun yukarida olmasi
    modelin en guvenilir ipucudur.
    """
    n = x.shape[0]
    cevir = torch.rand(n, device=x.device) < 0.5
    x[cevir] = torch.flip(x[cevir], dims=[3])

    kaydirma = 8
    if kaydirma:
        dolgulu = F.pad(x, (kaydirma,) * 4, mode="reflect")
        dx, dy = np.random.randint(0, 2 * kaydirma, size=2)
        x = dolgulu[:, :, dy:dy + x.shape[2], dx:dx + x.shape[3]]

    parlaklik = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    kontrast = 1.0 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    return (x + parlaklik) * kontrast


def coklu_auc(y, olasilik):
    """Her sinif icin bire-karsi-hepsi AUC, sonra ortalamasi (makro AUC)."""
    sonuc = []
    for s in range(olasilik.shape[1]):
        hedef = (y == s).astype(np.float64)
        if hedef.sum() == 0 or hedef.sum() == len(hedef):
            continue
        skor = olasilik[:, s]
        sira = skor.argsort().argsort().astype(np.float64) + 1
        p, n = hedef.sum(), len(hedef) - hedef.sum()
        sonuc.append((sira[hedef == 1].sum() - p * (p + 1) / 2) / (p * n))
    return float(np.mean(sonuc)) if sonuc else float("nan")


@torch.no_grad()
def degerlendir(model, X, y, cihaz, yigin=128):
    model.eval()
    olasiliklar = []
    for i in range(0, len(y), yigin):
        x = olcekle(X[i:i + yigin], cihaz)
        olasiliklar.append(torch.softmax(model(x), dim=1).float().cpu())
    o = torch.cat(olasiliklar).numpy()
    tahmin = o.argmax(1)
    ilk3 = np.argsort(-o, axis=1)[:, :3]
    return {
        "dogruluk": float((tahmin == y).mean()),
        "ilk3": float(np.mean([y[i] in ilk3[i] for i in range(len(y))])),
        "auc": coklu_auc(y, o),
        "kayip": float(F.nll_loss(torch.log(torch.tensor(o) + 1e-9),
                                  torch.tensor(y)).item()),
    }, o


def egit(ad, X, y, bolme, sinif_sayisi, cihaz, epok=30, yigin=64,
         ogrenme_hizi=1e-3, optimizer_adi="adam", sabir=6, sessiz=False, **kw):
    """kw icinde dondur=False verilirse hazir modelin govdesi de egitilir."""
    model = model_kur(ad, sinif_sayisi, **kw).to(cihaz)
    parametreler = [p for p in model.parameters() if p.requires_grad]
    opt = {
        "adam": lambda: torch.optim.Adam(parametreler, lr=ogrenme_hizi),
        "sgd": lambda: torch.optim.SGD(parametreler, lr=ogrenme_hizi, momentum=0.9),
        "rmsprop": lambda: torch.optim.RMSprop(parametreler, lr=ogrenme_hizi),
    }[optimizer_adi]()
    plan = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    kayip_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Egitim ve dogrulama kumeleri bir kez cihaza tasinir
    Xe = cihaza_tasi(X[bolme == 0], cihaz)
    ye = torch.from_numpy(y[bolme == 0]).to(cihaz)
    Xd = cihaza_tasi(X[bolme == 1], cihaz)
    yd = y[bolme == 1]
    n_egitim = len(ye)
    cihazda = torch.is_tensor(Xe)
    gecmis = {"egitim_kayip": [], "dogrulama_kayip": [],
              "dogrulama_dogruluk": [], "dogrulama_auc": []}
    en_iyi, en_iyi_durum, bekleme = -1.0, None, 0
    basla = time.time()

    for e in range(1, epok + 1):
        model.train()
        karisik = (torch.randperm(n_egitim, device=cihaz) if cihazda
                   else np.random.permutation(n_egitim))
        toplam = 0.0
        for i in range(0, n_egitim, yigin):
            idx = karisik[i:i + yigin]
            x = cogalt(olcekle(Xe[idx], cihaz))
            hedef = ye[idx]
            opt.zero_grad()
            kayip = kayip_fn(model(x), hedef)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(parametreler, 5.0)
            opt.step()
            toplam += kayip.item() * len(idx)
        egitim_kayip = toplam / n_egitim
        d, _ = degerlendir(model, Xd, yd, cihaz)
        plan.step(d["kayip"])
        gecmis["egitim_kayip"].append(egitim_kayip)
        gecmis["dogrulama_kayip"].append(d["kayip"])
        gecmis["dogrulama_dogruluk"].append(d["dogruluk"])
        gecmis["dogrulama_auc"].append(d["auc"])
        if not sessiz:
            print(f"  epok {e:3d}  egitim kayip {egitim_kayip:.4f}  "
                  f"dogrulama kayip {d['kayip']:.4f}  dogruluk %{100*d['dogruluk']:.1f}  "
                  f"ilk3 %{100*d['ilk3']:.1f}  AUC {d['auc']:.4f}")
        if d["dogruluk"] > en_iyi + 1e-5:
            en_iyi, bekleme = d["dogruluk"], 0
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bekleme += 1
            if bekleme >= sabir:
                if not sessiz:
                    print(f"  (erken durdurma: {sabir} epoktur dogrulama dogrulugu artmiyor)")
                break
    if en_iyi_durum:
        model.load_state_dict(en_iyi_durum)
    gecmis.update({"sure_saniye": round(time.time() - basla, 1),
                   "parametre": parametre_sayisi(model),
                   "en_iyi_dogrulama": en_iyi})
    return model, gecmis


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="cnn", choices=["cnn", "hazir"])
    a.add_argument("--epok", type=int, default=30)
    a.add_argument("--yigin", type=int, default=64)
    a.add_argument("--ogrenme-hizi", type=float, default=1e-3)
    a.add_argument("--optimizer", default="adam", choices=["adam", "sgd", "rmsprop"])
    a.add_argument("--katman", type=int, default=4)
    a.add_argument("--taban-kanal", type=int, default=32)
    a.add_argument("--dropout", type=float, default=0.3)
    a.add_argument("--etiket", help="kayit adi (varsayilan: model adi)")
    a.add_argument("--ince-ayar", action="store_true",
                   help="hazir modelde govdeyi de egit (adil karsilastirma icin)")
    k = a.parse_args()

    os.makedirs(MODEL_KLASORU, exist_ok=True); os.makedirs(SONUC_KLASORU, exist_ok=True)
    cihaz = cihaz_sec(); print(f"[cihaz] {cihaz}")
    X, y, bolme, ulkeler = veriyi_yukle()
    print(f"[veri] {len(y)} gorsel, {len(ulkeler)} ulke, {X.shape[1]}x{X.shape[2]} piksel")
    print(f"[veri] egitim {(bolme==0).sum()}, dogrulama {(bolme==1).sum()}, test {(bolme==2).sum()}")
    print(f"[veri] rastgele tahmin basarisi %{100/len(ulkeler):.1f}")

    etiket = k.etiket or k.model
    print(f"\n=== {etiket} egitiliyor ===")
    model, gecmis = egit(k.model, X, y, bolme, len(ulkeler), cihaz,
                         epok=k.epok, yigin=k.yigin, ogrenme_hizi=k.ogrenme_hizi,
                         optimizer_adi=k.optimizer, katman_sayisi=k.katman,
                         taban_kanal=k.taban_kanal, dropout=k.dropout,
                         dondur=not k.ince_ayar)
    test, olasilik = degerlendir(model, X[bolme == 2], y[bolme == 2], cihaz)
    print(f"  TEST -> dogruluk %{100*test['dogruluk']:.1f}  ilk3 %{100*test['ilk3']:.1f}  "
          f"AUC {test['auc']:.4f}  ({gecmis['parametre']:,} parametre, {gecmis['sure_saniye']} sn)")

    torch.save({"durum": model.state_dict(), "ad": k.model, "ulkeler": ulkeler,
                "ayar": {"katman_sayisi": k.katman, "taban_kanal": k.taban_kanal,
                         "dropout": k.dropout, "boyut": int(X.shape[1])}},
               f"{MODEL_KLASORU}/{etiket}.pt")
    np.savez(f"{SONUC_KLASORU}/{etiket}_tahmin.npz",
             olasilik=olasilik, y=y[bolme == 2], ulkeler=np.array(ulkeler))
    gecmis["test"] = test
    json.dump(gecmis, open(f"{SONUC_KLASORU}/{etiket}_gecmis.json", "w"), indent=2)


if __name__ == "__main__":
    main()