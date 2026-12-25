"""
Sokak Goruntusunden Ulke Tahmini - Guclendirilmis Egitim
=========================================================
Onceki egitime gore degisenler (sentetik veri YOK):
  1. Genis girdi : goruntunun ortasindaki kare degil, tamami kullanilir (192x448).
  2. Daha cok gercek veri : klasorlerde kullanilmayan goruntuler egitime eklenir.
     Dogrulama ve test kumeleri onceki modellerle BIREBIR AYNIDIR.
  3. Yatay cevirme yok : cevirmek trafigin sag/sol yonunu ve yazilari bozar.
  4. Goruntu basina yakinlastirma, kaydirma ve renk degisimi.
  5. ImageNet uzerinde on egitimli ConvNeXt-Tiny (yavas kalirsa ResNet-50).
Model secimi dogrulama kumesiyle yapilir, test kumesi en sonda bir kez olculur.

Kullanim:
    python3 guclu.py --klasor "veri/setinin/yolu"
Ctrl+C ile erken durdurulursa o ana kadarki en iyi model kaydedilir.
"""
import argparse, json, math, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from egit import ORT, STD, cihaz_sec, coklu_auc
from modeller import model_kur
from veri_hazirla import bol, klasorleri_tara, sinif_sec
from veri_indir import ulke_kokunu_bul

YUK, GEN = 192, 448
ONBELLEK, BILGI = "goruntuler_genis.npy", "goruntuler_genis_bilgi.npz"
TOHUM = 42


def genis_olcekle(g, sabit=True):
    """Goruntuyu YUK yuksekligine getirir. sabit=False ise dar fotograflar
    yanlardan kirpilmaz ve gerilmez, kendi genislikleriyle kullanilir."""
    import cv2
    y, x = g.shape[:2]
    if not sabit and x / y < GEN / YUK:
        if x < y:
            b = (y - x) // 2; g = g[b:b + x]; y = x
        en = max(YUK, int(round(YUK * x / y / 32)) * 32)
        return cv2.resize(g, (en, YUK), interpolation=cv2.INTER_AREA)
    oran = max(GEN / x, YUK / y)
    kx, ky = min(x, round(GEN / oran)), min(y, round(YUK / oran))
    bx, by = (x - kx) // 2, (y - ky) // 2
    return cv2.resize(g[by:by + ky, bx:bx + kx], (GEN, YUK), interpolation=cv2.INTER_AREA)


def _oku(yol):
    import cv2
    g = cv2.imread(yol, cv2.IMREAD_COLOR)
    return None if g is None else cv2.cvtColor(genis_olcekle(g), cv2.COLOR_BGR2RGB)


def eski_kume_dogrula(yollar, eski):
    """Dosya listesi, goruntuler.npz ile ayni goruntuleri mi gosteriyor?"""
    from veri_hazirla import gorsel_oku
    boyut = eski["X"].shape[1]
    for i in np.linspace(0, len(yollar) - 1, 60).astype(int):
        g = gorsel_oku(yollar[i], boyut)
        if g is None or np.abs(g.astype(int) - eski["X"][i].astype(int)).mean() > 2:
            return False
    return True


def ozet_bit(X):
    """Neredeyse ayni goruntuleri bulmak icin 256 bitlik fark ozeti."""
    import cv2
    b = np.empty((len(X), 256), np.float32)
    for i in range(len(X)):
        k = cv2.resize(cv2.cvtColor(X[i], cv2.COLOR_RGB2GRAY), (17, 16),
                       interpolation=cv2.INTER_AREA).astype(int)
        b[i] = np.where(k[:, 1:] > k[:, :-1], 1, -1).ravel()
    return b


def onbellek_kur(klasor, ulke_basina):
    if not os.path.exists("goruntuler.npz"):
        sys.exit("goruntuler.npz yok. Bu dosyayi proje klasorunun icinde calistir.")
    eski = np.load("goruntuler.npz", allow_pickle=True)
    eski = {a: eski[a] for a in ("X", "y", "bolme", "ulkeler")}
    ulkeler = [str(u) for u in eski["ulkeler"]]
    tavan = int(np.bincount(eski["y"]).max())

    klasor = ulke_kokunu_bul(os.path.expanduser(klasor))[0] or klasor
    print(f"[klasor] {klasor}")
    tum = klasorleri_tara(klasor)
    secili = sinif_sec(tum, 200 if tavan >= 200 else 1, len(ulkeler), tavan)
    if list(secili) != ulkeler:
        sys.exit(f"Klasordeki ulkeler goruntuler.npz ile uyusmuyor.\n"
                 f"  npz   : {ulkeler}\n  klasor: {list(secili)}\n"
                 "--klasor, ulke klasorlerinin dogrudan icinde durdugu klasor olmali.")
    yollar, y, bolme = [], [], []
    for s, u in enumerate(ulkeler):
        yollar += secili[u]; y += [s] * len(secili[u]); bolme += list(bol(len(secili[u])))
    if len(yollar) != len(eski["y"]) or not np.array_equal(bolme, eski["bolme"]) \
            or not eski_kume_dogrula(yollar, eski):
        sys.exit("Test kumesi goruntuler.npz ile ayni cikmadi; adil karsilastirma icin durdum. "
                 "Bu ciktinin tamamini bana gonder.")
    print("[kontrol] dogrulama ve test kumeleri onceki modellerle ayni")

    rng = np.random.default_rng(TOHUM); ek = 0
    for s, u in enumerate(ulkeler):
        var = set(secili[u]); kalan = [d for d in tum[u] if d not in var]
        egitimde = sum(1 for a, b in zip(y, bolme) if a == s and b == 0)
        n = min(len(kalan), max(0, ulke_basina - egitimde))
        for j in rng.choice(len(kalan), n, replace=False) if n else []:
            yollar.append(kalan[j]); y.append(s); bolme.append(0)
        ek += n
    print(f"[veri] egitime {ek} yeni gercek goruntu eklendi")

    N = len(yollar); gb = N * YUK * GEN * 3 / 1e9
    if shutil.disk_usage(".").free / 1e9 < gb + 2:
        sys.exit(f"Diskte yer yok: {gb:.1f} GB gerekiyor. --ulke-basina 420 ile dene.")
    print(f"[onbellek] {N} goruntu okunuyor ({gb:.1f} GB, bir kez yapilir)")
    gecici = ONBELLEK + ".yarim"
    X = np.lib.format.open_memmap(gecici, "w+", np.uint8, (N, YUK, GEN, 3))
    y, bolme = np.array(y), np.array(bolme, dtype=np.int8)
    with ThreadPoolExecutor(8) as havuz:
        for bas in range(0, N, 256):
            for i, g in enumerate(havuz.map(_oku, yollar[bas:bas + 256])):
                if g is None:
                    bolme[bas + i] = 3
                else:
                    X[bas + i] = g
            if bas // 256 % 8 == 0:
                print(f"\r  {min(bas + 256, N)}/{N}", end="", flush=True)
    print()
    # Test/dogrulamadaki bir goruntunun neredeyse aynisi egitimde kalmasin
    b = ozet_bit(X); eg = np.where(bolme == 0)[0]; dt = np.where((bolme == 1) | (bolme == 2))[0]
    benzer = np.zeros(len(eg), bool); testte = np.zeros(len(dt), bool)
    for j in range(0, len(eg), 2048):
        uzak = (256 - b[eg[j:j + 2048]] @ b[dt].T) / 2
        benzer[j:j + 2048] = (uzak <= 12).any(1); testte |= (uzak <= 12).any(0)
    bolme[eg[benzer]] = 3
    print(f"[sizinti] dogrulama/testteki {int(testte.sum())} goruntunun egitimde cok benzeri vardi; "
          f"{int(benzer.sum())} egitim goruntusu cikarildi")
    X.flush(); del X
    os.replace(gecici, ONBELLEK)
    np.savez(BILGI, y=y, bolme=bolme, ulkeler=np.array(ulkeler), ulke_basina=ulke_basina)


def yigin_al(X, idx, cihaz):
    x = torch.from_numpy(np.stack([X[i] for i in idx])).to(cihaz)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    return (x - ORT.to(cihaz)) / STD.to(cihaz)


@torch.no_grad()
def cogalt(x, rng):
    """Goruntu basina yakinlastirma + kaydirma + renk. Yatay cevirme YOK."""
    n, c = x.shape[0], x.device
    if rng.random() < 0.3:                       # dar kadraj: disaridan gelen fotograflar icin
        en = int(rng.choice([224, 288, 352])); b = int(rng.integers(0, x.shape[3] - en + 1))
        x = x[:, :, :, b:b + en]
    olcek = 1 - 0.4 * torch.rand(n, device=c)    # 1.0 = tamami, 0.6 = yakinlastirilmis
    T = torch.zeros(n, 2, 3, device=c)
    T[:, 0, 0] = olcek; T[:, 1, 1] = olcek
    T[:, 0, 2] = (2 * torch.rand(n, device=c) - 1) * (1 - olcek)
    T[:, 1, 2] = (2 * torch.rand(n, device=c) - 1) * (1 - olcek)
    x = F.grid_sample(x, F.affine_grid(T, list(x.shape), align_corners=False),
                      mode="bilinear", padding_mode="zeros", align_corners=False)
    r = lambda k=1: 2 * torch.rand(n, k, 1, 1, device=c) - 1
    return x * (1 + 0.25 * r()) + 0.25 * r() + 0.12 * r(3)


@torch.no_grad()
def olc(model, X, idx, y, cihaz, yigin=32):
    model.eval()
    o = np.concatenate([torch.softmax(model(yigin_al(X, idx[i:i + yigin], cihaz)), 1).cpu().numpy()
                        for i in range(0, len(idx), yigin)])
    h = y[idx]; sira = np.argsort(-o, 1)[:, :3]
    return {"dogruluk": float((sira[:, 0] == h).mean()), "ilk3": float((sira == h[:, None]).any(1).mean()),
            "kayip": float(-np.log(o[np.arange(len(h)), h] + 1e-9).mean()), "auc": float(coklu_auc(h, o))}, o


def kur(govde, n, cihaz):
    m = model_kur("guclu", n, govde=govde, on_egitimli=True).to(cihaz)
    bas = [p for a, p in m.named_parameters() if a.startswith("bas.")]
    gov = [p for a, p in m.named_parameters() if not a.startswith("bas.")]
    return m, torch.optim.AdamW([{"params": gov, "lr": 1e-4}, {"params": bas, "lr": 1e-3}], weight_decay=0.05)


def adim(m, opt, x, h):
    m.train(); opt.zero_grad(set_to_none=True)
    k = F.cross_entropy(m(x), h, label_smoothing=0.1); k.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return k.detach()


def hiz(govde, n, X, cihaz, yigin):
    """Bir egitim adiminin saniyesini olcer (model sonra atilir)."""
    m, opt = kur(govde, n, cihaz); h = torch.zeros(yigin, dtype=torch.long, device=cihaz)
    x = yigin_al(X, np.arange(yigin), cihaz)
    for i in range(9):
        if i == 3: t = time.time()
        adim(m, opt, x, h).item()
    return (time.time() - t) / 6


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--klasor", help="ulke klasorlerinin icinde durdugu klasor")
    a.add_argument("--dakika", type=float, default=75, help="egitim icin hedef sure")
    a.add_argument("--govde", choices=["convnext", "resnet50"])
    a.add_argument("--ulke-basina", type=int, default=800, help="ulke basina en fazla egitim goruntusu")
    a.add_argument("--yigin", type=int, default=32)
    a.add_argument("--epok-goruntu", type=int, default=9000)
    a.add_argument("--epok", type=int, help="elle epok sayisi (verilmezse sureye gore secilir)")
    k = a.parse_args()
    torch.manual_seed(TOHUM); rng = np.random.default_rng(TOHUM)
    cihaz = cihaz_sec(); print(f"[cihaz] {cihaz}")
    if not (os.path.exists(ONBELLEK) and os.path.exists(BILGI)):
        if not k.klasor:
            sys.exit('Ilk calistirmada veri setinin yolu gerekli: python3 guclu.py --klasor "..."')
        onbellek_kur(k.klasor, k.ulke_basina)
    b = np.load(BILGI, allow_pickle=True)
    y, bolme, ulkeler = b["y"].astype(np.int64), b["bolme"], [str(u) for u in b["ulkeler"]]
    X = np.load(ONBELLEK, mmap_mode="r"); n = len(ulkeler)
    eg, dg, te = (np.where(bolme == s)[0] for s in (0, 1, 2))
    sinif = [eg[y[eg] == s] for s in range(n)]
    print(f"[veri] egitim {len(eg)}, dogrulama {len(dg)}, test {len(te)}, girdi {YUK}x{GEN}")

    adimlar = max(1, k.epok_goruntu // k.yigin)
    dk = lambda sn: sn * adimlar * 1.2 / 60      # 1.2: dogrulama ve isinma payi
    govde = k.govde or "convnext"
    print("[hiz] deneme adimlari..."); sn = hiz(govde, n, X, cihaz, k.yigin)
    if not k.govde and not k.epok and dk(sn) * 5 > k.dakika * 1.2:
        s2 = hiz("resnet50", n, X, cihaz, k.yigin)
        if s2 < sn * 0.8: govde, sn = "resnet50", s2
    epok = k.epok or int(np.clip(k.dakika // dk(sn), 5, 12))
    print(f"[plan] {govde}, {epok} epok, epok basina ~{dk(sn):.0f} dk, toplam ~{epok * dk(sn):.0f} dk")
    if cihaz.type == "mps": torch.mps.empty_cache()

    m, opt = kur(govde, n, cihaz); toplam = epok * adimlar; isin = max(1, adimlar // 2)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / isin if i < isin else
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (i - isin) / max(1, toplam - isin))))
    g = {"egitim_kayip": [], "dogrulama_kayip": [], "dogrulama_dogruluk": [], "dogrulama_auc": []}
    os.makedirs("modeller", exist_ok=True); os.makedirs("sonuclar", exist_ok=True)
    en_iyi, agirlik, t0 = -1.0, None, time.time()
    try:
        for e in range(epok):
            # her ulkeden esit sayida ornek: dengesizlik modele yansimaz
            kac = math.ceil(adimlar * k.yigin / n)
            sira = np.concatenate([rng.permutation(np.resize(rng.permutation(s), kac)) for s in sinif])
            sira = rng.permutation(sira)[:adimlar * k.yigin]; kayip = 0.0
            for i in range(adimlar):
                idx = sira[i * k.yigin:(i + 1) * k.yigin]
                kayip = kayip + adim(m, opt, cogalt(yigin_al(X, idx, cihaz), rng),
                                     torch.from_numpy(y[idx]).to(cihaz)); plan.step()
                if i % 20 == 19:
                    gec = time.time() - t0; bit = (e * adimlar + i + 1) / toplam
                    print(f"\r  epok {e+1}/{epok}  adim {i+1}/{adimlar}  kayip {float(kayip)/(i+1):.3f}  "
                          f"kalan ~{gec/bit*(1-bit)/60:.0f} dk   ", end="", flush=True)
            s, _ = olc(m, X, dg, y, cihaz)
            g["egitim_kayip"].append(float(kayip) / adimlar); g["dogrulama_kayip"].append(s["kayip"])
            g["dogrulama_dogruluk"].append(s["dogruluk"]); g["dogrulama_auc"].append(s["auc"])
            yildiz = ""
            if s["dogruluk"] > en_iyi:
                en_iyi = s["dogruluk"]; yildiz = " *"
                agirlik = {a: v.detach().cpu().clone() for a, v in m.state_dict().items()}
                torch.save({"durum": agirlik, "ad": "guclu", "ulkeler": ulkeler,
                            "ayar": {"govde": govde, "boyut": [YUK, GEN]}}, "modeller/guclu.pt")
            print(f"\r  epok {e+1:>2}/{epok}  egitim kaybi {g['egitim_kayip'][-1]:.3f}  dogrulama "
                  f"%{100*s['dogruluk']:.1f}  ilk3 %{100*s['ilk3']:.1f}  AUC {s['auc']:.3f}{yildiz}          ")
    except KeyboardInterrupt:
        print("\n[durduruldu] o ana kadarki en iyi modelle devam ediliyor")
    if agirlik is None: sys.exit("Henuz bir epok bitmedi, kaydedilecek model yok.")
    m.load_state_dict(agirlik); s, o = olc(m, X, te, y, cihaz)
    np.savez("sonuclar/guclu_tahmin.npz", olasilik=o, y=y[te], ulkeler=np.array(ulkeler))
    g.update(test=s, parametre=sum(p.numel() for p in m.parameters()),
             sure_saniye=round(time.time() - t0), govde=govde, egitim_goruntu=int(len(eg)))
    json.dump(g, open("sonuclar/guclu_gecmis.json", "w"), indent=2)
    print(f"\nTEST -> dogruluk %{100*s['dogruluk']:.1f}  ilk3 %{100*s['ilk3']:.1f}  AUC {s['auc']:.4f}  "
          f"({g['parametre']:,} parametre, {g['sure_saniye']} sn)")
    print("[kaydedildi] modeller/guclu.pt")


if __name__ == "__main__":
    main()
