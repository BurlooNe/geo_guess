"""
Sokak Goruntusunden Ulke Tahmini - Modeller
============================================
Ana model sifirdan kuruldu: evrisim bloklari, havuzlama ve siniflandirici
elle dizildi, hazir bir mimari kopyalanmadi.

Karsilastirma icin istege bagli olarak hazir egitilmis bir model de
yuklenebilir (--model hazir). Raporda "sifirdan kurdugumuz model nerede
kaliyor" sorusunu bu ikisi yanitlar.

Grad-CAM calisabilsin diye son evrisim katmaninin ciktisi saklanir.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EvrisimBloku(nn.Module):
    """Conv -> BatchNorm -> ReLU (iki kez) -> MaxPool

    Iki evrisim ust uste konur: ikinci evrisim birincinin ciktisini
    gordugu icin daha genis bir alani (alici alan) kapsar, boylece
    derinlik artarken cozunurluk yarilanir.
    """

    def __init__(self, giris, cikis, dropout=0.0):
        super().__init__()
        self.evrisim1 = nn.Conv2d(giris, cikis, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(cikis)
        self.evrisim2 = nn.Conv2d(cikis, cikis, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(cikis)
        self.havuz = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = F.relu(self.norm1(self.evrisim1(x)))
        x = F.relu(self.norm2(self.evrisim2(x)))
        x = self.havuz(x)
        return self.dropout(x)


class UlkeCNN(nn.Module):
    """Sifirdan kurulmus evrisimli sinir agi.

    blok_kanallari listesinin uzunlugu katman sayisini belirler; raporda
    "katman sayisini biz belirledik" deneyi bu parametreyle yapilir.
    """

    def __init__(self, sinif_sayisi, blok_kanallari=(32, 64, 128, 256),
                 dropout=0.3, blok_dropout=0.05, giris_kanali=3):
        super().__init__()
        bloklar = []
        onceki = giris_kanali
        for kanal in blok_kanallari:
            bloklar.append(EvrisimBloku(onceki, kanal, blok_dropout))
            onceki = kanal
        self.bloklar = nn.Sequential(*bloklar)
        self.son_kanal = onceki
        self.siniflandirici = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(onceki, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, sinif_sayisi),
        )
        self.son_ozellik = None          # Grad-CAM icin saklanir

    def ozellik_cikar(self, x):
        o = self.bloklar(x)
        self.son_ozellik = o
        if o.requires_grad:
            o.retain_grad()
        return o

    def forward(self, x):
        o = self.ozellik_cikar(x)
        # Kuresel ortalama havuzlama: her kanalin tum konumlardaki
        # ortalamasi alinir. Boylece girdi boyutundan bagimsiz calisir
        # ve Grad-CAM icin temiz bir kanal-agirlik iliskisi kurulur.
        havuzlanmis = F.adaptive_avg_pool2d(o, 1)
        return self.siniflandirici(havuzlanmis)


class HazirModel(nn.Module):
    """Karsilastirma icin hazir egitilmis ResNet-18."""

    def __init__(self, sinif_sayisi, dondur=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        self.govde = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        if dondur:
            for p in self.govde.parameters():
                p.requires_grad = False
        self.govde.fc = nn.Linear(self.govde.fc.in_features, sinif_sayisi)
        self.son_ozellik = None

    def ozellik_cikar(self, x):
        g = self.govde
        x = g.maxpool(g.relu(g.bn1(g.conv1(x))))
        x = g.layer4(g.layer3(g.layer2(g.layer1(x))))
        self.son_ozellik = x
        if x.requires_grad:
            x.retain_grad()
        return x

    def forward(self, x):
        o = self.ozellik_cikar(x)
        return self.govde.fc(torch.flatten(F.adaptive_avg_pool2d(o, 1), 1))


class GucluModel(nn.Module):
    """Genis girdili guclu model: ConvNeXt-Tiny ya da ResNet-50 (bkz. guclu.py)."""

    def __init__(self, sinif_sayisi, govde="convnext", on_egitimli=False):
        super().__init__()
        from torchvision import models as tv
        if govde == "convnext":
            g = tv.convnext_tiny(weights="IMAGENET1K_V1" if on_egitimli else None)
            self.govde, k = g.features, 768
        else:
            g = tv.resnet50(weights="IMAGENET1K_V2" if on_egitimli else None)
            self.govde, k = nn.Sequential(*list(g.children())[:-2]), 2048
        self.bas = nn.Sequential(nn.LayerNorm(k), nn.Dropout(0.2), nn.Linear(k, sinif_sayisi))
        self.son_ozellik = None

    def forward(self, x):
        o = self.govde(x)
        self.son_ozellik = o
        if o.requires_grad:
            o.retain_grad()
        return self.bas(o.mean(dim=(2, 3)))


def model_kur(ad, sinif_sayisi, **kw):
    if ad == "guclu":
        return GucluModel(sinif_sayisi, kw.get("govde", "convnext"), kw.get("on_egitimli", False))
    if ad == "hazir":
        return HazirModel(sinif_sayisi, dondur=kw.get("dondur", True))
    derinlik = kw.get("katman_sayisi", 4)
    taban = kw.get("taban_kanal", 32)
    kanallar = tuple(taban * (2 ** i) for i in range(derinlik))
    return UlkeCNN(sinif_sayisi, blok_kanallari=kanallar,
                   dropout=kw.get("dropout", 0.3),
                   blok_dropout=kw.get("blok_dropout", 0.05))


def parametre_sayisi(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)