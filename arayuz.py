"""
Sokak Goruntusunden Ulke Tahmini - Arayuz
==========================================
Iki kip:
  Tahmin : fotograf yuklersin, model ulkeyi soyler ve karari goruntunun
           neresine dayandirdigini isi haritasiyla gosterir
  Yarisma : test kumesinden rastgele bir goruntu gelir, once SEN tahmin
           edersin, sonra modelin cevabi ve dogrusu acilir; skor tutulur

Kullanim: python3 arayuz.py   ->  http://127.0.0.1:5000
"""

import base64, io, os, random
import numpy as np
import torch
from flask import Flask, jsonify, request

from aciklama import model_yukle, hazirla, grad_cam, bindir

uygulama = Flask(__name__)
uygulama.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
DURUM = {}


def varsayilan_model():
    """Varsa guclu modeli, yoksa sifirdan kurulan son modeli sec."""
    for ad in ("modeller/guclu.pt", "modeller/cnn_final.pt", "modeller/cnn.pt"):
        if os.path.exists(ad):
            return ad
    return "modeller/cnn.pt"


def baslat(model_yolu=None):
    model_yolu = model_yolu or varsayilan_model()
    if not os.path.exists(model_yolu):
        raise SystemExit(f"{model_yolu} yok. Once: python3 egit.py")
    model, ulkeler, boyut = model_yukle(model_yolu)
    DURUM.update({"model": model, "ulkeler": ulkeler, "boyut": boyut})
    if isinstance(boyut, list):              # guclu model: genis test goruntuleri
        b = np.load("goruntuler_genis_bilgi.npz", allow_pickle=True)
        test = np.where(b["bolme"] == 2)[0]
        DURUM["test_X"] = np.load("goruntuler_genis.npy", mmap_mode="r")[test]
        DURUM["test_y"] = b["y"][test]
    elif os.path.exists("goruntuler.npz"):
        d = np.load("goruntuler.npz", allow_pickle=True)
        test = d["bolme"] == 2
        DURUM["test_X"], DURUM["test_y"] = d["X"][test], d["y"][test]
    if "test_y" in DURUM:
        print(f"[arayuz] yarisma icin {len(DURUM['test_y'])} test goruntusu hazir")
    print(f"[arayuz] model: {model_yolu}, {len(ulkeler)} ulke, girdi {boyut}")


def png_veri(gorsel_uint8):
    import cv2
    tamam, tampon = cv2.imencode(".png", cv2.cvtColor(gorsel_uint8, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(tampon.tobytes()).decode()


def tahmin_uret(gorsel_uint8, ilk=5):
    isi, olasilik, hedef = grad_cam(DURUM["model"], hazirla(gorsel_uint8))
    ulkeler = DURUM["ulkeler"]
    sirali = np.argsort(-olasilik)[:ilk]
    return {
        "tahminler": [{"ulke": ulkeler[int(s)], "olasilik": round(float(olasilik[s]), 4)}
                      for s in sirali],
        "en_iyi": ulkeler[int(hedef)],
        "girdi": png_veri(gorsel_uint8),
        "isi": png_veri(bindir(gorsel_uint8, isi)),
    }


@uygulama.route("/tahmin", methods=["POST"])
def tahmin():
    from veri_hazirla import gorsel_oku
    import cv2
    if "dosya" not in request.files:
        return jsonify({"hata": "dosya yok"}), 400
    ham = np.frombuffer(request.files["dosya"].read(), np.uint8)
    g = cv2.imdecode(ham, cv2.IMREAD_COLOR)
    if g is None:
        return jsonify({"hata": "gorsel okunamadi"}), 400
    if isinstance(DURUM["boyut"], list):
        from guclu import genis_olcekle
        return jsonify(tahmin_uret(cv2.cvtColor(genis_olcekle(g, sabit=False), cv2.COLOR_BGR2RGB)))
    y, x = g.shape[:2]
    if x > y:
        b = (x - y) // 2; g = g[:, b:b + y]
    elif y > x:
        b = (y - x) // 2; g = g[b:b + x, :]
    boyut = DURUM["boyut"]
    g = cv2.cvtColor(cv2.resize(g, (boyut, boyut), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2RGB)
    return jsonify(tahmin_uret(g))


@uygulama.route("/yarisma/yeni")
def yarisma_yeni():
    if "test_X" not in DURUM:
        return jsonify({"hata": "goruntuler.npz yok"}), 400
    i = random.randrange(len(DURUM["test_y"]))
    DURUM["su_anki"] = i
    return jsonify({"girdi": png_veri(DURUM["test_X"][i]),
                    "secenekler": DURUM["ulkeler"]})


@uygulama.route("/yarisma/cevap", methods=["POST"])
def yarisma_cevap():
    i = DURUM.get("su_anki")
    if i is None:
        return jsonify({"hata": "once yeni goruntu al"}), 400
    senin = request.get_json(force=True).get("ulke")
    g = DURUM["test_X"][i]
    dogru = DURUM["ulkeler"][int(DURUM["test_y"][i])]
    sonuc = tahmin_uret(g)
    return jsonify({"dogru": dogru, "senin": senin, "model": sonuc["en_iyi"],
                    "tahminler": sonuc["tahminler"], "isi": sonuc["isi"],
                    "sen_dogru": senin == dogru, "model_dogru": sonuc["en_iyi"] == dogru})


SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<title>Sokak Fotoğrafından Ülke Tahmini</title><style>
*{box-sizing:border-box}body{margin:0;background:#11161d;color:#e7edf5;
font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
.sar{max-width:1100px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}.alt{color:#8d9bb0;font-size:13px;margin-bottom:18px}
.kip{display:flex;gap:6px;margin-bottom:16px}
.kip button{flex:1;padding:10px;border-radius:9px;border:1px solid #39465a;
background:#222b37;color:#8d9bb0;font-size:13px;cursor:pointer}
.kip button.secili{background:#e8613c;color:#fff;border-color:#e8613c}
.kart{background:#1a212b;border:1px solid #27303d;border-radius:12px;padding:18px;margin-bottom:14px}
.ikili{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:760px){.ikili{grid-template-columns:1fr}}
img.gorsel{width:100%;border-radius:10px;display:block;background:#000}
.baslik{font-size:11px;color:#8d9bb0;margin-bottom:6px;text-transform:uppercase;letter-spacing:.5px}
.satir{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:13px}
.ad{width:150px;color:#c6d3e2;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cubuk{flex:1;height:16px;background:#27303d;border-radius:4px;overflow:hidden}
.dolu{display:block;height:100%;background:linear-gradient(90deg,#e8613c,#f7b955)}
.yuzde{width:54px;text-align:right;font-variant-numeric:tabular-nums;color:#e8613c}
button.ana{padding:10px 16px;border-radius:9px;border:0;background:#e8613c;
color:#fff;font-size:13px;font-weight:600;cursor:pointer}
select{padding:9px;border-radius:8px;border:1px solid #39465a;background:#222b37;
color:#e7edf5;font-size:13px;width:100%}
.skor{display:flex;gap:18px;font-size:13px;color:#9fb0c6;margin-top:10px}
.skor b{color:#e7edf5}
.sonuc{margin-top:12px;font-size:14px;line-height:1.7}
.yesil{color:#5fc08a}.kirmizi{color:#f07a7a}
.not{font-size:11px;color:#6f7d91;margin-top:10px;line-height:1.5}
</style></head><body><div class="sar">
<h1>Sokak Fotoğrafından Ülke Tahmini</h1>
<div class="alt">Model fotoğrafın hangi ülkede çekildiğini tahmin eder ve kararını
görüntünün neresine dayandırdığını gösterir.</div>

<div class="kip">
  <button id="k_tahmin" class="secili" onclick="kipSec('tahmin')">Fotoğraf yükle</button>
  <button id="k_yarisma" onclick="kipSec('yarisma')">Modelle yarış</button>
</div>

<div id="bolum_tahmin">
  <div class="kart">
    <input type="file" id="dosya" accept="image/*" onchange="gonder()"
      style="font-size:13px;color:#9fb0c6">
    <div class="not">Sokak düzeyinde bir fotoğraf seç. Kare olmayan görseller
    ortadan kırpılır.</div>
  </div>
  <div class="kart" id="sonuc_karti" style="display:none">
    <div class="ikili">
      <div><div class="baslik">Girdi</div><img class="gorsel" id="g_girdi"></div>
      <div><div class="baslik">Model nereye baktı</div><img class="gorsel" id="g_isi"></div>
    </div>
    <div id="cubuklar" style="margin-top:16px"></div>
    <div class="not">Kırmızı bölgeler kararı en çok etkileyen yerler. Modelin neye
    takıldığını görmek, doğruluktan daha öğretici olabilir.</div>
  </div>
</div>

<div id="bolum_yarisma" style="display:none">
  <div class="kart">
    <div class="ikili">
      <div><img class="gorsel" id="y_gorsel"></div>
      <div>
        <div class="baslik">Senin tahminin</div>
        <select id="y_secim"></select>
        <div style="margin-top:12px;display:flex;gap:8px">
          <button class="ana" onclick="cevapla()">Cevapla</button>
          <button class="ana" style="background:#2b3645" onclick="yeniSoru()">Yeni görüntü</button>
        </div>
        <div class="skor">
          <span>Sen: <b id="s_sen">0</b></span>
          <span>Model: <b id="s_model">0</b></span>
          <span>Soru: <b id="s_toplam">0</b></span>
        </div>
        <div class="sonuc" id="y_sonuc"></div>
      </div>
    </div>
    <div id="y_isi_sar" style="display:none;margin-top:14px">
      <div class="baslik">Model nereye baktı</div>
      <img class="gorsel" id="y_isi" style="max-width:360px">
    </div>
  </div>
</div>
</div>

<script>
let skor={sen:0,model:0,toplam:0};
function kipSec(k){
  document.getElementById("k_tahmin").className = k==="tahmin"?"secili":"";
  document.getElementById("k_yarisma").className = k==="yarisma"?"secili":"";
  document.getElementById("bolum_tahmin").style.display = k==="tahmin"?"block":"none";
  document.getElementById("bolum_yarisma").style.display = k==="yarisma"?"block":"none";
  if(k==="yarisma") yeniSoru();
}
function cubuklariCiz(hedef,liste){
  document.getElementById(hedef).innerHTML = liste.map(t=>`
    <div class="satir"><span class="ad">${t.ulke}</span>
      <span class="cubuk"><span class="dolu" style="width:${(t.olasilik*100).toFixed(1)}%"></span></span>
      <span class="yuzde">%${(t.olasilik*100).toFixed(1)}</span></div>`).join("");
}
async function gonder(){
  const d=document.getElementById("dosya").files[0]; if(!d) return;
  const f=new FormData(); f.append("dosya",d);
  const c=await fetch("/tahmin",{method:"POST",body:f});
  const s=await c.json();
  if(s.hata){ alert(s.hata); return; }
  document.getElementById("g_girdi").src=s.girdi;
  document.getElementById("g_isi").src=s.isi;
  cubuklariCiz("cubuklar",s.tahminler);
  document.getElementById("sonuc_karti").style.display="block";
}
async function yeniSoru(){
  const s=await (await fetch("/yarisma/yeni")).json();
  if(s.hata){ document.getElementById("y_sonuc").textContent=s.hata; return; }
  document.getElementById("y_gorsel").src=s.girdi;
  document.getElementById("y_secim").innerHTML=
    s.secenekler.map(u=>`<option value="${u}">${u}</option>`).join("");
  document.getElementById("y_sonuc").innerHTML="";
  document.getElementById("y_isi_sar").style.display="none";
}
async function cevapla(){
  const u=document.getElementById("y_secim").value;
  const c=await fetch("/yarisma/cevap",{method:"POST",
    headers:{"Content-Type":"application/json"},body:JSON.stringify({ulke:u})});
  const s=await c.json();
  if(s.hata){ return; }
  skor.toplam++; if(s.sen_dogru) skor.sen++; if(s.model_dogru) skor.model++;
  document.getElementById("s_sen").textContent=skor.sen;
  document.getElementById("s_model").textContent=skor.model;
  document.getElementById("s_toplam").textContent=skor.toplam;
  document.getElementById("y_sonuc").innerHTML=
    `Doğru cevap: <b>${s.dogru}</b><br>`+
    `Sen: <span class="${s.sen_dogru?'yesil':'kirmizi'}">${s.senin}</span><br>`+
    `Model: <span class="${s.model_dogru?'yesil':'kirmizi'}">${s.model}</span>`;
  document.getElementById("y_isi").src=s.isi;
  document.getElementById("y_isi_sar").style.display="block";
}
</script></body></html>"""


@uygulama.route("/")
def ana():
    return SAYFA


if __name__ == "__main__":
    import argparse
    ayri = argparse.ArgumentParser()
    ayri.add_argument("--model", default=None,
                      help="model dosyasi (varsayilan: modeller/cnn_final.pt)")
    secim, _ = ayri.parse_known_args()
    baslat(secim.model)
    print("[arayuz] http://127.0.0.1:5000")
    uygulama.run(debug=False, port=5000)