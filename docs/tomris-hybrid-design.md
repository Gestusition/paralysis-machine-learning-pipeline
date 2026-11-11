# Tomris-Hybrid: mimari tasarım belgesi

> **Durum:** Kod uygulandı ve sentetik testlerle doğrulandı (bkz. §12). Model **henüz
> gerçek veriyle eğitilmedi**; bu yüzden hiçbir PER sonucu yoktur. Bu belgedeki hedefler
> ve eşikler **sonuç değil, karar kapısıdır**. Yenilik iddiası yayın öncesinde hedefli
> bir literatür kontrolü gerektirir (bkz. [§10](#10-yenilik-iddiası-ve-önceki-çalışmalar)).

Tomris-Hybrid, Tomris-Preview'in (fiziksel dizi/tip kapıları + çok ölçekli nedensel
konvolüsyon) ve Tomris-Fusion'ın (konvolüsyonel kodlayıcı + GRU belleği) ablasyonlarla
doğrulanmış parçalarını alır ve ölçülmüş başarısızlık nedenlerine karşı üç yeni bileşen
ekler: **Gün-Durumu Kodlayıcısı**, **Bellek-Kapılı Ölçek Karışımı merdiveni**,
**artikülatör-çarpanlı CTC başlığı** ve **kayma-kalibreli blank** (§4.5b).

## 1. Hedef ve "başarı"nın tanımı

**Başarı = 1 − korpus PER.** Hesap, mevcut sözleşmeyle aynı 1.750 test ID'si ve 42.321
referans token üzerinde yapılır; kelime sınırları dahildir. **%90 hedefi, PER ≤ %10
demektir.** Bugünkü en iyi üç-tohum ortalaması %48,87 PER'dir, yani başarı yaklaşık %51.

İki sayı ayrı ayrı raporlanır ve birbirinin yerine kullanılmaz:

| Ölçüm | Ne ölçer | Hedef |
|---|---|---|
| **Nöral PER** (greedy CTC) | Yalnızca nöral dekoderin kalitesi; mevcut tablolarla doğrudan karşılaştırılabilir | ≤ %20 (ara hedef) |
| **Sistem PER** | Sözlük ve dil modeliyle çözülen kelimeler, referanslarla aynı dondurulmuş CMUdict kuralıyla fonemlere çevrilir | **≤ %10 (ana hedef)**; WER de raporlanır |

Gerekçe: Referanslar, cue cümlelerinden türetilmiş kanonik CMUdict telaffuzlarıdır.
Bu nedenle doğru çözülen bir kelime, referans fonemlerini birebir üretir. Sözlük ve
dil modeli katmanı, sinir ağının tek başına ulaşamayacağı bir hata düzeltme kaynağıdır.
Bu katman şu an pipeline'da yok. Yalnızca mimari değişikliğiyle %51'den %90'a çıkmayı
beklemek ölçülen kanıtla uyuşmuyor (§2).

## 2. Neden kötü? Ölçülmüş teşhis (yalnızca validation)

Tasarım kararları **yalnızca eğitim/validation kanıtına** dayanır. Mevcut seçilmiş
checkpoint'ler (`gru112-s0-lr0.001`, `tomris-fusion-s0-lr0.003`) validation üzerinde
oturum bazında yeniden değerlendirildi. Test tahminleri tasarım girdisi olarak
kullanılmadı.

| Bulgu | GRU-112 | Tomris-Fusion | Sonuç |
|---|---:|---:|---|
| Eğitim günleri alt kümesi PER (her 10. eğitim denemesi, kendi oturum adaptörüyle) | %6,68 | %9,41 | Kapasite yeterli; model eğitim günlerini **ezberliyor** |
| Validation PER (görülmemiş günler, birim adaptör) | %41,29 | %43,53 | Asıl sorun **genelleme + gün kayması**; ~35 puanlık açık var |
| Gün 144 / 146 (son eğitim gününden 5–7 gün sonra) | %31,6 / %27,6 | %35,3 / %28,9 | Yakın günler bugünkü reçeteyle bile ~%28–35 |
| Gün 153–174 (14–35 gün sonra) | %44–49 | %45–51 | Hata, eğitimden uzaklaştıkça büyüyor |
| Silme oranı, gün 144–146 → 153–174 | %5–6 → %13–17 | %6–8 → %13–21 | Kayma altında model güvenini kaybedip **blank basıyor** |
| Etiketsiz gün-içi yeniden standartlaştırma (tüm gün / ilk 20 deneme) | %41,29 → %40,52 / %40,45 | %43,53 → %42,83 / %42,96 | Birinci derece (ortalama/std) düzeltme yalnızca **~0,8 puan** kazandırıyor. Kayma daha yüksek dereceli: kanal ayarı ve elektrot değişimi |
| Eğitim cümleleri: 5.118 deneme, 5.044 tekil cümle | — | — | Neredeyse her cümle tek; ezberlenen şey cümle değil, gün/deneme örüntüsü |
| Val/test kelime tokenlarının eğitim sözlüğü dışında kalma oranı | %1,7 / %1,3 | — | Kelime düzeyinde sözlük/LM çok güçlü bir kaldıraç |

Ek yapısal sorunlar:

1. **Eğitim ve test standartlaştırması uyuşmuyor.** Eğitim günleri kendi istatistikleriyle,
   görülmemiş günler havuz istatistikleriyle z-skorlanıyor. Model, testte hiç görmeyeceği
   bir girdi dağılımında eğitiliyor.
2. **Düzenlileştirme yok.** Veri artırma yok, iç dropout 0. Tek düzenlileştirici
   session dropout. 40 epoch × batch 16 yaklaşık 12,8 bin adım ediyor; bu, artırmalı
   eğitim için çok kısa.
3. **Girdi kaba.** Int8 80 ms görünüm, 80 ms içindeki zaman yapısını ortalamayla yok ediyor.
   Küçük GRU'da float20 daha kötüydü (%57,4). Bunun sebebi 20 ms'nin kendisi değil;
   stride 1 ile dört kat uzun diziyi optimize etmek zor. Öğrenilen strided yama gömme
   bu iki sorunu birlikte çözer.
4. **Çözümleme greedy.** Ne beam search var, ne blank cezası, ne de sözlük veya LM.
   Silme ağırlıklı hata profili, bu eksikliklerin doğrudan bedelini gösteriyor.

## 3. İki ebeveynden ne alınıyor?

| Ebeveyn bileşeni | Ölçülmüş kanıt | Tomris-Hybrid'deki karşılığı |
|---|---|---|
| Tomris: 8 fiziksel dizi/tip projeksiyonu + kare bazlı softmax kapıları | Kapıları kaldırmak hatayı artırdı: Fusion +1,97, Preview +1,47 | **Korunur ve güçlendirilir:** kapılar artık gün durumu ve bellek durumuyla koşullanır (§4.3) |
| Tomris: çok ölçekli dilated nedensel depthwise konv | Fusion'da tek ölçek +2,39 kötü; Preview'de tek ölçek −1,81 **daha iyi** | Çok ölçek ancak bir bellek onu yönlendirdiğinde işe yarıyor. **Ölçek seçimini belleğe veriyoruz** (§4.4) |
| Fusion: konvolüsyon sonrası tek GRU bellek + artık bağlantı | Belleği kaldırmak +2,84 kötü (kapasiteyle karışık) | Bellek seri bir eklenti olmaktan çıkıp **omurga** olur: konv↔GRU merdiveni |
| GRU kontrolü her iki Tomris'i de geçti | Fusion −1,17, Preview −2,44 | Tekrarlayan yapı ana taşıyıcı, konvolüsyon yerel öznitelik çıkarıcı |
| Ortak oturum afin adaptörü + birim geri dönüş | Görülmemiş günde adaptör birim kalıyor; ilk dereceli normalizasyon ~0,8 puan | Arama tablosu yerine **etiketsiz veriden çıkarılan gün adaptörü** gelir (§4.2) |
| Ortak CTC başlığı | Hataların %26–30'u ikame | **Artikülatör-çarpanlı başlık** ve ara CTC (§4.5) |

## 4. Mimari

### 4.0 Genel bakış

```mermaid
flowchart TD
  X["float20 girdi · B×T20×512"] --> GS["Global standartlaştırma<br/>(yalnızca eğitimden; tüm günlere aynı)"]
  CTX["Aynı günün ÖNCEKİ denemeleri<br/>(etiketsiz istatistikler)"] --> DSE["Gün-Durumu Kodlayıcısı<br/>z_d ∈ R^64"]
  GS --> FILM["Gün FiLM + düşük-rank kanal yeniden eşleme"]
  DSE --> FILM
  FILM --> PPE["Fiziksel yama gömme<br/>8 grup × nedensel konv (k=14, stride 4) → 80 ms"]
  PPE --> CTRL["Kontrol GRU (w=128)"]
  DSE --> CTRL
  PPE --> RT["Sapma-duyarlı dizi yönlendirici<br/>(Tomris kapısının genellemesi)"]
  CTRL --> RT
  DSE --> RT
  RT --> S1["Aşama 1 · MGSM: ölçek karışımlı konv + GRU"]
  CTRL -- "ölçek ağırlıkları π" --> S1
  S1 --> IC["Ara CTC başlığı (Tomris soyu)"]
  IC -- "öz-koşullama" --> S2["Aşama 2 · MGSM"]
  S1 --> S2
  S2 -- "π" --> S3["Aşama 3 · MGSM"]
  S2 --> S3
  S3 --> AH["Artikülatör-çarpanlı CTC başlığı<br/>+ katman (tier) CTC'leri"]
  AH --> DEC["Çözümleme: greedy · beam + blank cezası · sözlük + n-gram LM"]
```

Her bileşen **nedenseldir**. t karesindeki çıktı, yalnızca t ve öncesindeki kareleri ve
aynı günün daha önceki denemelerini kullanır. Akışlı (streaming) çalıştırma mümkündür.

### 4.1 Girdi ve fiziksel yama gömme

- **Girdi:** `voice2026-float20`, 20 ms kareler. Normalizasyon tek bir **global**
  standartlaştırıcıyla yapılır; eğitim günleri dahil hiçbir gün kendi istatistiğiyle
  z-skorlanmaz. Güne özgü düzeltmeyi yalnızca Gün-Durumu Kodlayıcısı öğrenir. Böylece
  eğitim ile test aynı girdi dağılımını görür (§2, yapısal sorun 1).
- **Yama gömme:** 8 dizi/tip grubunun (4 dizi × {eşik geçişi, spike-band gücü}) her biri
  64 kanal içerir. Her grup kendi nedensel 1-B konvolüsyonundan geçer: çekirdek 14 kare
  (280 ms), stride 4, çıktı 48 boyut. Çıktı hızı 80 ms'dir; kare sayısı mevcut 80 ms
  görünümle aynı olduğundan, belgelenen CTC uygulanabilirliği korunur. 80 ms kare t,
  20 ms girdinin `[4t−10, 4t+3]` aralığını görür, yani nedenseldir.
- Kontrol deneyi olarak aynı gömme int8_80 girdiyle de denenir (Aşama 1'de, validation
  üzerinde). Float20'nin üstün olduğu varsayılmaz.

### 4.2 Gün-Durumu Kodlayıcısı (DSE): **Yenilik 1**

Amaç: görülmemiş bir gün için birim adaptör yerine, **o günün etiketsiz nöral verisinden**
gün adaptörünü çıkarmak.

- **Bağlam kümesi:** Aynı günün, şu anki denemeden **önceki** K denemesi; yalnızca
  öznitelikler kullanılır, etiket kullanılmaz. Eğitimde K ∈ {0, 1, 2, 4, 8, 16, 32}
  rastgele seçilir ve şu anki deneme bağlamdan her zaman çıkarılır. K = 0 olduğunda
  öğrenilmiş bir önsel `z_0` kullanılır; katı sıfır-atış modu budur.
- **Deneme özeti:** Her bağlam denemesi için kanal başına ortalama (512), kanal başına
  log-std (512) ve eğitimden uydurulmuş 64 bileşenli PCA uzayında ikinci momentlerin
  köşegeni (64) hesaplanır. Ortaya çıkan 1.088 boyutlu vektör bir MLP'den
  (1088→256→128) geçer.
- **Toplama:** Dikkat havuzlaması (permütasyondan bağımsız, K'ya duyarsız) sonucunda
  `z_d ∈ R^64` elde edilir.
- **Hiperağ çıktıları:**
  1. Kanal başına FiLM: `x' = x ⊙ (1 + 0.2·tanh(W_g z)) + W_b z`
  2. Grup başına rank-4 kanal yeniden eşleme: `x'' = x' + U_g(z)·(V_g(z)ᵀ·x')`.
     Elektrot değişimini ve ayar kaymasını, birinci derece istatistiklerin ötesinde
     modeller. Ölçülen ~0,8 puanlık tavanı aşmak için tasarlandı.
  3. Yönlendirici ve kontrol GRU'su için koşul vektörü.
- **Tutarlı sentetik gün dönüşümleri (kendinden denetimli kayma tersine çevirme):**
  Her eğitim örneğinde rastgele bir gün dönüşümü `T_d` örneklenir: kanal kazancı
  ~ LogNormal(0, 0,2), kanal ofseti ~ N(0, 0,3), düşük-rank karışım `I + εUVᵀ`
  (ε ≈ 0,1, r = 4) ve %3 olasılıkla ölü kanal. **Aynı** `T_d` hem bağlam denemelerine
  hem hedef denemeye uygulanır. DSE, CTC kaybını düşürmek için `T_d`'yi bağlamdan
  çıkarıp tersine çevirmeyi öğrenmek zorundadır. 25 gerçek gün, böylece sınırsız
  sayıda sentetik "güne" çoğaltılır.
- **Gün tutarlılık kaybı:** Aynı günün iki ayrık bağlam alt kümesinden gelen `z_d`'ler
  birbirine çekilir, farklı günlerinkiler itilir (batch içi InfoNCE, τ = 0,1, ağırlık
  0,05). Böylece z, deneme kimliğini değil gün parmak izini kodlar.

### 4.3 Sapma-duyarlı dizi yönlendirici (Tomris kapısından türetildi)

Tomris kapısı `softmax(W·x_t)·8` yalnızca o anki kareye bakıyordu. Yeni kapı şöyle:

`g_t = 8 · softmax(W_r · [x_t ; c_t ; z_d])`, burada `c_t` kontrol GRU'sunun durumudur.

- `c_t`, kapılanmamış yama tokenları ve `z_d` üzerinde çalışan, genişliği 128 olan küçük
  bir nedensel GRU'dur. Döngüsel bağımlılık yoktur.
- **Grup dropout** (p = 0,1): Eğitimde bir dizi/tip grubunun tamamı sıfırlanır.
  Yönlendirici artıklığı öğrenir; bir dizi bozulduğunda yük diğerlerine kayar.
- Kapılar raporlanır: gün ve dizi bazında ortalama kapı ağırlıkları, kaymanın
  yorumlanabilir bir göstergesidir (makale için figür girdisi).

### 4.4 Bellek-Kapılı Ölçek Karışımı (MGSM) merdiveni: **Yenilik 2**

Ablasyonlar arasındaki etkileşim şunu gösteriyor: çok ölçek, bellekli Fusion'da yardım
etti, belleksiz Preview'de zarar verdi. Yorumumuz, çok ölçekli bağlamın bir **seçiciye**
ihtiyaç duyduğu. MGSM bu seçiciyi açık hale getirir: tekrarlayan bellek, her karede
hangi zaman ölçeğinin önemli olduğuna karar verir.

L = 3 aşamanın her biri şunları yapar:

1. **Ölçek karışımlı konv:** `LN(x^{l−1})` üzerinde paralel nedensel depthwise dallar
   çalışır; dilasyonlar {1, 2, 4, 8}, çekirdek 5 (blok başına alıcı alan 33 kare = 2,6 s).
2. **Bellek kapısı:** `π_t^l = softmax(W_π^l · [h_t^{l−1} ; z_d])`, dört dal üzerinde
   kare bazlı ağırlıklardır. Aşama 1'de `h^0 = c` (kontrol GRU'su) kullanılır; sonraki
   aşamalarda önceki aşamanın GRU çıktısı. `h_t^{l−1}` nedensel olduğu için karışım
   da nedenseldir, ve tüm katmanlar tam dizi üzerinde paralel hesaplanır (cuDNN GRU
   kullanılabilir).
3. `y = Σ_k π_{t,k}·dal_k` → GLU (tanh ⊙ sigmoid, Tomris bloğundaki gibi) → artık bağlantı.
4. **GRU belleği** (tek yönlü, genişlik 384): `x^l` girdisinden `h^l` üretir; ardından
   artık bağlantı + LayerNorm ve harici dropout gelir. CUDA'da resume'un bitwise
   tekrarlanabilir kalması için cuDNN iç dropout'u kullanılmaz.

Tomris'in 125 karelik sabit alıcı alanı yerine, yerel ölçekler bellek tarafından seçilir
ve uzun bağlamı GRU taşır.

### 4.5 Ara CTC, öz-koşullama ve artikülatör-çarpanlı başlık: **Yenilik 3**

- **Ara CTC (Tomris soyu):** Aşama 1'in çıktısına, Tomris tarzı tam bir dekoder gibi
  davranan ayrı bir CTC başlığı bağlanır. Posteriorları `W_sc·softmax(ℓ_t^1)` ile akışa
  geri eklenir (öz-koşullama). Aşama 2 ve 3, Fusion soyundaki bellek katmanlarıdır ve
  bu ilk hipotezi rafine eder.
- **Artikülatör-çarpanlı başlık:** `a_t = W_a·LN(x_t^3) ∈ R^A` (A ≈ 24 artikülatör
  özelliği: yer, tarz, ötümlülük, ünlü yüksekliği/arkalığı/yuvarlaklığı, diftong;
  blank ve sınır için ayrı boyutlar).
  Fonem logitleri: `s_t = M·a_t + W_res·LN(x_t^3) + b`. Burada `M ∈ {0,1}^{41×A}`,
  fonetik tablodan **sabit** bir matristir; sürümlenir ve hash'i kaydedilir.
- **Katman (tier) CTC'leri:** Fonem referansı deterministik olarak tarz, yer ve ötümlülük
  dizilerine eşlenir. Her diziye `a_t`'nin ilgili alt kümesinden yardımcı bir CTC
  uygulanır. Dizi uzunlukları fonem dizisiyle aynı olduğu için CTC uygulanabilirliği
  değişmez.
- Motivasyon: Ventral precentral girus ve 55b artikülatör hareketlerini kodlar.
  Fonemler arasında paylaşılan artikülatör yapısı, kaymanın bulanıklaştırdığı ince
  ayrımları (ikame hataları) düzenler.

### 4.5b Kayma-kalibreli blank: **Yenilik 4**

§2'de silme oranı, eğitimden uzaklaşan günlerde %5–6'dan %13–21'e çıkıyor: model kayma
altında blank basıyor. Sabit bir blank cezası bu etkiyi her güne aynı uygular. Bu yüzden
blank logiti gün durumuyla kaydırılır:

`s_t[blank] += w_bᵀ z_d + b_b` (sıfırla başlatılır; A0'da `z_d = z_0`).

Model, bağlamdan çıkardığı kayma miktarına göre blank eğilimini gün bazında ayarlar.
Çözümlemedeki blank cezası (D1) bunun üzerine validation'da ayarlanır. Ablasyon:
`blank_calibration=false`.

### 4.6 Tensör şekilleri ve parametre bütçesi

| Aşama | Çıktı | Yaklaşık parametre |
|---|---|---:|
| Girdi | B × T20 × 512 | — |
| DSE (özet MLP + havuzlama + hiperağ) | z_d: B × 64; FiLM/rank-4 eşleme | ~0,7 M |
| Fiziksel yama gömme | B × T80 × 8 × 48 → B × T80 × 384 | ~0,34 M |
| Kontrol GRU + yönlendirici | B × T80 × 128; kapılar B × T80 × 8 | ~0,2 M |
| 3 × MGSM aşaması (konv dalları + GLU + GRU-384) | B × T80 × 384 | ~4,0 M |
| Ara CTC + öz-koşullama + artikülatör başlığı + tier'ler | B × T80 × 41 (+ tier) | ~0,06 M |
| **Toplam (d = 384)** | | **~5,3 M** (ölçülen: 5.314.883) |
| Ölçek seçeneği (d = 512, grup başına 64) | | ~9 M |

Bugünkü modeller ~0,24 M parametreli. Kapasite artışı tek başına çözüm değildir (eğitim
PER'i zaten %7). Ancak §5'teki güçlü artırma ile birlikte, daha büyük model daha iyi
genelleşir. Genişlik, validation üzerinde {256, 384, 512} arasında seçilir.

## 5. Eğitim reçetesi

Kazancın büyük kısmının mimariden değil reçeteden gelmesi beklenir. Bu yüzden reçete,
GRU kontrolüne de **birebir** uygulanır (§9).

| Başlık | Ayar (başlangıç değeri; yalnızca validation'da sınırlı aramayla ayarlanır) |
|---|---|
| Gürültü | Beyaz gürültü σ = 0,5–1,0 (z birimi), kanal başına sabit ofset σ = 0,2, rastgele yürüyüş σ = 0,02/kare |
| Zaman | Zaman maskeleme: 2 maske, her biri ≤ 0,5 s. Hız bozulması ×[0,9, 1,1]; CTC uygulanabilirliği her örnekte yeniden doğrulanır |
| Kanal/dizi | Kanal dropout p = 0,1, grup dropout p = 0,1 |
| Gün kayması | Tutarlı sentetik gün dönüşümleri (§4.2); bağlam ve hedef için aynı dönüşüm |
| Düzenlileştirme | Katmanlar arası harici dropout 0,2–0,3, weight decay 0,05, EMA ağırlıkları (0,999) |
| Optimizasyon | AdamW, batch 32, 1 bin adım ısınma + kosinüs azalma, epoch yerine adım bazlı bütçe (40–60 bin adım), her 1 bin adımda validation PER ve EMA ile erken durdurma |
| Örnekleme | Yakınlık ağırlığı: %50 düzgün + %50 `w_d ∝ exp((gün_d − gün_max)/60)`. Val/test günleri gelecekte olduğu için yakın günlere ağırlık verilir |
| Kayıp | `L = CTC_son + 0,3·CTC_ara + 0,1·Σ CTC_tier + 0,05·L_gün` |
| Determinizm | Mevcut sözleşme korunur: seed'li RNG (artırma dahil), CPU CTC, cuDNN dropout yok, resume'da bitwise kontrol |

**İsteğe bağlı damıtma (Aşama 2b):** Çift yönlü (nedensel olmayan) bir öğretmen eğitilir,
nedensel öğrenciye kare bazlı KL ile damıtılır. Nihai model nedensel kalır; öğretmen
yalnızca eğitim sinyalidir.

**İsteğe bağlı veri genişletme:** Brain-to-Text '25'te, ilk validation tarihinden
(2023-12-08) önceki günlerde, mevcut session/cue çiftleriyle ve val/test cümleleriyle
örtüşmeyen yaklaşık **1.100 deneme** var (normalize metin eşleşmesiyle yapılmış kaba
sayım). Bunlar ayrı bir **kaynak gömmesi** ile DSE'ye girer. Önişleme farklı olduğu için
dizi sırası ve normalizasyon doğrulanmadan kullanılmaz. Validation fayda göstermezse ana
modele eklenmez. Daha sonraki 18 B2T'25 oturumu (2024-02 → 2025-04) testten sonra
geldiği için kronolojik protokolde eğitime **giremez**.

## 6. Çözümleme

| Katman | Açıklama | Not |
|---|---|---|
| D0 Greedy | Mevcut uygulama; nöral PER için referans | Karşılaştırılabilirlik |
| D1 Prefix beam + blank cezası | Beam 32. Blank log-olasılığına validation'da ayarlanan bir ceza uygulanır | Silme ağırlıklı hataya doğrudan karşı önlem |
| D2 Sözlük + kelime n-gram LM | CMUdict sözlüğü (eğitim sözlüğü ∪ harici frekans listesinden ilk N kelime) ve harici metinden eğitilmiş 3/4-gram LM. Çözülen kelimeler dondurulmuş kuralla fonemlere çevrilir | Sistem PER + WER |
| D3 (isteğe bağlı) LLM n-best yeniden puanlama | Küçük, yerel bir dil modeliyle n-best yeniden sıralanır | Maliyet/lisans kontrolünden sonra |
| Topluluk | 3 tohumun log-posteriorları kare bazında ortalanır, ardından D1/D2 uygulanır | Tohum seçimi yapılmaz |

**Sızıntı koruması (zorunlu):** LM ve sözlük metni, val/test cümlelerinin tam ve
normalize eşleşmelerinden arındırılır. Arındırılmış metnin hash'i plana yazılır.
Bu cümleler Switchboard tarzı kaynaklardan geldiği için kamuya açık metinlerde
bulunabilirler; filtre olmadan LM testi "bilir". 50 kelimelik denemeler için yalnızca
yayımlanmış 50 kelimelik sözlükle sınırlı bir çözümleme modu, deneme tipi metadata'sı
açıkça beyan edilerek ayrı raporlanabilir.

## 7. Değerlendirme protokolü ve izler

Mevcut kronolojik bütün-oturum bölünmesi, aynı test ID'leri ve oturum bazlı eşli
bootstrap korunur. Yeni girdi türleri ayrı **izler** halinde beyan edilir:

| İz | Test gününden ne kullanılabilir | Yorum |
|---|---|---|
| **A0 katı sıfır-atış** | Hiçbir şey (DSE `z_0` önseliyle çalışır) | Bugünkü sözleşmeye en yakın iz |
| **A1 nedensel etiketsiz** (ana iz) | Aynı günün **önceki** denemelerinin öznitelikleri; etiket yok | Kullanıma konabilir. Sıranın kronolojik olduğu blok/zaman alanlarından doğrulanmalı; MAT dosyasındaki sıra kronoloji kanıtı değildir |
| **B sözde-etiketle sürekli kalibrasyon** | A1'e ek olarak, önceki denemelerin LM çözümleri sözde etiket olarak kullanılır; yalnızca DSE ve başlık güncellenir | CORP (Fan ve ark., 2023) önceki çalışmadır; bizim katkımız olarak sunulmaz |
| **C az-örnekli kalibrasyon** | Her test gününün kronolojik olarak ilk ~50 "Training data" denemesi etiketli kullanılır | Klinik akışa uygun. Değerlendirme yalnızca kalan denemelerde yapılır; A izleriyle doğrudan karşılaştırılmaz |

**Train+val ile yeniden eğitim (ön kayıtlı):** Tüm kararlar train → val üzerinde
verildikten sonra, nihai model aynı ayarlarla ve sabit adım sayısıyla (kural önceden
yazılır) train+val üzerinde yeniden eğitilir. Validation günleri teste 5–35 gün daha
yakındır. §2'deki uzaklık eğilimi, bunun en ucuz büyük kaldıraçlardan biri olduğunu
gösteriyor. Yalnızca train ile eğitilmiş model de raporlanır.

**Test disiplini:** Test kümesi önceki 21 checkpoint'le zaten çözümlendi ve toplu
sonuçları biliniyor. Bu yüzden yeni plan JSON'u, gate'ler ve izler **test çözümlemesinden
önce** dondurulur. Test tek seferde çözümlenir, tüm tohumlar ve izler raporlanır.
Testten sonra hiçbir mimari veya ayar değişmez.

## 8. Aşamalar ve karar kapıları

Tüm kapılar validation üzerindedir. Eşikler tahmin değil, bir sonraki aşamaya geçme
kuralıdır.

| Aşama | İş | Kapı (validation) | Kapı geçilemezse |
|---|---|---|---|
| 0 | Plan, izler, sızıntı filtresi ve testlerin kaydı | Plan hash'i dondurulur | — |
| 1 | Reçete + float20 yama gömme + global standartlaştırma, **GRU kontrolü üzerinde** | Nöral PER ≤ %33 (bugün %41,3) | Artırma gücü ve genişlik taraması yapılır; mimari işine geçilmez |
| 2 | Tomris-Hybrid (DSE'siz) vs reçete-eşli GRU, 3 tohum | Ortalama ≥ 1 puan iyileşme ve 3/3 tohumda aynı işaret | Mimari üstünlük iddia edilmez; daha iyi omurgayla devam edilir ve bu dürüstçe yazılır |
| 3 | DSE + sentetik gün dönüşümleri (A0/A1) | A1 nöral PER ≤ %24 **ve** uzak günlerde (153–174) ≥ 5 puan iyileşme | DSE kapasitesi ve dönüşüm dağılımı gözden geçirilir; yeniden eşleme olmadan yalnızca FiLM denenir |
| 4 | Çözümleme D1/D2 + topluluk | A1 sistem PER ≤ %12 | Sözlük boyutu, LM düzeni ve blank cezası; D3 değerlendirilir |
| 5 | Train+val ile yeniden eğitim, 3 tohum, tek test çözümlemesi (A0, A1, B, C) | **Hedef: A1 sistem PER ≤ %10 (başarı ≥ %90)** | Sonuç, hedefe ulaşmasa da olduğu gibi raporlanır |

## 9. Yenilik iddiasını kanıtlama: ablasyon planı

Asıl kontrol, aynı girdi aşaması, aynı reçete, aynı DSE ve aynı çözümlemeyle çalışan,
parametre sayısı ±%2 eşleşmiş yığılmış bir GRU'dur (uygulanan: genişlik 416 × 4 katman,
5.287.439 parametre, −%0,5). Bu kontrol olmadan kazancın
mimariden mi yoksa reçeteden mi geldiği ayırt edilemez.

| Ablasyon | Neyi test eder |
|---|---|
| DSE → arama tablosu + birim geri dönüş | Yenilik 1'in katkısı |
| DSE'de rank-4 yeniden eşleme kapalı (yalnızca FiLM) | Birinci derece ötesi kayma modellemesi |
| Sentetik gün dönüşümleri kapalı | Kendinden denetimli kayma tersine çevirme |
| MGSM → dalların sabit eşit ortalaması | Yenilik 2: belleğin ölçek seçmesi |
| MGSM → tek ölçek (d = 1) | Çok ölçek etkisi, Tomris ablasyonuyla tutarlı mı? |
| Kapıların bağlamı yalnızca `x_t` (Tomris kapısı) | Sapma-duyarlı yönlendirme |
| Artikülatör başlığı ve tier CTC'leri kapalı | Yenilik 3 |
| Ara CTC / öz-koşullama kapalı | Tomris soyunun rafine edici katkısı |
| Kayma-kalibreli blank kapalı | Yenilik 4: gün durumundan blank kaydırma |

Her satır 3 tohumla çalıştırılır; seçim yalnızca validation'da yapılır; oturum bazlı
eşli bootstrap uygulanır. Çoklu karşılaştırma düzeltmesi raporlanır veya açıkça
"keşifsel" olarak etiketlenir. Devre dışı bırakılan modüllerin parametre sayıları ayrıca
yazılır (Tomris'teki "no-gates" notu gibi).

## 10. Yenilik iddiası ve önceki çalışmalar

İddia edilen yenilik, aşağıdaki bilinen bileşenlerin **ölçülmüş bir başarısızlık
profiline göre** bir araya getirilmesi ve üç somut mekanizmadır. Yayın öncesinde hedefli
bir literatür kontrolü yapılmalıdır:

| Bileşenimiz | En yakın bilinen çalışma | Fark (doğrulanması gerekir) |
|---|---|---|
| DSE + tutarlı sentetik gün dönüşümleri | HyperNetworks (Ha ve ark., 2016), FiLM (Perez ve ark., 2018), ADAN (Farshchian ve ark., 2019), NoMAD (Karpowicz ve ark., 2022), NDT2/POYO oturum gömmeleri | Etiketsiz gün istatistiklerinden amortize edilmiş adaptör; sentetik dönüşümü bağlam ve hedefte tutarlı uygulayarak tersine çevirmeyi öğretme |
| MGSM merdiveni | TCN (Bai ve ark., 2018), Selective Kernel Networks (Li ve ark., 2019), Conformer (Gulati ve ark., 2020) | Ölçek seçiminin global havuzlama ya da dikkat yerine nedensel tekrarlayan durumdan, kare bazında yapılması |
| Ara CTC + öz-koşullama | Intermediate CTC (Lee ve Watanabe, 2021), self-conditioned CTC (Nozaki ve Komatsu, 2021) | Kendisi yeni değil; Tomris soyunu rafine edici ilk dekoder olarak kullanma |
| Artikülatör-çarpanlı başlık | ASR'de fonolojik özellik çıkarımı; konuşma BCI'da artikülatör ara temsiller (Chartier ve ark., 2018) | Sabit fonem × özellik matrisiyle çarpanlı CTC başlığı ve tier CTC'lerinin intrakortikal fonem çözümlemede kullanılması |
| Kayma-kalibreli blank | CTC'de sabit blank cezası / sıcaklık ayarı | Blank eğiliminin etiketsiz gün durumundan, gün bazında öğrenilmesi |
| Sözde-etiketle kalibrasyon (iz B) | CORP (Fan ve ark., 2023) | Katkı değil; temel olarak kullanılır |
| Artırma, LM çözümleme | SpecAugment (Park ve ark., 2019), Willett ve ark. (2023), Card ve ark. (2024) | Katkı değil |

## 11. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| 25 gerçek gün DSE'ye az gelebilir | Hiperağ ezber yapar | Sentetik dönüşümler, bağlam dropout'u, `z_0` geri dönüşü, rank kısıtı |
| Validation'a uyum (6 gün, çok sayıda deney) | Testte iyimserlik kaybı | Arama bütçesi sınırlanır, tüm denemeler yayımlanır, kapılar önceden yazılır |
| LM sızıntısı | Geçersiz sistem PER | Zorunlu filtre + hash + test |
| Kronolojik sıra doğrulanmazsa | A1/C izleri geçersiz | Blok/zaman alanlarından doğrulanamazsa A1, "aynı günün diğer denemeleri" (transdüktif) olarak yeniden adlandırılır |
| CPU CTC + büyük model | Eğitim süresi uzar | Batch ve adım bütçesi ölçülür; GPU CTC ancak determinizm testi geçerse kullanılır |
| LM/decoder bağımlılığının Python 3.14 uyumu | Kurulum engeli | Bağımlılık lisans ve uyum kontrolünden sonra `uv.lock`'a sabitlenir; alternatif olarak saf Python prefix beam kullanılır |
| %90 hedefine ulaşılamayabilir | Beklenti yönetimi | İz ve aşama bazında dürüst raporlama; C izi ayrı sunulur |

## 12. Uygulama haritası

| Modül | Durum |
|---|---|
| `hybrid.py` | `HybridConfig`, `HybridDecoder`: DSE, `DayAdapter` (FiLM + rank-r), nedensel yama gömme, kontrol GRU + yönlendirici, `MGSMStage`, ara CTC + öz-koşullama, artikülatör başlığı + tier'ler, kayma-kalibreli blank, GRU kontrolü. Her ablasyon bir config anahtarı |
| `articulatory.py` | Dondurulmuş fonem → özellik matrisi (27 boyut), tier etiketleri, `TABLE_SHA256` |
| `preprocessing.py` | `GlobalStandardizer`: tüm günlere aynı havuz z-skoru |
| `augment.py` | Seed'li gürültü/sürüklenme/maske/hız (CTC-güvenli)/kanal dropout; tutarlı `DayTransform` |
| `hybrid_train.py` | `ContextBank` (yalnızca öznitelik, şu anki/gelecek deneme hariç), yakınlık örneklemesi, AdamW + ısınma/kosinüs, EMA, yardımcı kayıplar, InfoNCE, bitwise resume, A0/A1 değerlendirme, train+val sabit bütçe modu, CLI |
| `decode.py` | Prefix beam + blank cezası (D1), sözlük trie + Kneser-Ney n-gram LM (D2), kelime → fonem dondurulmuş kural, `filter_heldout` sızıntı filtresi |
| `experiments/tomris-hybrid-2026.json` | 48 koşu: aşama 1–3, 9 ablasyon × 3 tohum, train+val final; kapılar ve izler |
| `tests/test_hybrid.py`, `test_decode.py`, `test_augment.py` | Gelecek kare ve dolgu sızıntısı, bağlamın yalnızca önceki denemeler olması, artırma determinizmi, bitwise resume, LM normalizasyonu, sızıntı filtresi |

Henüz uygulanmayanlar: iz B (sözde-etiket kalibrasyonu), iz C, damıtma (Aşama 2b), D3 LLM
yeniden puanlama, B2T'25 veri genişletmesi ve D1/D2 için komut satırı sarmalayıcısı.

## Kanıt kaynağı

§2'deki sayılar, mevcut `artifacts/voice-2026-fusion/*/best.pt` checkpoint'lerinin
`datasets/voice2026` validation (1.496 deneme) ve eğitim alt kümesi (her 10. deneme)
üzerinde CPU'da yeniden değerlendirilmesinden gelir. Yeniden standartlaştırma denemesi,
validation özniteliklerini etiketsiz kullanan keşifsel bir analizdir; "ilk 20 deneme"
MAT dosyası sırasına göredir ve kronolojisi doğrulanmamıştır. Bu analizler kayıtlı
deney değildir ve yalnızca tasarım motivasyonu olarak kullanılır.
