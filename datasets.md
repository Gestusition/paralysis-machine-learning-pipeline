# Veri Seti Taraması — Paralysis ML Pipeline (Neuralink odaklı)

Kriter: 2025–2026 yayın/güncelleme, resmi veri kaynağı (Kaggle, PhysioNet, Dryad, Figshare/Scientific Data, Zenodo).
Tarama tarihi: 2026-10-08

## Önemli not: Neuralink kamuya açık veri yayınlamıyor
Neuralink'in kendi klinik deneylerine (PRIME, CONVOY vb.) ait açık veri seti yok. Bu nedenle en yakın vekil
(proxy) veri, aynı teknoloji sınıfındaki **intrakortikal mikroelektrot BCI** kayıtlarıdır (BrainGate / UC Davis / Stanford).
Neuralink'in N1 implantı da motor korteksten spike kaydı yaptığı için bu veriler doğrudan karşılaştırılabilir.
Kaggle'daki "Neuralink Compression Challenge" (kepler296b) 2024 tarihli ve lisansı belirsiz, kriter dışı.

---

## A. Birinci öncelik: invaziv BCI + felç (Neuralink'e en yakın)

| # | Veri seti | Kaynak | Tarih | Hasta grubu | İçerik | Lisans |
|---|---|---|---|---|---|---|
| 1 | **Brain-to-Text '25** | [Kaggle yarışması](https://www.kaggle.com/competitions/brain-to-text-25/data) + [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85) | Tem 2025 | ALS + ağır dizartri (1 katılımcı, T15) | 256 intrakortikal elektrot (konuşma motor korteksi), 10.948 cümle, 45 oturum / 20 ay, train/val/test ayrımı, ~11.6 GB, baseline RNN dahil | Dryad (CC0) |

- Kod: [Neuroprosthetics-Lab/nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) (Card et al., NEJM 2024)

### ✅ SEÇİLDİ — Birincil (orijinal) kaynak bilgileri
- **Veri seti:** Card, N. S., Wairagkar, M., Iacobacci, C., et al. (2025). *Data for: An accurate and rapidly calibrating speech neuroprosthesis* [Dataset]. Dryad. https://doi.org/10.5061/dryad.dncjsxm85
  - İlk sürüm 9 Eki 2024 (sadece 59 MB özet pkl'ler); **nöral veri sürümü 3 Tem 2025** (11.59 GB) → 2025 kriterine uyuyor.
  - Dosyalar: `t15_copyTask_neuralData.zip` (11.05 GB, ana veri, hdf5), `t15_pretrained_rnn_baseline.zip` (485 MB), `t15_copyTask.pkl` (58 MB), `t15_personalUse.pkl` (1 MB)
  - Lisans: Dryad politikası gereği CC0
- **Makale:** Card, N. S., et al. (2024). An Accurate and Rapidly Calibrating Speech Neuroprosthesis. *New England Journal of Medicine*, 391(7), 609–618. https://doi.org/10.1056/NEJMoa2314132
- **Kurum:** UC Davis Neuroprosthetics Lab (Brandman & Stavisky), BrainGate2 klinik çalışması
- **Veri yapısı:** 10.948 cümle, 45 oturum / 20 ay; her deneme = 512 özellik (256 elektrot × [threshold crossings + spike band power]), 20 ms bin; 4 array (ventral 6v, area 4, 55b, dorsal 6v); train/val/test (test etiketsiz)
- **Projenin ana veri seti olarak önerilen.** Hem Kaggle'da hem resmi depoda, hazır benchmark (WER) metriği var.

### Hata oranı — baseline PER (fonem hata oranı)
Kaynak: repodaki `datasets/b2t25/metadata/baseline_per_session.csv` ve `datasets/b2t25/README.md` (*Baseline reference*).
Model: veri seti yazarlarının önceden eğitilmiş RNN'i (5 katmanlı GRU, 768 birim, güne özel giriş katmanları, 20 ms özellikler), en iyi doğrulama adımı (batch 96.000).

| Ölçüt | Değer |
|---|---|
| Ortalama doğrulama PER (resmi log) | **0,101** (~%10,1) |
| Oturum başına PER — `val` (41 oturum) | ort. 0,104 · medyan 0,092 · min 0,012 · maks 0,306 |
| Oturum başına PER — `test` (41 oturum) | ort. 0,104 · medyan 0,092 · min 0,011 · maks 0,335 |
| Yıla göre ort. `val` PER | 2023: 0,081 (26 oturum) · 2024: 0,108 (9) · 2025: 0,201 (6) |
| En iyi oturumlar (`val`) | t15.2023.11.19 (0,012), t15.2023.11.17 (0,014), t15.2023.11.04 (0,021) |
| En kötü oturumlar (`val`) | t15.2025.03.14 (0,306), t15.2025.01.10 (0,241), t15.2025.03.30 (0,215) |

- Hata oranı implanttan sonra geçen süre arttıkça yükseliyor: 2025 oturumlarında 2023'ün yaklaşık 2,5 katı. Bu, zaman içinde yeniden kalibrasyon gerektiğini gösteriyor.
- **Dikkat (yalnızca dış referans):** Checkpoint resmi doğrulama bölümünde seçildi ve bizim `test` setimiz bu bölümün alt kümesi. Model 2025 dahil 45 oturumun hepsiyle eğitildi. Bu yüzden bu sayılar bağımsız bir test sonucu değil, kronolojik genelleme kanıtı da değil.
- Bu PER, dil modeli olmadan fonem düzeyinde ölçülüyor. Makaledeki kelime hata oranı (WER) dil modeli eklenmiş çevrimiçi sistemin sonucu, bu yüzden doğrudan karşılaştırılamaz.

### Hata oranı — `main`'deki güncel model: Tomris-Fusion
Kaynak: repo `main` (commit `17f77a5`) → `docs/tomris-2026-results.md` ve `docs/evidence/voice-2026-audit.json`. Deney planı: `experiments/tomris-fusion-2026.json`. Sonuçlar 2026-10-09'da kaydedildi.

**Sonuç: test PER %50,82 ± 0,78** (3 tohum ortalaması, 95% güven aralığı %50,04–51,61). Başarı (1 − PER) yaklaşık **%49,2**.

| Ölçüt | Değer |
|---|---|
| Ortalama test PER (3 tohum) | **%50,82** |
| Tohumlar arası standart sapma | 0,32 puan |
| Hata payı (95% GA, t-dağılımı, n=3) | **± 0,78 puan** → [%50,04 – %51,61] |
| Tohum bazında test PER | s0: %50,87 · s1: %50,49 · s2: %51,11 |
| Tohum bazında validation PER | s0: %43,53 · s1: %43,57 · s2: %44,45 |
| Hata türleri (3 tohum toplamı, referansa oranla) | yer değiştirme %28,2 · silme %20,5 · ekleme %2,2 |
| Parametre sayısı | 237.201 |
| Test kümesi | 1.750 deneme, 42.321 referans fonem tokenı (kelime sınırları dahil), 6 oturum |

**Belirtilmesi gereken güncel veriler:**
- **Veri seti:** Brain-to-Text '25 değil, aynı katılımcının (T15) **Mayıs 2026 nöral sürümü** (`datasets/voice2026`) kullanıldı: 37 oturum, 8.489 deneme. Bölüm sayıları 5.118 train / 1.496 val / 1.750 test, ayrıca 125 deneme cümle/telaffuz çakışması nedeniyle dışarıda bırakıldı. Girdi int8, 80 ms.
- **Kronolojik ayrım:** Önce train, sonra val, sonra test günleri geliyor. Test günleri eğitimde hiç görülmedi. Bu yüzden yukarıdaki baseline'ın ~%10'u ile doğrudan karşılaştırılamaz.
- **Kontrol modeline göre:** Benzer boyuttaki GRU (genişlik 112, 240.809 parametre) ortalama %49,65 PER alıyor. Fusion bundan 1,17 puan daha kötü. Tohum bazında fark s0'da +3,81 puan [GA +1,11, +6,85], s1'de −0,26 [−0,78, +0,33], s2'de −0,04 [−0,90, +1,11]. Yani Fusion'ın GRU'dan daha iyi olduğu iddia edilemez.
- **`main`'deki en düşük PER:** GRU, genişlik 96, ortalama %48,87.
- **Bileşen analizi (tek tohum):** Kapılar (gate) kaldırılınca hata +1,97 puan artıyor, çok ölçekli yapı kaldırılınca +2,39 puan artıyor. Yani bu iki bileşen Fusion'da işe yarıyor.
- **Sınırlar:** Tek katılımcı, 6 test oturumu, dil modeli yok (greedy CTC). Hedefler sesli kayıttan değil, cümle ipucundan türetilen CMUdict fonemleri. Kaynak BrainGate, Neuralink değil.
- **Geliştirme aşamasında (henüz `main`'de değil):** `feature/tomris-hybrid` dalındaki Tomris-Hybrid aşama 1 tek tohumla **validation PER %21,32** aldı. Önceki GRU'da bu değer %41,29'du. Test henüz ölçülmedi. Hedef sistem PER ≤ %10.

### Yerel durum — veri git'e girmiyor
- Ham ve tam veri şimdilik **yalnızca yerelde** tutuluyor ve `.gitignore` ile repo dışında bırakılıyor:
  - `brain-to-text-25/`: ham Kaggle/Dryad indirmesi (~13 GB)
  - `datasets/b2t25/full/`: 45 oturumun sıkıştırılmış 80 ms hali
  - `datasets/b2t25/native_20ms/`: 20 ms doğrulama denemeleri
  - `datasets/b2t25/*.zip`, `datasets/b2t25/SHA256SUMS`, `datasets/b2t25/t15_pretrained_rnn_baseline/`: indirilen release dosyaları ve baseline checkpoint
- Repoda yalnızca metadata, split'ler, baseline ayarları (`args.yaml`) ve 3 oturumluk `mini/` örneği takip ediliyor.
- Yukarıdaki hata oranları bu takip edilen `baseline_per_session.csv` dosyasından alındı. Yerelde tam veri olmadan da yeniden üretilebilir.

## B. Non-invaziv BCI + felçli / ALS hastaları

| # | Veri seti | Kaynak | Tarih | Hasta grubu | İçerik | Lisans |
|---|---|---|---|---|---|---|
| 2 | **bigP3BCI** | [PhysioNet](https://physionet.org/content/bigp3bci/1.0.0/) | 19 May 2025 | ALS + sağlıklı (çok çalışma) | P300 speller EEG, 256 Hz, eye-tracker, ALSFRS-R skorları, 44.6 GB | CC BY 4.0 |
| 3 | **SCI EMG el hareketi çözümleme** | [Zenodo 17611318](https://zenodo.org/records/17611318) | 14 Kas 2025 | Omurilik yaralanması (S1–S8, muhtemelen 8 kişi) | EMG ile el hareketi decode, MATLAB, ~4.4 GB, J. Neural Eng. makalesi | CC BY 4.0 |

## C. İnme (stroke) kaynaklı felç — motor imagery EEG (rehabilitasyon BCI)

| # | Veri seti | Kaynak | Tarih | Hasta grubu | İçerik | Lisans |
|---|---|---|---|---|---|---|
| 4 | **Lower-limb MI EEG, longitudinal** (Liu et al.) | [Scientific Data](https://www.nature.com/articles/s41597-025-04618-4) / [Figshare](https://springernature.figshare.com/articles/dataset/Lower_limb_motor_imagery_EEG_dataset_based_on_the_multi-paradigm_and_longitudinal-training_of_stroke_patients/27130299) | Şub 2025 | 27 inme hastası | Alt ekstremite MI, tedavi öncesi/sonrası/takip oturumları, elektrik stimülasyonu, BIDS | CC BY 4.0 |
| 5 | **UET175** | [Frontiers makale](https://pmc.ncbi.nlm.nih.gov/articles/PMC12209182/) / [GitHub](https://github.com/nmk-k66-uet/UET175) | Haz 2025 | 30 inme hastası | 22 kanal EEG, 4 sınıf MI (sağ/sol kol, sağ/sol bacak) | Veri lisansı repoda kontrol edilmeli |

---

## D. Ek tarama (2. tur) — yeni bulunanlar

### D1. İnvaziv BCI, felçli hastalar (Neuralink'e en yakın sınıf)

| # | Veri seti | Kaynak | Tarih | Hasta grubu | İçerik | Not |
|---|---|---|---|---|---|---|
| 6 | **Inner speech in motor cortex** (Kunz et al., *Cell* 2025) | [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.gf1vhhn1j) | Tem 2025 | 4 katılımcı (ALS / felç) | İç konuşma (sesli olmayan düşünce) vs denenen konuşma, intrakortikal, ~10.8 GB, görev bazlı zip'ler | Mahremiyet / "neuro-privacy" tartışması için çok iyi (şifre-düşünce ile decode açma) |
| 7 | **Instantaneous voice synthesis** (Wairagkar et al., *Nature* 2025) | [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f) | May 2025 | ALS + ağır dizartri (T15) | 256 elektrot, beyin → anlık ses sentezi, **~710 MB** | Küçük boyut — hızlı prototip için ideal |

### D2. İnme rehabilitasyonu (Scientific Data, 2025–2026)

| # | Veri seti | Kaynak | Tarih | Hasta grubu | İçerik |
|---|---|---|---|---|---|
| 8 | **Multisession fNIRS-EEG, post-stroke motor recovery** | [Scientific Data](https://www.nature.com/articles/s41597-026-06803-5) | 2026 | İnme hastaları | Çok oturumlu fNIRS + EEG (+ECG, EMG), sağlam vs paretik el hareketi — iyileşmeyi zaman içinde izleme |
| 9 | **Multi-paradigm EEG, upper-limb rehab** | [Scientific Data](https://www.nature.com/articles/s41597-025-06147-6) | 2025 | 28 sağlıklı (inme odaklı görevler) | 6 rehabilitasyon paradigması, ham + işlenmiş EEG |
| 10 | **EEG-controlled exoskeleton** | [Scientific Data](https://www.nature.com/articles/s41597-026-07476-w) | 2026 | Sağlıklı, longitudinal | MI ile alt ekstremite exoskeleton kontrolü, EEG/EOG/IMU |
| 11 | **EEG-EMG-kinematics wrist pointing** | [Scientific Data](https://www.nature.com/articles/s41597-026-07287-z) | 2026 | 45 sağlıklı | Robotik bilek exoskeleton, nörorehabilitasyon biyobelirteç baseline'ı |

### D3. Sınırda / doğrulanması gereken
- **ISLES'24** (inme lezyon MRI + 3 ay klinik sonuç), [Zenodo](https://zenodo.org/records/17736412/latest): ilk yayın 2024, Zenodo sürümleri 2025–2026. Hocaya "2025 sürümü" diye kabul ettirilebilir mi sorulmalı.
- **Card et al., *Nature Medicine* 2026** (T15, 444 oturum, uzun süreli evde BCI kullanımı) — [PubMed](https://pubmed.ncbi.nlm.nih.gov/42297978/). Verinin açık olup olmadığı doğrulanamadı.
- **Kaggle'da** 2025–2026 için felç/BCI'ye özel tek resmi kaynak hâlâ Brain-to-Text '25. Diğer Kaggle EEG setleri eski benchmark kopyaları (EEGMMIDB, BCI IV 2a).

---

## E. Kapsam genişletildi: her türlü felç (3. tur)

Felç türleri haritası → veri durumu (2025–2026):

| Felç türü | Neuralink ile ilişkisi | 2025–2026 veri seti | Durum |
|---|---|---|---|
| ALS (ilerleyici felç) | Doğrudan — Neuralink'in hedef hastalarından | #1, #2, #6, #7 + **BRAINTEASER** (aşağıda) | ✅ Güçlü |
| Omurilik yaralanması (tetrapleji/parapleji) | Doğrudan — Neuralink'in ilk hastası (Noland Arbaugh) | #3 (Zenodo EMG), **ODC-SCI 2025** (aşağıda) | ✅ Orta |
| İnme (hemipleji) | Dolaylı — motor rehabilitasyon BCI | #4, #5, #8 | ✅ Güçlü |
| Multiple Skleroz | Dolaylı — motor engellilik ilerlemesi | **BRAINTEASER** | ✅ |
| Serebral palsi | Dolaylı | 2025 açık veri bulunamadı (Kidziński 2020 video seti eski) | ❌ |
| Yüz felci (Bell's palsy) | Zayıf (periferik sinir) | 2025 açık veri yok; YFP/MEEI eski | ❌ |
| Ses teli felci | Zayıf | 2025 makaleler var, açık veri yok | ❌ |
| Guillain-Barré, brakiyal pleksus | Zayıf | Bulunamadı | ❌ |

### Yeni bulunanlar

| # | Veri seti | Kaynak | Tarih | Hasta grubu | İçerik |
|---|---|---|---|---|---|
| 12 | **BRAINTEASER** (ALS & MS progression) | [Scientific Data](https://www.nature.com/articles/s41597-025-06095-1) | Kas 2025 | 2.290 ALS + 723 MS | Klinik + giyilebilir sensör + çevresel veri, hastalık ilerlemesi (iDPP@CLEF yarışması), anonim |
| 13 | **ODC-SCI public datasets** | [odc-sci.org](https://odc-sci.org/data/public) | 2025 kayıtları | Kronik torasik SCI (+ preklinik) | Perilezyonel spinal nöromodülasyon (stimülasyon) sonrası klinik sonuçlar — "elektronik implant ile felç tedavisi" kolu |
| 14 | MUSED-I sEMG (Kaggle) | [Kaggle](https://www.kaggle.com/datasets/mustafamarwat/mused-i-semg-dataset-for-stroke-rehabilitation) | Tarih doğrulanamadı | 11 sağlıklı + 2 inme | Myo armband EMG — çok küçük, yedek seçenek |

### ⚠️ Kaggle uyarısı
Kaggle'daki "Facial droop and facial paralysis image" veri seti 2026'da kaldırıldı: inme hastası diye etiketlenen
görsellerin içinde stok fotoğraflar, ünlüler ve Bell's palsy hastaları çıktı ([Retraction Watch](https://retractionwatch.com/2026/07/29/kaggle-removes-problematic-stroke-dataset-for-copyright-infringement/)).
Ayrıca popüler "Stroke Prediction" tablo verilerinin kaynağı belirsiz ([Retraction Watch](https://retractionwatch.com/2026/05/18/kaggle-dataset-clinical-models-stroke-diabetes/)).
→ Kaggle'da yalnızca **kaynağı belli** (yayınlanmış makaleye bağlı) veri kullanılmalı. Brain-to-Text '25 bu açıdan güvenli.

---

## Kriter dışı ama referans olarak faydalı (2025 öncesi)
- [Handwriting BCI — Kaggle](https://www.kaggle.com/datasets/saurabhshahane/handwriting-bci): SCI'li hasta, intrakortikal, el yazısı decode (Willett 2021). Kaggle'da, ama eski.
- EEGET-ALS (Scientific Data, 2024): ALS EEG + eye-tracking.
- BNCI 2019-001: SCI hastalarında MI EEG (2019).

## Önerilen pipeline kurgusu
1. **Ana model:** Brain-to-Text '25 (intrakortikal → metin) — Neuralink'in "konuşamayan felçli hastaya iletişim" faydasını doğrudan modeller.
2. **Karşılaştırma / genelleme:** bigP3BCI (ALS, non-invaziv) → invaziv vs non-invaziv performans farkı = Neuralink'in katma değeri argümanı.
3. **Motor rehabilitasyon kolu:** Liu 2025 + UET175 (inme) ve Zenodo SCI EMG → hareket niyeti decode.
