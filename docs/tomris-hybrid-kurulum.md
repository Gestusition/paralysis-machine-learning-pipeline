# Tomris-Hybrid kurulum rehberi (Windows, PowerShell)

Bu rehber, sıfırdan bir Windows bilgisayarda Tomris-Hybrid modellerini çalıştırmak için
**neyin indirileceğini ve hangi sırayla** yapılacağını anlatır. Komutları PowerShell'e
tek tek yapıştırın. Her komut bitmeden bir sonrakine geçmeyin.

> **Her şey tek yerde:** son model (test başarısı %93,45), dil modeli, test çıktıları ve
> kısa kullanım talimatı GitHub'daki **`tomris-hybrid-final`** release sayfasında:
> https://github.com/Gestusition/paralysis-machine-learning-pipeline/releases/tag/tomris-hybrid-final
> (deponun ana sayfasında sağdaki **Releases → Latest**). Bu rehber, aynı adımların ayrıntılı
> halidir; son model için 5c'ye bakın.

| Ne gerekir | Neden |
|---|---|
| NVIDIA ekran kartı (8 GB+) ve güncel sürücü | Yalnızca **eğitim** için. Değerlendirme ve çözümleme CPU'da da çalışır |
| 16 GB+ RAM | Eğitim ~6 GB, değerlendirme daha azını kullanır |
| ~75 GB boş disk | 26 GB arşiv + ~15–20 GB hazırlanmış veri + ~6 GB GPU ortamı. Arşiv, hazırlıktan sonra silinebilir |

## 1. Araçlar (bir kez)

```powershell
winget install -e --id Git.Git
winget install -e --id GitHub.cli
winget install -e --id astral-sh.uv
```

PowerShell'i kapatıp yeniden açın. Sonra GitHub'a giriş yapın; tarayıcıda çıkan kodu
PowerShell'deki kodla onaylayın:

```powershell
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
```

## 2. Kod

```powershell
cd $HOME\Documents
git clone https://github.com/Gestusition/paralysis-machine-learning-pipeline.git
cd paralysis-machine-learning-pipeline
git switch tomris-hybrid-stage1
```

Bundan sonraki her komut **bu klasörde** çalıştırılır. Yeni bir PowerShell açtığınızda
önce `cd $HOME\Documents\paralysis-machine-learning-pipeline` yazın.

## 3. GPU Python ortamı

```powershell
uv venv artifacts\.venv-gpu --python 3.14
uv pip install --python artifacts\.venv-gpu\Scripts\python.exe --index-strategy unsafe-best-match --index https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128 numpy h5py scipy cmudict "filelock>=4,<5"
uv pip install --python artifacts\.venv-gpu\Scripts\python.exe --no-deps -e .
.\artifacts\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Son satır `True` yazmalı. GPU yoksa `False` yazar; değerlendirme ve çözümleme komutlarında
`--device cuda` yerine `--device cpu` kullanın.

## 4. Nöral veri (Dryad, 2026 sürümü)

Yalnızca **`t15_neural_data.zip`** dosyası gerekir (26.158.469.306 bayt). README ve
"control experiment" dosyaları gerekmez.

- Sayfa: https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f
- Ya da PowerShell'den (kesilirse aynı komut kaldığı yerden devam eder):

```powershell
curl.exe -L -C - -o $HOME\Downloads\t15_neural_data.zip https://datadryad.org/api/v2/files/4750565/download
```

Hazırlama (30–60 dakika; arşivin SHA-256'sını kendisi doğrular):

```powershell
.\artifacts\.venv-gpu\Scripts\python.exe -m paralysis_pipeline.voice --archive $HOME\Downloads\t15_neural_data.zip --out artifacts\voice-source --overrides datasets\voice2026\cue-corrections.json
```

Sonunda `"n_trials": 8489`, `"n_sessions": 37` ve repodaki `datasets\voice2026\source.json`
ile aynı `splits_sha256` (`fdc1a223…375d`) görünmelidir.

## 5. Eğitilmiş modeller (GitHub release)

Eğitimi tekrarlamanız gerekmez. Hazır modelleri indirin:

```powershell
gh release download model-s1-gru-recipe-s0 --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts\tomris-hybrid\s1-gru-recipe-s0
gh release download model-hybrid-s0 --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts\tomris-hybrid\hybrid-s0
```

Her release sayfası `best.pt` dosyasının SHA-256'sını yazar; `Get-FileHash` ile kontrol edin.
Güncel release listesi ve sonuçlar için: [tomris-hybrid-results.md](tomris-hybrid-results.md).

## 5b. Dil modeli ve hazır validation çıktıları (GitHub release)

```powershell
gh release download lm-fineweb-3gram --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts\lm
gh release download results-hybrid-validation --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts
Expand-Archive artifacts\tomris-hybrid-validation-outputs.zip -DestinationPath artifacts
```

- `artifacts\lm\fineweb-3gram.json.gz` (19,6 MB): sızıntıdan arındırılmış, 3 milyon web
  cümlesiyle kurulmuş dil modeli. Kullanmak için ~2 GB RAM yeter.
- Zip, validation tahminlerini ve çözümleme sonuçlarını içerir (`trial_id` ile
  `datasets\voice2026\metadata\trials.csv`'ye bağlanır). **Makale tabloları ve grafikleri
  için GPU'ya ve nöral veriye gerek yoktur**; 4. ve 6. adımları atlayabilirsiniz.

## 5c. Son model (test başarısı %93,45) ve test çıktıları

```powershell
gh release download tomris-hybrid-final --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts\final
New-Item -ItemType Directory -Force artifacts\tomris-hybrid-ft\ft-hybrid-trainval-s0, artifacts\lm | Out-Null
Copy-Item artifacts\final\tomris-hybrid-final-best.pt artifacts\tomris-hybrid-ft\ft-hybrid-trainval-s0\best.pt
Copy-Item artifacts\final\fineweb-3gram.json.gz artifacts\lm\
Expand-Archive artifacts\final\tomris-hybrid-test-outputs.zip -DestinationPath . -Force
Get-FileHash artifacts\tomris-hybrid-ft\ft-hybrid-trainval-s0\best.pt
```

Son satır `A1A145668D758880…E6B618` yazmalı. Sonuç `artifacts\tomris-hybrid-test\decode-A1\metrics.json`
içinde (GPU ve veri gerekmez). Modeli kendiniz test etmek için (3. ve 4. adımlar gerekli):

```powershell
.\artifacts\.venv-gpu\Scripts\python.exe -m paralysis_pipeline.hybrid_train evaluate --plan experiments\tomris-hybrid-2026.json --checkpoint artifacts\tomris-hybrid-ft\ft-hybrid-trainval-s0\best.pt --split test --track A1 --out artifacts\repro-test-A1 --data artifacts\voice-source\full --device cuda
.\artifacts\.venv-gpu\Scripts\python.exe -m paralysis_pipeline.decode_eval --runs artifacts\repro-test-A1 --split test --lm-model artifacts\lm\fineweb-3gram.json.gz --settings-from artifacts\tomris-hybrid-decode\ft-proxy-holdout-fineweb\metrics.json --out artifacts\repro-decode-A1
```

İkinci komut sistem PER %6,55 vermelidir. Testte yalnızca bu dondurulmuş ayarlar kullanılır.

## 6. Değerlendirme ve çözümleme (validation)

Model çıktılarını kaydetme (GPU'da ~5–10 dakika):

```powershell
.\artifacts\.venv-gpu\Scripts\python.exe -m paralysis_pipeline.hybrid_train evaluate --plan experiments\tomris-hybrid-2026.json --checkpoint artifacts\tomris-hybrid\hybrid-s0\best.pt --split val --track A1 --out artifacts\tomris-hybrid-eval\hybrid-s0-val-A1 --device cuda --data artifacts\voice-source\full
```

Sözlük + dil modeliyle sistem PER (CPU, ~15–30 dakika):

```powershell
.\artifacts\.venv-gpu\Scripts\python.exe -m paralysis_pipeline.decode_eval --runs artifacts\tomris-hybrid-eval\hybrid-s0-val-A1 --split val --out artifacts\tomris-hybrid-decode\hybrid-val --workers 4
```

Dış metinli dil modeliyle (en iyi sonuç; 8–16 GB RAM'li bilgisayarlarda `--workers 1`):

```powershell
.\artifacts\.venv-gpu\Scripts\python.exe -m paralysis_pipeline.decode_eval --runs artifacts\tomris-hybrid-eval\hybrid-s0-val-A1 --split val --out artifacts\tomris-hybrid-decode\hybrid-val-fineweb-2 --lm-model artifacts\lm\fineweb-3gram.json.gz --workers 1
```

Çıkış klasörü zaten varsa komutlar üzerine yazmayı reddeder; yeni bir `--out` adı verin.

## 7. Eğitim (isteğe bağlı)

```powershell
.\artifacts\.venv-gpu\Scripts\python.exe -m paralysis_pipeline.hybrid_train train --plan experiments\tomris-hybrid-2026.json --run hybrid-s0 --out artifacts\tomris-hybrid --device cuda --data artifacts\voice-source\full
```

RTX 4060 Ti'da ~1 s/adım, 50.000 adım ≈ 14–15 saat. Ctrl+C ile durdurup aynı komutun
sonuna `--resume` ekleyerek kaldığı yerden **aynı sonuçla** devam ettirebilirsiniz. Koşu
adları ve aşamalar `experiments\tomris-hybrid-2026.json` içindedir.

## Kurallar

- **Testte ayar denemeyin.** Plan donduruldu ve test bir kez çözüldü; test yalnızca 5c'deki
  dondurulmuş ayarlarla yeniden üretilebilir. Yeni ayarlar validation'da seçilir.
- Ağırlıklar, hazırlanmış veri ve tahminler Git'e commit edilmez (`artifacts\` yok sayılır).
  Modeller release eki olarak paylaşılır.
