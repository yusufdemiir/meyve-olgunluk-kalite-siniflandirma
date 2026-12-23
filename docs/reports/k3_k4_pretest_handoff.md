# K3 — K4 test öncesi teslim

## Hazır olan artefaktlar

- 12 nihai modelin eğitim ve validation sonuçları [nihai eğitim raporunda](k3_final_training_results.md) yer alır. Model ağırlıkları, validation tahminleri, checkpoint metadata'sı, run kaydı, konfigürasyon, eğitim geçmişi ve özet CSV/JSON dosyaları yerel `k3-final-training-12-runs.zip` paketindedir.
- [Checkpoint aday kaydı](k3_test_freeze_candidate.json) her nihai modelin run ID'sini, görevini, çözünürlüğünü, seed'ini, seçim metriğini, checkpoint ve validation dosyası hash'lerini içerir.
- K1 görev manifestleri `k1-candidate-v1` sürümünde `splits/ripeness.csv` ve `splits/quality.csv` olarak doğrulanmıştır. K4 görüntüleri aynı K1 release'inden alır; sample ID ve gerçek etiket eşlemesi bu manifestlerden yapılır.
- Validation referans seçiminde olgunluk için seed 123 (run `a0183829a89346efbfb2397bd1d3e2dd`), kalite için seed 42 (run `f1c41bb932f94329b443ec15294c178a`) belirlenmiştir.

## K4 model yükleme örneği

K3 dalındaki `src/models/efficientnet.py` içindeki güvenli yükleyici kullanılır. İlgili run dizini açılmış ZIP içindeki görev/model/run_id yoludur.

```python
from pathlib import Path
from PIL import Image
from src.models.efficientnet import load_checkpoint, make_preprocessing
import torch

run_dir = Path("/path/to/results/quality/efficientnet_b0/f1c41bb932f94329b443ec15294c178a")
model, metadata = load_checkpoint(run_dir)
preprocess = make_preprocessing(metadata["preprocessing_config"])

with Image.open("/path/to/verified/validation-image.jpg") as image:
    tensor = torch.from_numpy(preprocess(image.convert("RGB"))).unsqueeze(0)
with torch.inference_mode():
    logits = model(tensor)
    probabilities = logits.softmax(dim=1)

print(metadata["class_mapping"], probabilities)
```

Preprocessing, checkpoint metadata'sındaki boyutu, letterbox rengini ve ImageNet normalizasyonunu kullanır. Grad-CAM uygulanırken K4, onaylı protokolün hedef katmanını kullanmalı ve gradyan hesaplamasını etkin bırakmalıdır.

## Test değerlendirme durumu

[Deney protokolünün](../experiment_protocol.md) test öncesi dondurma gereksinimi kapsamında [K4 XAI protokolü](k3_k4_test_protocol_proposal.md) ekip adına onaylandı. 12 modelin hash'leri testten önce [nihai dondurma kaydında](k3_test_freeze.json) sabitlendi. [Nihai test ve K4 teslim raporu](k3_final_test_and_k4_handoff.md) tamamlanmış test tahminleri, metrikler ve güncel teslim paketini belgeler. Bu belgedeki test öncesi paket geçmiş teslim kaydıdır.
