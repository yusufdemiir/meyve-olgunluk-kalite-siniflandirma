# P24 temel altyapı doğrulaması

## Windows CPU

Python 3.12 ortamında repository kökünden proje sanal ortamını oluşturun. Aşağıdaki PyTorch çifti Phase 04 CPU doğrulaması için seçilmiştir. Colab GPU ortamının sürümleri ayrıca değerlendirilecektir. [PyTorch kurulum rehberi](https://pytorch.org/get-started/locally/)

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -I -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
& .\.venv\Scripts\python.exe -I -m pip install -r requirements-dev.txt
& .\.venv\Scripts\python.exe -I -m pip check
& .\.venv\Scripts\python.exe -B -m pytest -q -rs -p no:cacheprovider
& .\.venv\Scripts\python.exe -I -m ruff check .
```

Pytest varsayılan geçici dizine erişemezse yeni ve boş bir dizini `--basetemp` ile verin. Pytest bu seçenekle belirtilen mevcut dizini temizleyebildiği için kişisel dosyalar içeren bir yol kullanmayın.

### OpenCV paket seçimi

Ortak requirements dosyasındaki tek OpenCV sağlayıcısı `opencv-python-headless`. Albumentations aynı sağlayıcıya bağımlıdır. Daha önce iki OpenCV paketi birden kurulduysa paylaşılan `cv2` dosyalarını geri yüklemek için proje ortamında headless wheel'i yeniden kurun. [OpenCV paket kurulum kılavuzu](https://pypi.org/project/opencv-python/#installation-and-usage)

## Snapshot ve Colab

K3 gerçek Colab/CUDA ortamında T4 GPU ile [ilk kalite pilotunu](reports/k3_first_quality_pilot.md) doğruladı. Her geliştirici kendi görevine özgü bağımlılıkları kullanacağı ortamda doğrular. Aşağıdaki snapshot prosedürü ortak altyapı notebook'unu ayrıca doğrulamak için kullanılabilir.

1. Repository kökünden `& .\.venv\Scripts\python.exe -I scripts/create_foundation_snapshot.py` çalıştırın. Varsayılan hedef `.phase04/P24_04_Foundation_Snapshot.zip`. Yeni snapshot için `--output` ile kullanılmamış bir hedef seçilebilir.
2. ZIP ile birlikte dosya başına SHA-256 içeren `.files.json` ve ZIP özeti içeren `.sha256` çıkar. Snapshot, Git'in takip ettiği ve ignore edilmeyen çalışma ağacı dosyalarından Phase 04 için seçilmiş bir izin listesi kullanır. Gerekli untracked kaynak ve testler buna dahildir. `git_head` başlangıç commit'ini belirtir. ZIP envanteri çalışma ağacının gerçek baytlarını tanımlar.
3. [Colab notebook'unu](../notebooks/P24_04_Foundation_Validation.ipynb) Colab'da açın. Windows'ta alınan ZIP özetini ayar hücresine yapıştırın. Snapshot ZIP'i yükleyin. GPU adımlarını da doğrulamak için GPU runtime seçin.
4. Hücreleri sırayla çalıştırın. Notebook mevcut Colab paket sürümlerini constraints ile koruyarak eksikleri kurmayı dener. K3 ortamda tek OpenCV sağlayıcısı olarak `opencv-python-headless` bulunduğunu doğrular. PyTorch/Torchvision çifti eksikse uygun Colab runtime'ına geçin. Manifest fixture'ının hash'i Windows'ta oluşturulan snapshot envanteriyle karşılaştırılır. İki görevli sentetik entegrasyon ayrı çalıştırılır.
5. Son hücrede `P24_04_Colab_Validation_Report.zip` indirilir. ZIP, JSON ve TXT raporlarını ve pytest sonuç dosyasını içerir.
6. Drive kontrolü isteğe bağlıdır. Yetkili Google hesabınızla notebook'taki read-only yönergeyi izleyin. P24 köküne ait yerel mount yolunu girin. Notebook yalnız dizinin ve beklenen iki ham arşiv adının varlığını kontrol eder. Kullanıcının Drive yetkisi kendi oturumunda doğrulanır.

## K2 bağımlılık seçenekleri

- **CLIP ViT-B/32.** Paketlenmiş `transformers` ile `openai/clip-vit-base-patch32` K2 için önerilen pilot seçenektir. Kullanılacak revision, ağırlık kimliği ve preprocessing doğrulandıktan sonra deney kaydında sabitlenir. OpenAI'nin referans `CLIP` paketi doğrudan Git kaynağından kurulabilir ve `ftfy` ile `regex` kullanır. Bu yol seçilirse hareket eden branch yerine doğrulanmış commit sabitlenir. [Transformers CLIP belgesi](https://huggingface.co/docs/transformers/en/model_doc/clip) · [OpenAI CLIP kurulum belgesi](https://github.com/openai/CLIP)
- **LBP.** Dairesel LBP için `scikit-image` içindeki `local_binary_pattern` önerilir. Mevcut NumPy/OpenCV ile elle hesaplama ek bağımlılık gerektirmez ve interpolasyon, sınır davranışı ile histogram indekslerinin ayrı doğrulanmasını gerektirir. Hesap parametreleri K2 tarafından deney protokolüne kaydedilir. [scikit-image LBP API](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern)

Bu K2 seçenekleri pilot önerileridir. Nihai Windows CPU ve Colab GPU lock/constraints değerleri iki ortam doğrulandıktan sonra belirlenir.
