# Original R-CNN pada Dataset BDD100K

Implementasi *multi-stage* **Original R-CNN (Girshick et al., 2014)** untuk deteksi objek jalan raya (**`car`** dan **`pedestrian`**) pada subset dataset **BDD100K** (`10k`), lengkap dengan eksperimen ablasi jumlah proposal (`500` vs `1000`), *bounding box regression*, serta *fine-tuning* AlexNet.

> **Mata Kuliah:** Visi Komputer — Kelompok Besar 2 / Kelompok Kecil 5

---

## Arsitektur Pipeline

1. **Stage 1 — Region Proposal:** Selective Search (`cv2.ximgproc`, mode `fast`) untuk menghasilkan kandidat kotak (`500` atau `1000` proposal/gambar).
2. **Stage 2a — Ekstraksi Fitur CNN:** Crop & warp setiap proposal ke `227×227` lalu ekstrak fitur `fc7` (4096-d) dan `pool5` (9216-d) menggunakan **AlexNet** (*frozen* ImageNet vs *fine-tuned* BDD100K).
3. **Stage 2b — Klasifikasi:** **Linear SVM (*one-vs-rest*)** per kelas dengan *Hard Negative Mining* (2 putaran).
4. **Stage 2c — Lokalisasi:** **Bounding Box Regression (Ridge)** menggunakan fitur `pool5` (IoU > `0.6`).
5. **Post-processing & Evaluasi:** Non-Maximum Suppression (**NMS**, IoU = `0.3`) dan evaluasi **AP@0.5 / mAP@0.5** (gaya VOC2010+) pada split `test`.

---

## Ringkasan Hasil Eksperimen (Split `test`, varian `reg`)

| Eksperimen | Proposal/Gambar | Backbone AlexNet | `car` AP@0.5 | `pedestrian` AP@0.5 | **mAP@0.5** | Kecepatan |
|---|---:|---|---:|---:|---:|---:|
| `main` | 500 | Frozen (ImageNet) | 17.65% | 1.40% | 9.53% | **1.09 FPS** |
| `main_ft` | 500 | Fine-tuned (6 epoch) | 19.04% | 3.48% | 11.26% | 0.86 FPS |
| `large` | 1000 | Frozen (ImageNet) | 21.46% | 3.05% | 12.25% | 0.79 FPS |
| **`large_ft`** | **1000** | **Fine-tuned (6 epoch)** | **23.77%** | **6.56%** | **15.17%** | 0.94 FPS |

### Temuan Utama
- **Bounding Box Regression** secara konsisten meningkatkan mAP@0.5 (pada `main`: `7.65%` → `9.53%`; pada `large_ft`: `13.09%` → `15.17%`).
- **Fine-tuning AlexNet** meningkatkan ketajaman fitur dan *precision* secara signifikan (khususnya `pedestrian` AP@0.5 naik >2× lipat).
- **Penambahan Proposal (`500` → `1000`)** meningkatkan *proposal recall* pada `test` (`33.46%` → `41.26%`), terutama membantu mendeteksi objek kecil (`pedestrian`).
- **Bottleneck:** Selective Search di CPU mendominasi waktu inferensi (~58–77% dari total waktu per gambar) dan memiliki *recall* terbatas pada objek berukuran kecil/jauh.

---

## Struktur Repositori

- `RCNN_BDD100K_main (3).ipynb` — Notebook utama seluruh eksperimen (`data`, `ss`, `ft`, `feat`, `svm`, `bbox`, `eval`, `demo`).
- `Laporan_RCNN_BDD100K.docx` — Laporan lengkap hasil analisis dan kesimpulan.
- `work/rcnn_bdd100k/` — Hasil evaluasi (`.csv`), visualisasi deteksi (`.png`), dan model SVM/Regresi (`.npz`) untuk tiap mode (`main`, `main_ft`, `large`, `large_ft`).

---

## Kebutuhan Environment

- Python 3.9+
- `torch`, `torchvision` (disarankan dengan CUDA GPU)
- `opencv-contrib-python-headless` (wajib versi *contrib* untuk `cv2.ximgproc`)
- `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `tqdm`

---

## Referensi

- Girshick et al. (2014). *Rich feature hierarchies for accurate object detection and semantic segmentation*. CVPR.
- Uijlings et al. (2013). *Selective search for object recognition*. IJCV.
- Yu et al. (2020). *BDD100K: A diverse driving dataset for heterogeneous multitask learning*. CVPR.
