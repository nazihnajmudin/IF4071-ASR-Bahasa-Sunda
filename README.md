# IF4071-ASR-Bahasa-Sunda

ASR bahasa Sunda dengan audio-language model Qwen2-Audio-7B-Instruct dan QLoRA. Tugas Besar Fase 2 IF4071 Pemrosesan Ucapan.

## Hasil

WER dan CER (%) pada data uji (4 penutur, 659 ujaran). Konfigurasi terbaik dipilih dari data validasi.

| Kode | Konfigurasi | Decoding | WER | CER |
| --- | --- | --- | --- | --- |
| R01 | zero-shot, tanpa adapter | greedy | 84,55 | 43,06 |
| R02 | baseline QLoRA | greedy | 60,84 | 22,84 |
| R02 | baseline QLoRA | beam 3 | 56,11 | 20,15 |
| R07 | QLoRA pada LLM + encoder audio | greedy | **54,47** | **18,85** |

- Hasil lengkap, uji signifikansi, dan analisis kesalahan: [output/eval/README.md](output/eval/README.md)
- Laporan: [docs/report/paper.tex](docs/report/paper.tex)

## Kontribusi Anggota

| No. | NIM | Nama | Pembagian Kerja | File |
| --- | --- | --- | --- | --- |
| 1 | 18223115 | Bagas Noor Fadhilah | **Data dan Preprocessing**: path dan IO bersama, clone, format dua korpus ke manifest seragam (pemotongan segmen Korpus B), EDA (termasuk MFCC), normalisasi teks, filter quality, varian audio, split speaker-independent, RESTART dan CLEAR, unggah `data/processed/` ke Kaggle Dataset | `src/sunda_asr/common/paths.py`<br>`src/sunda_asr/common/io.py`<br>`src/sunda_asr/prepare/download.py`<br>`src/sunda_asr/prepare/formatting.py`<br>`src/sunda_asr/prepare/eda.py`<br>`src/sunda_asr/prepare/cleaning.py`<br>`src/sunda_asr/prepare/variants.py`<br>`src/sunda_asr/prepare/splitting.py`<br>`src/sunda_asr/prepare/stages.py`<br>`src/notebooks/prepare.ipynb` |
| 2 | 13523131 | Ahmad Wafi Idzharulhaqq | **Model**: muat model + adapter, dataset, prompt, collator, training LoRA, inferensi, uji kecil di lokal | `src/sunda_asr/modeling/loader.py`<br>`src/sunda_asr/modeling/dataset.py`<br>`src/sunda_asr/modeling/prompt.py`<br>`src/sunda_asr/modeling/collator.py`<br>`src/sunda_asr/modeling/trainer.py`<br>`src/sunda_asr/modeling/inference.py` |
| 3 | 18223140 | Raihan Muhammad Daffa | **Eksperimen**: daftar run, satu run end-to-end, generate notebook run, setup Kaggle (Secrets, resume), pembagian dan pemantauan run di 5 akun, unduh zip ke `output/inbox/` | `configs/runs.yaml`<br>`src/sunda_asr/experiment/runs.py`<br>`src/sunda_asr/experiment/run.py`<br>`src/notebooks/make_notebooks.py`<br>`src/notebooks/run/` |
| 4 | 13523164 | Muhammad Rizain Firdaus | **Evaluasi**: collect, WER/CER, uji statistik, contoh prediksi, analisis kesalahan | `src/sunda_asr/evaluation/collect.py`<br>`src/sunda_asr/evaluation/metrics.py`<br>`src/sunda_asr/evaluation/stats.py`<br>`src/sunda_asr/evaluation/report.py`<br>`src/notebooks/eval.ipynb` |
| 5 | 13523144 | Muhammad Nazih Najmudin | **Perencanaan, Koordinasi, Demo, dan Laporan**: perencanaan struktur repo dan alur kerja, koordinasi tim, demo Gradio dengan pilihan run, integrasi laporan, presentasi | `docs/plan.md`<br>`src/demo/app.py`<br>`src/demo/engine.py`<br>`src/demo/adapters.py`<br>`src/notebooks/demo.ipynb`<br>`docs/report/paper.tex`<br>`docs/report/paper.bib` |

## Model

| Komponen | Keterangan |
| --- | --- |
| Model dasar | [Qwen/Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct), revisi `main` |
| Kuantisasi | 4-bit NF4, double quantization, compute fp16 |
| LoRA | r 16, alpha 32, dropout 0,05, modul `q k v o gate up down` di LLM. R07 menambah `q k v` di encoder audio |
| Pelatihan | lr 4e-5, 3 epoch, batch efektif 16, warmup 30, checkpoint terbaik dari loss validasi |
| Adapter tiap run | [Google Drive](https://drive.google.com/drive/folders/1gl8UgVtYAkzQdn1ERmPaEqXwpsNWXSLb), satu zip per run berisi `best/` |
| Zero-shot | model dasar tanpa adapter, instruksi prompt sama |

Variasi eksperimen di [configs/runs.yaml](configs/runs.yaml), satu faktor diubah terhadap R02:

| Kode | Perubahan |
| --- | --- |
| R01 | zero-shot |
| R02 | baseline |
| R03 | audio VAD + normalisasi RMS -20 dBFS |
| R04 | learning rate 2e-5 |
| R05 | r 8, alpha 16 |
| R06 | 4 epoch |
| R07 | LoRA pada LLM + encoder audio |

## Dataset

| Korpus | Repo | Penutur | Ujaran | Gaya |
| --- | --- | --- | --- | --- |
| A | [BagasNoor/IF_4071_Repository_Corpus_Sunda](https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda) | 10 (5 L, 5 P) | 1.892 | spontan dan baca naskah |
| B | [rafenmaxxx/Korpus_Bahasa_Sunda](https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda) | 10 (5 L, 5 P) | 1.378 | spontan |

Jumlah ujaran dihitung setelah pembersihan (3.298 -> 3.270, membuang label Reject dan durasi di luar 0,5 sampai 30 detik).

| File | Isi |
| --- | --- |
| [data/processed/manifest.csv](data/processed/manifest.csv) | transkrip ternormalisasi + metadata: `utt_id, corpus, speaker, gender, topic, duration, quality, note, text, audio_path, raw_text` |
| [data/processed/rms_vad_manifest.csv](data/processed/rms_vad_manifest.csv) | manifest varian VAD + RMS |
| [data/processed/splits.csv](data/processed/splits.csv) | `utt_id -> train/val/test` |
| `data/processed/audio/<varian>/` | wav 16 kHz mono PCM 16-bit, varian `base` dan `vad_rms` |

Pembagian data speaker-independent, distratifikasi per korpus x jenis kelamin. Tiap strata (5 penutur): 3 latih, 1 validasi, 1 uji.

| Partisi | Penutur | Ujaran | Durasi (jam) |
| --- | --- | --- | --- |
| train | 12 | 1.976 | 2,22 |
| val | 4 | 635 | 0,83 |
| test | 4 | 659 | 0,69 |

Keterbatasan: satu split tetap (tanpa k-fold karena biaya komputasi), hanya 4 penutur uji.

## Struktur Repo

```
.
├── configs/
│   ├── prepare.yaml          cleaning, splitting, varian audio
│   └── runs.yaml             daftar run R01-R07 + akun Kaggle
├── data/
│   └── processed/            manifest, splits, audio siap latih
├── docs/
│   ├── plan.md               rencana dan pembagian kerja
│   └── report/               laporan LaTeX IEEE
├── output/
│   ├── eda/                  ringkasan EDA dan cleaning
│   ├── inbox/                zip hasil run dari Kaggle
│   ├── runs/<run_id>/        config, history, predictions per run
│   └── eval/                 tabel, figur, ringkasan evaluasi
└── src/
    ├── sunda_asr/
    │   ├── common/           path, IO
    │   ├── prepare/          clone, format, EDA, cleaning, varian, split
    │   ├── modeling/         loader QLoRA, dataset, prompt, collator, trainer, inferensi
    │   ├── experiment/       registry run, satu run end-to-end
    │   └── evaluation/       collect, WER/CER, uji statistik, analisis kesalahan
    ├── notebooks/
    │   ├── prepare.ipynb
    │   ├── run/<akun>/<run_id>.ipynb
    │   ├── eval.ipynb
    │   ├── demo.ipynb        launcher demo di Kaggle
    │   └── make_notebooks.py
    └── demo/
        ├── app.py            UI Gradio
        ├── engine.py         model dasar + ganti adapter
        └── adapters.py       unduh dan ekstrak adapter
```

## Instalasi

Python 3.12 dan [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Menjalankan Pipeline

| Tahap | Dijalankan di | Perintah / file | Input -> Output |
| --- | --- | --- | --- |
| Prepare | lokal | `src/notebooks/prepare.ipynb` | repo korpus -> `data/processed/` |
| Generate notebook run | lokal | `uv run python src/notebooks/make_notebooks.py` | `configs/runs.yaml` -> `src/notebooks/run/<akun>/` |
| Run (train + predict) | Kaggle T4 | `src/notebooks/run/<akun>/<run_id>.ipynb` | `data/processed/` -> `<run_id>.zip` |
| Eval | lokal | `src/notebooks/eval.ipynb` | `output/inbox/*.zip` -> `output/runs/`, `output/eval/` |
| Laporan | lokal | `cd docs/report && latexmk paper` | `output/eval/` -> `paper.pdf` |

Catatan:

- `data/processed/` sudah ada di repo, jadi Prepare bisa dilewati. Clone Korpus A butuh `GITHUB_TOKEN` di `.env`.
- Notebook run: aktifkan GPU T4, Internet On, Kaggle Secret `GITHUB_TOKEN` (wajib) dan `HF_TOKEN` (opsional), lalu Save Version. Cek variabel `GITHUB_BRANCH` di sel pertama.
- Satu run tanpa notebook: `cd src && uv run python -m sunda_asr.experiment.run --run_id r02_qlora_base --zip`. Tambah `--dry_run` untuk uji alur tanpa model.
- Hasil run diunduh ke `output/inbox/`, lalu Eval mengekstrak dan menilai tanpa inferensi ulang.

## Demo

Demo memuat model dasar sekali, lalu berganti adapter per run tanpa memuat ulang model.

| Tab | Fungsi |
| --- | --- |
| Transkripsi | audio (upload atau mikrofon) -> teks, pilih run dan decoding, WER/CER jika referensi diisi |
| Bandingkan run | satu audio ke beberapa run sekaligus |
| Hasil tersimpan | prediksi test tiap run dari `output/runs/`, tanpa GPU |

### Kaggle (live, disarankan)

Model 7B 4-bit butuh GPU sekitar 16 GB.

1. Import [src/notebooks/demo.ipynb](src/notebooks/demo.ipynb) ke Kaggle.
2. Accelerator GPU T4, Internet On, Secret `GITHUB_TOKEN` (wajib) dan `HF_TOKEN` (opsional).
3. Run All dalam mode interaktif (bukan Save Version).
4. Buka link `*.gradio.live` yang tercetak. Jika share Gradio gagal, notebook otomatis membuat link `*.trycloudflare.com`.

Notebook mengunduh adapter dari Drive, memuat model, menjalankan uji paritas dengan prediksi tersimpan (`RUN_TESTS = True`), lalu membuka UI.

### Lokal

```bash
# UI tanpa model, tab Hasil tersimpan tetap berfungsi
uv run python src/demo/app.py --dry_run

# dengan GPU >= 16 GB
uv pip install gdown
uv run python src/demo/adapters.py --drive_folder https://drive.google.com/drive/folders/1gl8UgVtYAkzQdn1ERmPaEqXwpsNWXSLb
uv run python src/demo/app.py --preload --share
```

Buka `http://127.0.0.1:7860`.

## Lisensi

| Bagian | Lisensi / ketentuan |
| --- | --- |
| Kode dan konfigurasi | [MIT](LICENSE) |
| Template laporan `docs/report/` | 0BSD, [docs/report/LICENSE](docs/report/LICENSE), dari [latextemplates/ieee-enhanced](https://github.com/latextemplates/ieee-enhanced) |
| Data turunan Korpus A | ketentuan [repo korpus](https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda): hanya untuk penelitian dan pendidikan non-komersial, dengan persetujuan tertulis setiap penutur |
| Data turunan Korpus B | ketentuan [repo korpus](https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda): persetujuan penutur mengizinkan transkripsi, anotasi, dan unggah ke repositori publik untuk penilaian tugas IF4071 dan evaluasi akademik |

- Kedua repo korpus tidak memiliki file lisensi. Ketentuan di atas diambil dari README Korpus A dan formulir persetujuan penutur Korpus B.
- Audio, transkrip, dan metadata di `data/processed/` adalah turunan kedua korpus, sehingga tidak tercakup lisensi MIT dan tetap mengikuti ketentuan korpus asalnya.
