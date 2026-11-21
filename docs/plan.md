# Plan Tugas Besar Fase 2: ASR Bahasa Sunda

Teknik pemodelan: Qwen-Audio / Audio-Language Model (ALM).
Metrik utama: WER dan CER.

## Korpus

| | Korpus kelompok | Korpus pair |
| --- | --- | --- |
| Repo | [BagasNoor/IF_4071_Repository_Corpus_Sunda](https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda) (private) | [rafenmaxxx/Korpus_Bahasa_Sunda](https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda) |
| Penutur | 10 (5 M, 5 F) | 10 (5 M, 5 F) |
| Audio | 1908 wav, sudah per ujaran | 150 wav panjang, 1390 segmen bertimestamp |
| Transkrip | `File,Annotation`, lowercase, tanpa tanda baca, tanpa é | `File,Speaker,Start,End,Topic,Transcription,Special_Event`, kapital, tanda baca, ada é |
| Topik | Rutinitas, Memories, Concerns | Hobby, Food, Travel |
| Quality | Good, Acceptable, Reject | Good, Acceptable, Reject |

Catatan:

- ID penutur sama-sama S01-S10, jadi diberi prefiks korpus.
- Total sekitar 3300 ujaran dari 20 penutur.
- Ejaan dan format teks berbeda, perlu dinormalisasi supaya seragam.

## Cara Kerja Qwen-Audio

```
wav 16 kHz -> processor (log-Mel 128) -> audio encoder -> token audio
token audio + prompt instruksi -> LLM Qwen -> teks transkripsi
```

- Input fine-tuning: audio + teks label. log-Mel dihitung otomatis oleh processor saat batch dibentuk.
- Fine-tuning pakai LoRA atau QLoRA. Bobot model dasar dibekukan, yang dilatih dan disimpan hanya adapter kecil.
- Inferensi: `generate` token demi token. Zero-shot = tanpa adapter.
- MFCC tidak masuk ke model, karena encoder dilatih dengan log-Mel 128. MFCC dipakai di EDA untuk mengenali karakteristik data.
- Variasi pemrosesan dibuat lewat varian audio (misalnya normalisasi, trim hening), bukan lewat variasi fitur.

## Alur Kerja

| Tahap | Notebook | Input | Output |
| --- | --- | --- | --- |
| Clone | prepare | GitHub | `data/raw/<korpus>/` |
| Format | prepare | `data/raw/` | `data/formatted/` |
| EDA | prepare | `data/formatted/` | `output/eda/` |
| Process | prepare | `data/formatted/` | `data/processed/` |
| Run | run (N notebook, 5 akun Kaggle) | `data/processed/` | `output/runs/<run_id>/` |
| Eval | eval | `output/runs/` | `output/eval/` |
| Demo | `src/demo/app.py` | base model + `best/` per run | transkripsi |
| Laporan | `docs/report/` | `output/eda/`, `output/eval/` | PDF IEEE |

Notebook hanya memanggil fungsi dan class dari `src/sunda_asr/`.

## Struktur Repo

```
configs/
  runs.yaml                         daftar run + akun Kaggle
data/
  raw/<korpus>/                     clone apa adanya
  formatted/
    audio/<korpus>/<utt_id>.wav     satu file per ujaran
    manifest.csv
  processed/                        siap latih, diunggah ke Kaggle
    manifest.csv                    teks bersih + metadata, dipakai semua varian
    splits.csv                      speaker -> fold/split
    audio/<variant>/<korpus>/<utt_id>.wav
src/
  sunda_asr/
    common/                         paths, io
    prepare/                        download, formatting, eda, cleaning, variants, splitting, stages
    modeling/                       loader, dataset, prompt, collator, trainer, inference
    experiment/                     runs, run
    evaluation/                     collect, metrics, stats, report
  notebooks/
    prepare.ipynb
    run/<akun>/<run_id>.ipynb       hasil make_notebooks.py
    eval.ipynb
    make_notebooks.py
  demo/
    app.py
docs/
  plan.md
  report/                           template LaTeX IEEE
output/
  eda/
  inbox/                            zip output Kaggle
  runs/<run_id>/
  eval/
```

Pembagian `sunda_asr/`:

| Subpackage | Dipakai oleh | Isi |
| --- | --- | --- |
| `common/` | semua | path repo, data, output, deteksi Kaggle, baca tulis file |
| `prepare/` | prepare.ipynb | clone, format, EDA, cleaning, varian audio, split, RESTART dan CLEAR |
| `modeling/` | run notebook, demo | muat model + adapter, dataset, prompt, collator, training, inferensi |
| `experiment/` | run notebook, make_notebooks | daftar run dan satu run end-to-end |
| `evaluation/` | eval.ipynb | kumpulkan output, WER/CER, uji statistik, tabel dan analisis |

## Prepare

### Manifest

Kolom `manifest.csv` di `formatted/` dan `processed/`:

`utt_id, corpus, speaker, gender, topic, duration, quality, note, text, audio_path`

- `speaker` berprefiks korpus.
- `note` gabungan `Note` (korpus kelompok) dan `Special_Event` (korpus pair).
- Sebuah tahap dianggap selesai jika `manifest.csv` di foldernya ada.

### RESTART

| RESTART | Dipakai ulang | Dibangun ulang | Jika folder tidak ada |
| --- | --- | --- | --- |
| `None` | | clone, format, process | |
| `"raw"` | `data/raw/` | format, process | clone dulu |
| `"format"` | `data/formatted/` | process | bangun dari raw, mundur bila perlu |
| `"process"` | `data/processed/` | | bangun dari formatted, mundur bila perlu |

### CLEAR

- `CLEAR = True`: folder tahap sebelumnya dihapus setelah tahap berikutnya selesai.
- Hasil EDA tersimpan di `output/eda/`, jadi tetap ada walau data dihapus.

### Varian Audio dan Split

- `audio/base/`: hasil cleaning dasar.
- Varian lain diturunkan dari `base`. Config run memilih nama varian.
- Split wajib speaker-independent. Pembagiannya ditulis di `splits.csv`.
- `manifest.csv` dan `splits.csv` masuk git sebagai dokumentasi transkrip, metadata, dan split. Audio tidak.

## Run

Satu notebook per run, langsung menghasilkan output siap eval:

1. Setup: deteksi Kaggle, clone repo, install library, cari `data/processed` di `/kaggle/input/<slug>/`.
2. Resume: output versi sebelumnya disalin dari `/kaggle/input` ke working.
3. Train: dilewati jika `best/` sudah ada atau run bertipe zero-shot.
4. Predict: base + `best/`, generate val dan test. Split yang sudah ada dilewati.
5. Tulis penanda `DONE`.

Isi `output/runs/<run_id>/`:

| File | Isi |
| --- | --- |
| `config.json` | config run |
| `run_info.json` | akun, GPU, versi library, durasi |
| `history.csv` | loss per step atau epoch |
| `best/` | adapter LoRA terbaik (tidak masuk git) |
| `predictions/<split>.csv` | `utt_id, ref, hyp` |
| `DONE` | penanda run lengkap |

Aturan:

- Pemilihan best checkpoint dan perbandingan config memakai val. Test hanya dilaporkan.
- Beberapa setting decoding cukup didaftarkan di config run, diprediksi di notebook yang sama.

## Alur Kaggle

1. Prepare dijalankan di laptop.
2. `data/processed/` diunggah sebagai Kaggle Dataset private, dibagikan ke semua akun anggota.
3. Repo ini private. Tiap akun menyimpan token GitHub di Kaggle Secrets untuk clone.
4. `python src/notebooks/make_notebooks.py` membaca `configs/runs.yaml` dan menulis notebook ke `src/notebooks/run/<akun>/`. Notebook yang sudah ada tidak ditimpa.
5. Notebook dijalankan dengan Save Version (GPU T4).
6. Zip `/kaggle/working/output/runs/<run_id>/` diunduh ke `output/inbox/`.

## Eval

- `collect`: `output/inbox/` -> `output/runs/`.
- Hanya run dengan `DONE` yang dibaca. Tanpa inferensi ulang.
- WER/CER per ujaran dan agregat, uji statistik antar run (prediksi per ujaran memungkinkan uji berpasangan).
- Contoh prediksi dan analisis kesalahan -> `output/eval/`.

## Demo

- Gradio: input audio (upload atau mikrofon) -> transkripsi.
- Dropdown pilih run. Berpindah run = ganti adapter, model dasar tetap.

## Laporan

- Template: [latextemplates/ieee-enhanced](https://github.com/latextemplates/ieee-enhanced) (0BSD), varian listings. Isi contoh template diganti kerangka bab laporan, preamble tetap.
- File utama `docs/report/paper.tex`, referensi di `paper.bib`, gambar di `figures/`.
- Compile dari `docs/report/`: `latexmk paper` (lualatex + bibtex). Bisa di Overleaf (TeX Live 2026) atau lokal.
- TeX Live 2023 lokal butuh paket `texlive-publishers`, `texlive-luatex`, `texlive-science`, `texlive-lang-french`.
- Di TeX Live 2023, `zebra` (catatan todo) diganti teks berwarna dan `lua-widow-control` dimatikan otomatis.
- Bahasa dokumen diatur di `babel` (default English, judul seperti "References" ikut English).

## Catatan Teknis

- Model 7B di Kaggle T4: praktis QLoRA 4-bit dengan compute fp16 (T4 tanpa bf16).
- Kaggle: GPU sekitar 30 jam per minggu per akun, sesi maksimal 12 jam. Waktu predict val + test ikut dihitung.
- Demo model 7B butuh VRAM besar. Laptop 6 GB sangat sempit, alternatifnya Kaggle/Colab dengan share link atau model lebih kecil.
- Batas file GitHub 100 MB. Adapter dan data audio tidak masuk git.

## Keputusan Tim

- Model ALM dan ukurannya.
- Strategi split (fold atau split tetap).
- Normalisasi teks dan filter quality.
- Varian audio yang dipakai.
- Daftar run dan pembagiannya ke akun di `configs/runs.yaml`.
- Uji statistik yang dipakai.

## Pembagian Kerja

| No. | Anggota | Pembagian Kerja | File |
| --- | --- | --- | --- |
| 1 | Anggota A | **Data dan Preprocessing**: path dan IO bersama, clone, format dua korpus ke manifest seragam (pemotongan segmen korpus pair), EDA (termasuk MFCC), normalisasi teks, filter quality, varian audio, split speaker-independent, RESTART dan CLEAR, unggah `data/processed/` ke Kaggle Dataset | `src/sunda_asr/common/paths.py`<br>`src/sunda_asr/common/io.py`<br>`src/sunda_asr/prepare/download.py`<br>`src/sunda_asr/prepare/formatting.py`<br>`src/sunda_asr/prepare/eda.py`<br>`src/sunda_asr/prepare/cleaning.py`<br>`src/sunda_asr/prepare/variants.py`<br>`src/sunda_asr/prepare/splitting.py`<br>`src/sunda_asr/prepare/stages.py`<br>`src/notebooks/prepare.ipynb` |
| 2 | Anggota B | **Model**: muat model + adapter, dataset, prompt, collator, training LoRA, inferensi, uji kecil di lokal | `src/sunda_asr/modeling/loader.py`<br>`src/sunda_asr/modeling/dataset.py`<br>`src/sunda_asr/modeling/prompt.py`<br>`src/sunda_asr/modeling/collator.py`<br>`src/sunda_asr/modeling/trainer.py`<br>`src/sunda_asr/modeling/inference.py` |
| 3 | Anggota C | **Eksperimen**: daftar run, satu run end-to-end, generate notebook run, setup Kaggle (Secrets, resume), pembagian dan pemantauan run di 5 akun, unduh zip ke `output/inbox/` | `configs/runs.yaml`<br>`src/sunda_asr/experiment/runs.py`<br>`src/sunda_asr/experiment/run.py`<br>`src/notebooks/make_notebooks.py`<br>`src/notebooks/run/` |
| 4 | Anggota D | **Evaluasi**: collect, WER/CER, uji statistik, contoh prediksi, analisis kesalahan | `src/sunda_asr/evaluation/collect.py`<br>`src/sunda_asr/evaluation/metrics.py`<br>`src/sunda_asr/evaluation/stats.py`<br>`src/sunda_asr/evaluation/report.py`<br>`src/notebooks/eval.ipynb` |
| 5 | Anggota E | **Demo dan Laporan**: demo Gradio dengan pilihan run, integrasi laporan, presentasi | `src/demo/app.py`<br>`docs/report/paper.tex`<br>`docs/report/paper.bib` |

Catatan:

- Tiap anggota menjalankan notebook run miliknya di akun Kaggle masing-masing.
- Tiap paket menulis bagian laporan yang sesuai, Anggota E menggabungkan.
