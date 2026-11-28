# Hasil Evaluasi ASR Bahasa Sunda

Dihasilkan otomatis oleh `src/notebooks/eval.ipynb`. Jangan diedit manual.

## Ringkasan

- Sistem terbaik (dipilih di val): **r07_qlora_llm_audio/greedy**, WER test **54.47%**, CER test **18.85%**.
- Zero-shot r01_zeroshot/greedy: WER test 84.55%.
- Uji signifikansi: paired bootstrap + Wilcoxon signed-rank, koreksi Holm, alpha 0.05.

## WER dan CER per sistem (%)

| run_id | decoding | type | WER_val | CER_val | WER_test | CER_test | WER_val_lo | WER_val_hi | WER_test_lo | WER_test_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r01_zeroshot | beam3 | zero-shot | 78.9 | 36.35 | 88.2 | 47.1 | 76.32 | 81.48 | 85.13 | 91.26 |
| r01_zeroshot | greedy | zero-shot | 78.49 | 35.15 | 84.55 | 43.06 | 76.56 | 80.4 | 82.61 | 86.54 |
| r02_qlora_base | beam3 | qlora | 39.93 | 14.46 | 56.11 | 20.15 | 37.62 | 42.12 | 54.1 | 58.12 |
| r02_qlora_base | greedy | qlora | 44.89 | 16.84 | 60.84 | 22.84 | 42.52 | 47.09 | 58.85 | 62.95 |
| r03_qlora_rms_vad | greedy | qlora | 43.97 | 16.34 | 60.01 | 21.99 | 41.46 | 46.12 | 57.95 | 61.97 |
| r04_qlora_lr_var | greedy | qlora | 48.2 | 16.99 | 64.14 | 22.84 | 45.89 | 50.41 | 62.24 | 66.01 |
| r05_qlora_rank_var | greedy | qlora | 46.04 | 16.99 | 61.45 | 22.31 | 43.57 | 48.38 | 59.47 | 63.37 |
| r06_qlora_epochs_var | greedy | qlora | 43.24 | 16.23 | 60.86 | 22.36 | 40.94 | 45.39 | 58.87 | 62.85 |
| r07_qlora_llm_audio | greedy | qlora | 38.11 | 13.26 | 54.47 | 18.85 | 35.89 | 40.25 | 52.58 | 56.39 |

## Pengaruh variasi eksperimen (terhadap r02/greedy)

| run_id | faktor | WER_val | CER_val | WER_test | CER_test | dWER_val | dWER_test | dCER_val | dCER_test | trainable_params | best_eval_loss | duration_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r01_zeroshot | pretrained (tanpa fine-tuning) | 78.49 | 35.15 | 84.55 | 43.06 | 33.6 | 23.71 | 18.31 | 20.22 | nan | nan | 66.7 |
| r02_qlora_base | baseline QLoRA (lr 4e-5, r16, 3 epoch, llm) | 44.89 | 16.84 | 60.84 | 22.84 | 0.0 | 0.0 | 0.0 | 0.0 | 39976960.0 | 1.13 | 255.6 |
| r03_qlora_rms_vad | preprocessing audio: RMS norm + VAD | 43.97 | 16.34 | 60.01 | 21.99 | -0.92 | -0.83 | -0.5 | -0.85 | 39976960.0 | 1.09 | 206.9 |
| r04_qlora_lr_var | learning rate 2e-5 | 48.2 | 16.99 | 64.14 | 22.84 | 3.31 | 3.3 | 0.15 | 0.0 | 39976960.0 | 1.23 | 218.6 |
| r05_qlora_rank_var | LoRA rank 8 / alpha 16 | 46.04 | 16.99 | 61.45 | 22.31 | 1.15 | 0.61 | 0.15 | -0.53 | 19988480.0 | 1.18 | 198.1 |
| r06_qlora_epochs_var | 4 epoch | 43.24 | 16.23 | 60.86 | 22.36 | -1.66 | 0.02 | -0.61 | -0.48 | 39976960.0 | 1.12 | 266.2 |
| r07_qlora_llm_audio | LoRA pada LLM + audio encoder | 38.11 | 13.26 | 54.47 | 18.85 | -6.78 | -6.37 | -3.58 | -3.99 | 43909120.0 | 0.97 | 227.6 |

## Uji signifikansi (WER)

| uji | split | A | B | delta | delta_lo | delta_hi | p_bootstrap_holm | p_wilcoxon_holm | significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero-shot vs fine-tuning | val | r01_zeroshot/greedy | r02_qlora_base/greedy | -33.6 | -35.95 | -31.37 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | val | r01_zeroshot/greedy | r03_qlora_rms_vad/greedy | -34.52 | -36.85 | -32.34 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | val | r01_zeroshot/greedy | r04_qlora_lr_var/greedy | -30.29 | -32.54 | -28.18 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | val | r01_zeroshot/greedy | r05_qlora_rank_var/greedy | -32.45 | -34.92 | -30.13 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | val | r01_zeroshot/greedy | r06_qlora_epochs_var/greedy | -35.26 | -37.67 | -32.91 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | val | r01_zeroshot/greedy | r07_qlora_llm_audio/greedy | -40.38 | -42.66 | -38.15 | 0.0 | 0.0 | True |
| variasi vs r02 | val | r02_qlora_base/greedy | r03_qlora_rms_vad/greedy | -0.92 | -1.94 | 0.05 | 0.1 | 0.14 | False |
| variasi vs r02 | val | r02_qlora_base/greedy | r04_qlora_lr_var/greedy | 3.31 | 2.19 | 4.43 | 0.0 | 0.0 | True |
| variasi vs r02 | val | r02_qlora_base/greedy | r05_qlora_rank_var/greedy | 1.15 | 0.02 | 2.42 | 0.1 | 0.14 | False |
| variasi vs r02 | val | r02_qlora_base/greedy | r06_qlora_epochs_var/greedy | -1.66 | -2.47 | -0.88 | 0.0 | 0.0 | True |
| variasi vs r02 | val | r02_qlora_base/greedy | r07_qlora_llm_audio/greedy | -6.78 | -8.21 | -5.43 | 0.0 | 0.0 | True |
| greedy vs beam3 | val | r01_zeroshot/greedy | r01_zeroshot/beam3 | 0.4 | -1.22 | 2.43 | 0.67 | 0.08 | False |
| greedy vs beam3 | val | r02_qlora_base/greedy | r02_qlora_base/beam3 | -4.97 | -5.94 | -4.1 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | test | r01_zeroshot/greedy | r02_qlora_base/greedy | -23.71 | -25.91 | -21.52 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | test | r01_zeroshot/greedy | r03_qlora_rms_vad/greedy | -24.54 | -26.83 | -22.33 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | test | r01_zeroshot/greedy | r04_qlora_lr_var/greedy | -20.41 | -22.56 | -18.32 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | test | r01_zeroshot/greedy | r05_qlora_rank_var/greedy | -23.1 | -25.29 | -21.01 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | test | r01_zeroshot/greedy | r06_qlora_epochs_var/greedy | -23.7 | -26.05 | -21.58 | 0.0 | 0.0 | True |
| zero-shot vs fine-tuning | test | r01_zeroshot/greedy | r07_qlora_llm_audio/greedy | -30.08 | -32.37 | -27.79 | 0.0 | 0.0 | True |
| variasi vs r02 | test | r02_qlora_base/greedy | r03_qlora_rms_vad/greedy | -0.83 | -1.84 | 0.13 | 0.25 | 0.56 | False |
| variasi vs r02 | test | r02_qlora_base/greedy | r04_qlora_lr_var/greedy | 3.3 | 2.1 | 4.55 | 0.0 | 0.0 | True |
| variasi vs r02 | test | r02_qlora_base/greedy | r05_qlora_rank_var/greedy | 0.61 | -0.41 | 1.63 | 0.51 | 0.56 | False |
| variasi vs r02 | test | r02_qlora_base/greedy | r06_qlora_epochs_var/greedy | 0.02 | -0.86 | 0.96 | 1.0 | 0.85 | False |
| variasi vs r02 | test | r02_qlora_base/greedy | r07_qlora_llm_audio/greedy | -6.37 | -7.76 | -4.97 | 0.0 | 0.0 | True |
| greedy vs beam3 | test | r01_zeroshot/greedy | r01_zeroshot/beam3 | 3.65 | 0.98 | 6.37 | 0.0 | 0.53 | False |
| greedy vs beam3 | test | r02_qlora_base/greedy | r02_qlora_base/beam3 | -4.73 | -5.68 | -3.74 | 0.0 | 0.0 | True |

## CI test: resampling ujaran vs penutur

| sistem | resampling | WER | CI_lo | CI_hi |
| --- | --- | --- | --- | --- |
| r01_zeroshot/greedy | ujaran | 84.55 | 82.61 | 86.54 |
| r01_zeroshot/greedy | speaker | 84.55 | 79.22 | 90.37 |
| r02_qlora_base/greedy | ujaran | 60.84 | 58.85 | 62.95 |
| r02_qlora_base/greedy | speaker | 60.84 | 50.57 | 69.12 |
| r07_qlora_llm_audio/greedy | ujaran | 54.47 | 52.58 | 56.39 |
| r07_qlora_llm_audio/greedy | speaker | 54.47 | 43.78 | 63.6 |

## WER test per korpus

| corpus | r01_zeroshot/greedy | r02_qlora_base/greedy | r03_qlora_rms_vad/greedy | r04_qlora_lr_var/greedy | r05_qlora_rank_var/greedy | r06_qlora_epochs_var/greedy | r07_qlora_llm_audio/greedy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kelompok | 79.22 | 50.57 | 50.93 | 54.89 | 51.58 | 50.28 | 43.78 |
| pair | 88.85 | 69.12 | 67.33 | 71.6 | 69.42 | 69.38 | 63.09 |

## WER val+test per kondisi rekaman

| note_category | r01_zeroshot/greedy | r02_qlora_base/greedy | r03_qlora_rms_vad/greedy | r04_qlora_lr_var/greedy | r05_qlora_rank_var/greedy | r06_qlora_epochs_var/greedy | r07_qlora_llm_audio/greedy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| audio terpotong | 81.54 | 65.64 | 63.59 | 65.64 | 65.13 | 65.13 | 54.36 |
| bersih (tanpa catatan) | 81.45 | 52.48 | 51.55 | 55.83 | 53.42 | 51.6 | 45.93 |
| gangguan mikrofon | 79.22 | 48.7 | 50.65 | 56.49 | 51.3 | 51.95 | 42.21 |
| lainnya | 80.0 | 60.0 | 70.0 | 60.0 | 60.0 | 50.0 | 70.0 |
| pelafalan tidak jelas | 91.38 | 65.52 | 68.97 | 60.34 | 56.9 | 62.07 | 65.52 |

## Error kata per frekuensi di train

| freq_bucket | baseline FT | terbaik | zero-shot |
| --- | --- | --- | --- |
| 0 (OOV) | 84.53 | 81.96 | 86.04 |
| 1-2 | 68.71 | 62.38 | 78.69 |
| 3-9 | 58.35 | 50.57 | 75.51 |
| 10-49 | 45.21 | 39.22 | 81.43 |
| >=50 | 30.25 | 25.0 | 75.56 |

## Bahasa lisan vs tulisan

| run_id | decoding | split | wrong_utts | seg_only_utts | seg_only_%_of_wrong | CER_nospace | substitutions | near_miss | near_miss_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r01_zeroshot | greedy | test | 658 | 1 | 0.15 | 43.11 | 3363 | 442 | 13.14 |
| r02_qlora_base | greedy | test | 638 | 4 | 0.63 | 22.17 | 2682 | 505 | 18.83 |
| r07_qlora_llm_audio | greedy | test | 625 | 5 | 0.8 | 18.35 | 2385 | 530 | 22.22 |

## Varian ejaan referensi (diagnostik)

| run_id | decoding | split | WER_unified | CER_unified | WER_original | CER_original |
| --- | --- | --- | --- | --- | --- | --- |
| r01_zeroshot | greedy | test | 84.08 | 43.06 | 84.55 | 43.06 |
| r02_qlora_base | greedy | test | 58.94 | 22.54 | 60.84 | 22.84 |
| r07_qlora_llm_audio | greedy | test | 52.36 | 18.53 | 54.47 | 18.85 |

## Halusinasi (test)

| run_id | decoding | split | non_latin | empty | too_long | repetition | n_utt | insertion_share_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r01_zeroshot | beam3 | test | 5 | 1 | 11 | 9 | 659 | 12.38 |
| r01_zeroshot | greedy | test | 20 | 0 | 2 | 3 | 659 | 5.83 |
| r02_qlora_base | beam3 | test | 2 | 0 | 1 | 1 | 659 | 9.84 |
| r02_qlora_base | greedy | test | 2 | 0 | 1 | 1 | 659 | 10.38 |
| r03_qlora_rms_vad | greedy | test | 2 | 0 | 0 | 0 | 659 | 10.29 |
| r04_qlora_lr_var | greedy | test | 1 | 0 | 0 | 0 | 659 | 9.68 |
| r05_qlora_rank_var | greedy | test | 5 | 0 | 0 | 0 | 659 | 9.28 |
| r06_qlora_epochs_var | greedy | test | 2 | 0 | 0 | 0 | 659 | 10.56 |
| r07_qlora_llm_audio | greedy | test | 0 | 0 | 0 | 0 | 659 | 9.58 |

## Kata paling sering salah (sistem terbaik, test)

| ref_word | count | errors | sub | del | error_rate | most_common_hyp |
| --- | --- | --- | --- | --- | --- | --- |
| orang | 73 | 68 | 64 | 4 | 93.15 | urang |
| jeng | 46 | 44 | 43 | 1 | 95.65 | jeung |
| ka | 67 | 36 | 33 | 3 | 53.73 | khas |
| di | 90 | 29 | 23 | 6 | 32.22 | dikopina |
| anu | 142 | 24 | 19 | 5 | 16.9 | nu |
| allah | 20 | 20 | 18 | 2 | 100.0 | oge |
| ku | 36 | 19 | 16 | 3 | 52.78 | anu |
| teu | 44 | 19 | 18 | 1 | 43.18 | ti |
| na | 21 | 17 | 7 | 10 | 80.95 | neangan |
| teh | 64 | 17 | 13 | 4 | 26.56 | teu |
| keur | 18 | 14 | 14 | 0 | 77.78 | geus |
| bae | 14 | 13 | 13 | 0 | 92.86 | baheula |
| pisan | 45 | 13 | 12 | 1 | 28.89 | hiji |
| resep | 24 | 12 | 10 | 2 | 50.0 | geus |
| jeung | 27 | 12 | 9 | 3 | 44.44 | ceung |

## Contoh prediksi (sistem terbaik, test)

| kategori | Ujaran | Transkripsi Referensi | Prediksi Model | WER | CER |
| --- | --- | --- | --- | --- | --- |
| benar | pair_S03_0114 | jadi ya mun dipikir pikir deui | jadi ya mun dipikir pikir deui | 0.0 | 0.0 |
| benar | kel_S02_0118 | abdi lahirna di jakarta | abdi lahirna di jakarta | 0.0 | 0.0 |
| benar | kel_S09_0042 | tapi raosna bagja pisan | tapi raosna bagja pisan | 0.0 | 0.0 |
| sebagian salah | kel_S09_0007 | tapi ari geus kadenge sora adzan ti masjid caket bumi abdi teu tiasa sare deui | tapi ari geus kadenge soraya azan ti masjid caket bumi abdi teh ti asah sare deui | 33.3 | 7.7 |
| sebagian salah | kel_S02_0064 | sareng sharing pangalaman | sareng sareng pangalaman | 33.3 | 8.0 |
| sebagian salah | pair_S03_0072 | bener bener luar biasa endah | bene bene luar biasa endah | 40.0 | 7.1 |
| paling salah | pair_S03_0033 | panasaran we ningalina | pansaan mah beuh ningali mah | 166.7 | 54.5 |
| paling salah | kel_S02_0001 | assalamualaikum warrahmatullahi wabarakatuh | salamu alaikum warohmatullah wa barokatuh | 166.7 | 18.6 |
| paling salah | pair_S08_0071 | kadaharan hasunda anupang dipikara sekuranteh | adaharan haseude anu pang dipikarese ku rame teh | 160.0 | 26.7 |
