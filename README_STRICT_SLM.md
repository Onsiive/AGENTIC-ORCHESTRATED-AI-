# Mode SLM wajib: tanpa fallback

Alur memakai Llama 3 sebagai orchestrator dan empat specialist SLM:
perception Qwen2.5-Coder 1.5B, preprocessing Qwen3 1.7B, analysis Phi-4 Mini,
dan optimization Qwen3 4B.
Nama model mengikuti `.env`; bobot model tetap berada di Ollama pengguna.

Respons LLM/SLM wajib berupa JSON lengkap dengan kolom dan tipe sesuai tugas.
Respons kosong, terpotong, salah format, kolom wajib hilang, atau kegagalan
Ollama tidak diganti dengan teks template atau hasil Python yang diberi label
sebagai kontribusi SLM. Maksimal tiga percobaan inferensi dilakukan. Jika tetap
gagal, workflow berhenti, berstatus `failed`, dan proses CLI keluar dengan kode 1.

Rekomendasi ditulis ulang dalam batch lima baris. Setiap baris wajib memperoleh
teks dari SLM; ID hilang/duplikat ditolak. Panduan langkah berikutnya dibuat
melalui panggilan SLM terpisah berdasarkan rekomendasi tersebut. Hasil parsial
tidak diterbitkan sebagai hasil rekomendasi sukses. Jika tidak ada rekomendasi,
tidak dibuat panduan pengganti.

Python/scikit-learn tetap memuat data, melakukan preprocessing, melatih empat
classifier, menghitung metrik, dan memilih model sesuai benchmark. SLM menelaah
bukti tersebut dan menulis interpretasi/rekomendasi. Perubahan ini mewajibkan
kontribusi SLM yang valid; bukan perubahan agar SLM menghitung seluruh operasi
numerik atau menetapkan seluruh parameter preprocessing/model secara mandiri.
Validasi struktur JSON tidak membuktikan kebenaran setiap pernyataan SLM.

## Menjalankan

Pastikan Ollama berjalan dan `ollama list` menampilkan semua nama model dalam
`.env`. Gunakan Ollama yang mendukung JSON schema pada `/api/generate` dan opsi
`think: false` untuk Qwen3. Program memakai HTTP API lokal; paket Python Ollama
dan CLI tidak menjadi jalur cadangan.

```bash
pip install -r requirements.txt
python -X utf8 main_comparison.py --orchestrator-model llama3:latest --auto
```

Parameter tambahan `.env`:

```dotenv
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_TIMEOUT_SECONDS=300
SLM_MAX_ATTEMPTS=3
SLM_REWRITE_BATCH_SIZE=5
```

`SLM_MAX_ATTEMPTS` mengatur percobaan specialist (1–5); orchestrator memakai tiga
percobaan. Batas token respons dinaikkan saat percobaan ulang. Batch rewrite
boleh 1–10 baris. Gagal karena timeout dapat ditangani dengan memeriksa server
dan meningkatkan timeout; gagal karena model tidak ditemukan perlu memperbaiki
nama model atau memasang model tersebut. Tidak ada opsi mengaktifkan fallback.

Laporan JSON terbaru di `logs/` memuat `workflow_status`, `fallback_policy`, dan
`model_calls`: peran/tugas, nama model, backend, nomor percobaan, respons mentah,
batas token, status validasi, serta pesan kesalahan. Log lama bawaan arsip berasal
dari versi sebelumnya dan tidak membuktikan inferensi pada versi ini.

## Pengujian

```bash
python -m unittest discover -s tests -p "test_strict_slm.py"
```

Pengujian otomatis memakai respons simulasi dan server HTTP lokal tiruan.
Backend `mock` hanya untuk pengujian yang dipilih secara eksplisit, tidak pernah
diaktifkan sebagai pengganti Ollama yang gagal. Kontribusi mock ditandai sebagai
simulasi pada laporan dan rekomendasinya berlabel `Mock-test`.

Referensi API: https://docs.ollama.com/api/generate dan
https://docs.ollama.com/capabilities/structured-outputs.
