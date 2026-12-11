# Panduan Cek Manual Dataset NLU (5 Anggota Kelompok)

Folder ini berisi **180 struktur kalimat dasar** (`12 intent × 15 struktur`) yang dibagi rata ke **5 file** untuk mencegah *structural overfitting* pada model Deep Learning **Joint IndoBERT**.

---

## Pembagian File

| File | Anggota | Intent yang Dicek | Jumlah | Fokus Utama |
| :--- | :--- | :--- | :---: | :--- |
| `orang_1.json` | **Orang 1** | `add_order` (15), `order_summary` (15) | **30** | Gaya pesan baru vs tanya isi keranjang/total harga. |
| `orang_2.json` | **Orang 2** | `update_quantity` (15), `update_note` (15) | **30** | Bedakan ubah **jumlah porsi** vs ubah **varian/catatan** (*pedas, tanpa es*). |
| `orang_3.json` | **Orang 3** | `remove_item` (15), `cancel_order` (15) | **30** | Bedakan hapus **1 item spesifik** vs batalkan **seluruh pesanan**. |
| `orang_4.json` | **Orang 4** | `query_menu` (15), `recommendation` (15), `confirm_order` (15) | **45** | Bedakan tanya fakta/harga menu vs minta rekomendasi, plus konfirmasi selesai pesan. |
| `orang_5.json` | **Orang 5** | `greeting` (15), `repeat` (15), `other` (15) | **45** | Sapaan awal, minta ulang suara, & pertanyaan luar menu (*QRIS, toilet, tunggu bentar*). |

---

## Cara Cek Manual (5–10 Menit per Orang, Tanpa Ngoding)

1. Buka file `orang_X.json` bagianmu, baca panduan di blok `"panduan_review"` paling atas.
2. Cek setiap item `"pattern"` dan `"example"`:
   - Apakah kalimatnya terdengar **natural** kalau diucapkan orang Indonesia waktu pesan makan?
   - Apakah tiap baris punya **susunan kalimat yang berbeda** dari baris lain di intent yang sama?
   - Apakah kalimatnya **tidak salah kamar / rancu** dengan intent sebelah?
3. **Wajib kontribusi tim (buat laporan Bab 2 & Bab 10 AI Verification)**:
   - Tiap orang usahakan **mengedit/memperhalus minimal 3–5 baris** pakai gaya bahasa lisan kalian sendiri, lalu tulis catatan singkat di `"review_note"` (contoh: `"Diubah dari kalimat baku jadi gaya lisan sehari-hari"`).
   - Ubah `"verified": false` menjadi `"verified": true` untuk baris yang sudah kalian cek.

---

## Aturan Placeholder (PENTING: Jangan Ubah Ejaan `{...}`)

Saat mengedit `"pattern"`, **jangan hapus/ubah ejaan kurung kurawal** berikut supaya label Slot BIO otomatis tetap akurat:

- **Slot Model (dilabeli BIO)**:
  - `{menu}` → nama makanan/minuman (contoh: *ayam crispy*, *es teh manis*)
  - `{qty}` → jumlah porsi (contoh: *dua*, *3*, *satu*)
  - `{variant}` → varian/rasa (contoh: *pedas*, *tanpa es*, *manis*)
  - `{num}` → nomor menu, **sudah termasuk kata "nomor"** (contoh: *nomor satu*, *no 2* — **jangan** tulis `nomor {num}`)
  - `{ref}` → rujukan item, **sudah termasuk kata "yang/item/pesanan"** (contoh: *yang tadi*, *yang pertama* — **jangan** tulis `yang {ref}`)
- **Pengisi Lisan (label `"O"`, otomatis divariasikan)**:
  - `{polite}` → *tolong / permisi / maaf / (kosong)*
  - `{addr}` → *mbak / mas / kak / (kosong)*
  - `{tail}` → *ya / dong / aja / deh / (kosong)*
- **Kurung siku `[kata1|kata2]`**: variasi sinonim kata biasa (boleh diedit, ditambah, atau ditulis kata biasa tanpa `[...]`).
