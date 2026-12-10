import hashlib
import io
import time

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from model import CLASS_NAMES, MODELS, checkpoint_path, count_params, load_model, predict_batch, to_rgb

ALLOWED_TYPES = ["png", "jpg", "jpeg"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16          # jumlah citra per forward pass
GALLERY_COLS = 6
THUMB_PX = 150           # lebar tetap thumbnail pratinjau dan galeri (piksel)
DETAIL_PX = 320          # lebar tetap citra pada bagian detail (piksel)
MAX_PAGE_PX = 1200       # lebar maksimum isi halaman

st.set_page_config(page_title="Klasifikasi X-ray Dada", layout="wide")
# Batasi lebar isi halaman agar tata letak tidak ikut melebar saat browser di-zoom out
st.markdown(
    f"""<style>
    .block-container, [data-testid="stMainBlockContainer"] {{
        max-width: {MAX_PAGE_PX}px; margin-left: auto; margin-right: auto;
    }}
    </style>""",
    unsafe_allow_html=True,
)


def fmt_int(n):
    return f"{n:,}".replace(",", ".")


def fmt_pct(x):
    return f"{x:.2f}%".replace(".", ",")


@st.cache_resource(show_spinner="Memuat model...")
def get_model(name):
    return load_model(name, DEVICE)


def read_image(uploaded):
    try:
        img = Image.open(uploaded)
        img.load()
        return img, None
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "tidak dapat dibaca sebagai citra"


def to_csv(rows):
    """CSV dengan pemisah titik koma dan koma desimal agar langsung terbaca di Excel berbahasa Indonesia."""
    buf = io.StringIO()
    buf.write(";".join(["No", "Berkas", "Kelas prediksi", "Probabilitas (%)"] + [f"{c} (%)" for c in CLASS_NAMES]) + "\n")
    for r in rows:
        vals = [str(r["No"]), r["Berkas"], r["Kelas prediksi"], f"{r['Probabilitas (%)']:.2f}".replace(".", ",")]
        vals += [f"{r[c]:.2f}".replace(".", ",") for c in CLASS_NAMES]
        buf.write(";".join(vals) + "\n")
    return buf.getvalue().encode("utf-8-sig")


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Pengaturan")
    model_name = st.radio("Model", list(MODELS), index=0,
                          captions=[MODELS[m]["role"] for m in MODELS])
    spec = MODELS[model_name]
    st.caption(spec["description"])
    st.caption(f"Data uji: Macro F1 {fmt_pct(spec['test_macro_f1'])}, akurasi {fmt_pct(spec['test_accuracy'])}.")
    st.divider()
    st.subheader("Kelas")
    for c in CLASS_NAMES:
        st.markdown(f"- {c}")
    st.divider()
    st.caption("Hasil klasifikasi bukan diagnosis medis dan tidak menggantikan penilaian dokter atau radiolog. "
               "Citra yang diunggah tidak disimpan.")

st.title("Klasifikasi Citra X-ray Dada")
st.write("Unggah satu atau beberapa citra X-ray dada sekaligus, lalu tekan **Klasifikasi** untuk melihat kelas "
         "prediksi dan probabilitas keempat kelas untuk setiap citra.")

if not checkpoint_path(model_name).is_file():
    st.error(f"Berkas bobot model tidak ditemukan: `models/{spec['file']}`. "
             "Letakkan berkas .pth di folder models, lalu muat ulang halaman.")
    st.stop()

model = get_model(model_name)

uploads = st.file_uploader("Unggah citra X-ray dada", type=ALLOWED_TYPES, accept_multiple_files=True,
                           help="Format yang diterima: PNG, JPG, JPEG. Ukuran maksimum 5 MB per berkas. "
                                "Beberapa berkas dapat dipilih atau diseret sekaligus.")

if not uploads:
    st.info("Belum ada citra yang diunggah.")
    st.stop()

# ---------------- baca dan periksa semua berkas ----------------
images, names, sizes, ids, rejected = [], [], [], [], []
for up in uploads:
    ext = up.name.rsplit(".", 1)[-1].lower() if "." in up.name else ""
    if ext not in ALLOWED_TYPES:
        rejected.append(f"{up.name} (format tidak didukung)")
        continue
    img, err = read_image(up)
    if err:
        rejected.append(f"{up.name} ({err})")
        continue
    images.append(img)
    names.append(up.name)
    sizes.append(up.size)
    ids.append(hashlib.md5(up.getvalue()).hexdigest())

if rejected:
    st.warning("Berkas berikut dilewati: " + "; ".join(rejected))
if not images:
    st.error("Tidak ada citra yang dapat diklasifikasikan. Unggah citra X-ray dada berformat PNG atau JPG.")
    st.stop()

batch_id = hashlib.md5("|".join(ids).encode()).hexdigest()

top_l, top_r = st.columns([3, 1], vertical_alignment="bottom")
with top_l:
    st.write(f"**{len(images)} citra siap diklasifikasikan** "
             f"({fmt_int(round(sum(sizes) / 1024))} KB).")
with top_r:
    run = st.button(f"Klasifikasi {len(images)} citra", type="primary", width="stretch")

if run:
    with st.spinner(f"Mengklasifikasikan {len(images)} citra..."):
        t0 = time.perf_counter()
        probs = predict_batch(model, images, DEVICE, BATCH_SIZE)
        elapsed = time.perf_counter() - t0
    st.session_state["result"] = {"batch_id": batch_id, "model": model_name, "probs": probs, "elapsed": elapsed}

result = st.session_state.get("result")
if not result or result["batch_id"] != batch_id or result["model"] != model_name:
    st.info("Tekan tombol **Klasifikasi** untuk menjalankan model pada semua citra yang diunggah.")
    with st.expander(f"Pratinjau citra ({len(images)})", expanded=len(images) <= 8):
        cols = st.columns(GALLERY_COLS)
        for i, (img, name) in enumerate(zip(images, names)):
            with cols[i % GALLERY_COLS]:
                st.image(to_rgb(img), caption=name, width=THUMB_PX)
    st.stop()

probs = result["probs"]
tops = probs.argmax(axis=1)

# ---------------- ringkasan ----------------
st.subheader("Ringkasan")
mcols = st.columns(len(CLASS_NAMES) + 1)
mcols[0].metric("Jumlah citra", len(images))
for i, c in enumerate(CLASS_NAMES):
    mcols[i + 1].metric(c, int((tops == i).sum()))
secs = f"{result['elapsed']:.2f}".replace(".", ",")
st.caption(f"Model: {model_name} | {spec['variant']} | {fmt_int(count_params(model))} parameter | "
           f"waktu inferensi {secs} detik untuk {len(images)} citra "
           f"({result['elapsed'] / len(images) * 1000:.0f} ms per citra)")

# ---------------- tabel hasil ----------------
st.subheader("Hasil klasifikasi")
rows = []
for i, name in enumerate(names):
    row = {"No": i + 1, "Berkas": name, "Kelas prediksi": CLASS_NAMES[tops[i]],
           "Probabilitas (%)": float(probs[i, tops[i]] * 100)}
    row.update({c: float(probs[i, j] * 100) for j, c in enumerate(CLASS_NAMES)})
    rows.append(row)

pct = {c: st.column_config.ProgressColumn(c, format="%.2f%%", min_value=0, max_value=100) for c in CLASS_NAMES}
st.dataframe(rows, hide_index=True, width="stretch",
             column_config={"No": st.column_config.NumberColumn("No", width="small"),
                            "Probabilitas (%)": st.column_config.NumberColumn("Probabilitas", format="%.2f%%"),
                            **pct})
st.download_button("Unduh hasil (CSV)", data=to_csv(rows), file_name="hasil_klasifikasi.csv", mime="text/csv")

# ---------------- galeri ----------------
with st.expander("Galeri hasil", expanded=len(images) <= 8):
    cols = st.columns(GALLERY_COLS)
    for i, (img, name) in enumerate(zip(images, names)):
        with cols[i % GALLERY_COLS]:
            st.image(to_rgb(img), width=THUMB_PX)
            st.markdown(f"**{CLASS_NAMES[tops[i]]}** ({fmt_pct(probs[i, tops[i]] * 100)})")
            st.caption(name)

# ---------------- detail per citra ----------------
st.subheader("Detail per citra")
pick = st.selectbox("Pilih citra", range(len(names)), format_func=lambda i: f"{i + 1}. {names[i]}")
left, right = st.columns([2, 3], gap="large")
with left:
    img = images[pick]
    st.image(to_rgb(img), width=DETAIL_PX)
    kb = f"{sizes[pick] / 1024:.1f}".replace(".", ",")
    st.caption(f"{names[pick]} | {img.size[0]}×{img.size[1]} piksel | {kb} KB")
with right:
    p = probs[pick]
    top = int(p.argmax())
    st.metric("Kelas prediksi", CLASS_NAMES[top], f"probabilitas {fmt_pct(p[top] * 100)}", delta_color="off")
    st.write("**Probabilitas tiap kelas**")
    for j in p.argsort()[::-1]:
        st.progress(float(p[j]), text=f"{CLASS_NAMES[j]}: {fmt_pct(p[j] * 100)}")