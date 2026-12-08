import hashlib

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from model import CLASS_NAMES, MODELS, checkpoint_path, count_params, load_model, predict, to_rgb

ALLOWED_TYPES = ["png", "jpg", "jpeg"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="Klasifikasi X-ray Dada", layout="wide")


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
        return None, "Berkas tidak dapat dibaca sebagai citra. Unggah citra X-ray dada berformat PNG atau JPG."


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
st.write("Unggah satu citra X-ray dada, lalu tekan **Klasifikasi** untuk melihat kelas prediksi beserta "
         "probabilitas keempat kelas.")

if not checkpoint_path(model_name).is_file():
    st.error(f"Berkas bobot model tidak ditemukan: `models/{spec['file']}`. "
             "Letakkan berkas .pth di folder models, lalu muat ulang halaman.")
    st.stop()

model = get_model(model_name)

uploaded = st.file_uploader("Unggah citra X-ray dada", type=ALLOWED_TYPES,
                            help="Format yang diterima: PNG, JPG, JPEG. Ukuran maksimum 5 MB.")

if uploaded is None:
    st.info("Belum ada citra yang diunggah.")
    st.stop()

ext = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
if ext not in ALLOWED_TYPES:
    st.error("Format berkas tidak didukung. Unggah citra berformat PNG, JPG, atau JPEG.")
    st.stop()

img, err = read_image(uploaded)
if err:
    st.error(err)
    st.stop()

file_id = hashlib.md5(uploaded.getvalue()).hexdigest()

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Pratinjau citra")
    st.image(to_rgb(img), width="stretch")
    st.caption(f"{uploaded.name} | {img.size[0]}×{img.size[1]} piksel | {uploaded.size / 1024:.1f} KB")
    run = st.button("Klasifikasi", type="primary", width="stretch")

if run:
    with st.spinner("Mengklasifikasikan citra..."):
        st.session_state["result"] = {"file_id": file_id, "model": model_name, "probs": predict(model, img, DEVICE)}

result = st.session_state.get("result")

with right:
    st.subheader("Hasil klasifikasi")
    if not result or result["file_id"] != file_id or result["model"] != model_name:
        st.info("Tekan tombol **Klasifikasi** untuk menjalankan model.")
    else:
        probs = result["probs"]
        top = int(probs.argmax())
        st.metric("Kelas prediksi", CLASS_NAMES[top], f"probabilitas {fmt_pct(probs[top] * 100)}", delta_color="off")
        st.write("**Probabilitas tiap kelas**")
        for i in probs.argsort()[::-1]:
            st.progress(float(probs[i]), text=f"{CLASS_NAMES[i]}: {fmt_pct(probs[i] * 100)}")
        st.caption(f"Model: {model_name} | {spec['variant']} | {fmt_int(count_params(model))} parameter")
