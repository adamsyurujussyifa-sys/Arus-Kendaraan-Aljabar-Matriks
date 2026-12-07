"""Dashboard SPL - Analisis Arus Lalu Lintas (Portofolio Aljabar Matriks 2026)
Jalankan:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Dashboard SPL Arus Lalu Lintas", layout="wide")
st.title("Dashboard SPL: Arus Lalu Lintas di Empat Pos Pantau")
st.caption("Dzaky Tsabitul Azmi (26032014084) dan Adam Surujussyifa' (26032014086)")


def analisis(A, b, tol=1e-9):
    """Hitung rank, konsistensi, ruang null, dan solusi."""
    n = A.shape[1]
    rA = np.linalg.matrix_rank(A, tol)
    rAb = np.linalg.matrix_rank(np.column_stack([A, b]), tol)
    U, s, Vt = np.linalg.svd(A)
    null = Vt[rA:].T                      # basis ruang null (ortonormal)
    x_min = np.linalg.pinv(A) @ b         # norma minimum / kuadrat terkecil
    return dict(rA=rA, rAb=rAb, konsisten=(rA == rAb), null=null,
                x_min=x_min, resid=b - A @ x_min, s=s, n=n)


# ---------------- input ----------------
st.sidebar.header("Input")
A0 = pd.DataFrame([[0, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 1]],
                  columns=["x1", "x2", "x3", "x4"], index=["Pos A", "Pos B", "Pos C", "Pos D"])
st.subheader("1. Matriks A (jumlah ruas per pos pantau) dan vektor b")
c1, c2 = st.columns([3, 1])
with c1:
    A_df = st.data_editor(A0, key="A")
with c2:
    b_df = st.data_editor(pd.DataFrame({"b (kend/menit)": [40.0, 70.0, 60.0, 85.0]},
                                       index=A0.index), key="b")
A = A_df.to_numpy(float)
b = b_df.iloc[:, 0].to_numpy(float)
r = analisis(A, b)

# ---------------- hasil ----------------
st.subheader("2. Rank dan konsistensi")
m1, m2, m3 = st.columns(3)
m1.metric("rank(A)", r["rA"])
m2.metric("rank([A | b])", r["rAb"])
m3.metric("dimensi ruang null", r["n"] - r["rA"])
if r["konsisten"]:
    st.success("rank(A) = rank([A|b]) → SPL konsisten (punya solusi).")
else:
    st.warning("rank(A) ≠ rank([A|b]) → SPL tidak konsisten. Ditampilkan solusi kuadrat terkecil.")

st.subheader("3. Ruang null")
if r["null"].shape[1] == 0:
    st.info("Ruang null hanya {0}: solusi (jika ada) tunggal.")
else:
    st.write("Basis ruang null (ortonormal):")
    st.dataframe(pd.DataFrame(r["null"], index=A0.columns).round(4))
    st.caption("Arah perubahan arus yang tidak terdeteksi oleh pos pantau.")

st.subheader("4. Solusi")
xm = r["x_min"]
if r["konsisten"]:
    st.write("**Solusi norma minimum** x* = A⁺b:")
else:
    st.write("**Solusi kuadrat terkecil** (norma minimum) x̂:")
st.dataframe(pd.DataFrame({"x": xm.round(4)}, index=A0.columns).T)
st.write(f"‖x‖ = {np.linalg.norm(xm):.4f}   |   ‖b − Ax‖ (residual) = {np.linalg.norm(r['resid']):.4f}")

if r["konsisten"] and r["null"].shape[1] > 0:
    st.write("**Solusi umum:** x = x* + t·n  (geser t untuk mencoba pembagian arus lain)")
    t = st.slider("Parameter t", -50.0, 50.0, 0.0, 0.5)
    n_vec = r["null"][:, 0]
    x_t = xm + t * n_vec
    ok = bool((x_t >= -1e-9).all())
    st.dataframe(pd.DataFrame({"x": x_t.round(4)}, index=A0.columns).T)
    st.write("Cek Ax =", (A @ x_t).round(4), "→ sama dengan b ✓" if np.allclose(A @ x_t, b) else "")
    (st.success if ok else st.error)("Semua arus ≥ 0 (masuk akal)" if ok else "Ada arus negatif (tidak masuk akal)")

st.subheader("5. Grafik")
g1, g2 = st.columns(2)
with g1:
    fig, ax = plt.subplots(figsize=(5, 3))
    idx = np.arange(len(b)); w = .35
    ax.bar(idx - w/2, b, w, label="b (data)")
    ax.bar(idx + w/2, A @ xm, w, label="Ax (model)")
    ax.set_xticks(idx); ax.set_xticklabels(A0.index); ax.legend(); ax.set_title("Data vs model")
    st.pyplot(fig)
with g2:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar([f"σ{i+1}" for i in range(len(r["s"]))], r["s"])
    ax.set_title("Nilai singular A (σ = 0 → rank turun)")
    st.pyplot(fig)
