import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Konfigurasi Halaman ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

# ── Load Model & Artefak ───────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model   = joblib.load("best_model.joblib")
    scaler  = joblib.load("scaler.joblib")
    encoders = joblib.load("label_encoders.joblib")
    return model, scaler, encoders

try:
    model, scaler, le_encoders = load_artifacts()
    artifacts_ok = True
except Exception as e:
    artifacts_ok = False
    load_error = str(e)

# ── Konstanta Fitur ────────────────────────────────────────────────────────
# Urutan HARUS persis sama dengan X_prep.columns di notebook
FEATURE_ORDER = [
    "gender", "age", "country", "city",
    "acquisition_channel", "device_type", "subscription_type",
    "is_premium_user", "total_visits", "avg_session_time",
    "pages_per_session", "email_open_rate", "email_click_rate",
    "total_spent", "avg_order_value", "discount_used",
    "support_tickets", "refund_requested", "delivery_delay_days",
    "payment_method", "satisfaction_score", "nps_score",
    "marketing_spend_per_user", "lifetime_value",
    "last_3_month_purchase_freq",
]

CAT_FEATURES = [
    "gender", "country", "city",
    "acquisition_channel", "device_type",
    "subscription_type", "payment_method",
]

# Pilihan dropdown — ambil dari label encoder bila tersedia
def get_options(col, default_list):
    if artifacts_ok and col in le_encoders:
        return list(le_encoders[col].classes_)
    return default_list

# ── Header ─────────────────────────────────────────────────────────────────
st.title("📊 Customer Churn Prediction")
st.markdown(
    "**UAS Bengkel Koding Data Science** · Arya Pratama Suriawibowo · A11.2023.15481"
)
st.divider()

if not artifacts_ok:
    st.error(
        f"❌ Gagal memuat model: `{load_error}`\n\n"
        "Pastikan file `best_model.joblib`, `scaler.joblib`, dan "
        "`label_encoders.joblib` ada di direktori yang sama dengan `app.py`."
    )
    st.stop()

# ── Sidebar: Info Model ────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ Info Model")
    st.success("✅ Model berhasil dimuat")
    st.markdown(f"**Tipe model:** `{type(model).__name__}`")
    st.markdown(
        """
        **Pipeline Preprocessing:**
        - Hapus duplikat & fitur tidak relevan
        - Imputasi median (numerik) / modus (kategorikal)
        - IQR Clipping outlier
        - Label Encoding fitur kategorikal
        - StandardScaler (scaling)
        """
    )
    st.divider()
    st.markdown("**Keterangan target:**")
    st.markdown("- 🟢 `0` = Tidak Churn")
    st.markdown("- 🔴 `1` = Churn")

# ── Form Input ─────────────────────────────────────────────────────────────
st.subheader("🔢 Masukkan Data Pelanggan")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Demografi**")
    gender = st.selectbox(
        "Jenis Kelamin",
        get_options("gender", ["Male", "Female"])
    )
    age = st.number_input("Usia", min_value=18, max_value=90, value=35)
    country = st.selectbox(
        "Negara",
        get_options("country", ["USA", "UK", "Canada", "Australia", "Germany"])
    )
    city = st.selectbox(
        "Kota",
        get_options("city", ["New York", "London", "Toronto", "Sydney", "Berlin"])
    )
    acquisition_channel = st.selectbox(
        "Sumber Akuisisi",
        get_options("acquisition_channel", ["Email", "Ads", "Organic", "Referral", "Social Media"])
    )
    device_type = st.selectbox(
        "Jenis Perangkat",
        get_options("device_type", ["Mobile", "Desktop", "Tablet"])
    )
    subscription_type = st.selectbox(
        "Tipe Langganan",
        get_options("subscription_type", ["Basic", "Standard", "Premium"])
    )
    payment_method = st.selectbox(
        "Metode Pembayaran",
        get_options("payment_method", ["Credit Card", "PayPal", "Debit Card", "Bank Transfer"])
    )

with col2:
    st.markdown("**Aktivitas & Keterlibatan**")
    is_premium_user       = st.selectbox("Pengguna Premium?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    total_visits          = st.number_input("Total Kunjungan", min_value=0, max_value=500, value=50)
    avg_session_time      = st.number_input("Rata-rata Durasi Sesi (menit)", min_value=0.0, max_value=120.0, value=15.0, step=0.5)
    pages_per_session     = st.number_input("Halaman per Sesi", min_value=0.0, max_value=50.0, value=5.0, step=0.1)
    email_open_rate       = st.slider("Email Open Rate (%)", 0.0, 100.0, 30.0, step=0.5)
    email_click_rate      = st.slider("Email Click Rate (%)", 0.0, 100.0, 10.0, step=0.5)
    discount_used         = st.selectbox("Gunakan Diskon?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    last_3_month_purchase_freq = st.number_input("Frekuensi Beli 3 Bulan Terakhir", min_value=0, max_value=50, value=3)

with col3:
    st.markdown("**Transaksi & Kepuasan**")
    total_spent              = st.number_input("Total Pengeluaran ($)", min_value=0.0, value=500.0, step=10.0)
    avg_order_value          = st.number_input("Rata-rata Nilai Order ($)", min_value=0.0, value=100.0, step=5.0)
    support_tickets          = st.number_input("Tiket Dukungan", min_value=0, max_value=20, value=1)
    refund_requested         = st.selectbox("Pernah Minta Refund?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    delivery_delay_days      = st.number_input("Keterlambatan Pengiriman (hari)", min_value=0, max_value=30, value=2)
    satisfaction_score       = st.slider("Skor Kepuasan (1–10)", 1.0, 10.0, 7.0, step=0.1)
    nps_score                = st.slider("NPS Score (-100 – 100)", -100, 100, 30)
    marketing_spend_per_user = st.number_input("Marketing Spend per User ($)", min_value=0.0, value=20.0, step=1.0)
    lifetime_value           = st.number_input("Lifetime Value ($)", min_value=0.0, value=1200.0, step=50.0)

# ── Prediksi ───────────────────────────────────────────────────────────────
st.divider()
predict_btn = st.button("🔮 Prediksi Churn", type="primary", use_container_width=True)

if predict_btn:
    # Susun input sesuai urutan fitur
    raw_input = {
        "gender": gender,
        "age": age,
        "country": country,
        "city": city,
        "acquisition_channel": acquisition_channel,
        "device_type": device_type,
        "subscription_type": subscription_type,
        "is_premium_user": is_premium_user,
        "total_visits": total_visits,
        "avg_session_time": avg_session_time,
        "pages_per_session": pages_per_session,
        "email_open_rate": email_open_rate,
        "email_click_rate": email_click_rate,
        "total_spent": total_spent,
        "avg_order_value": avg_order_value,
        "discount_used": discount_used,
        "support_tickets": support_tickets,
        "refund_requested": refund_requested,
        "delivery_delay_days": delivery_delay_days,
        "payment_method": payment_method,
        "satisfaction_score": satisfaction_score,
        "nps_score": nps_score,
        "marketing_spend_per_user": marketing_spend_per_user,
        "lifetime_value": lifetime_value,
        "last_3_month_purchase_freq": last_3_month_purchase_freq,
    }

    df_input = pd.DataFrame([raw_input])[FEATURE_ORDER]

    # Label Encoding untuk fitur kategorikal
    for col in CAT_FEATURES:
        if col in le_encoders:
            le = le_encoders[col]
            val = df_input[col].iloc[0]
            if val in le.classes_:
                df_input[col] = le.transform([val])
            else:
                # Nilai tak dikenal → gunakan kelas pertama sebagai fallback
                df_input[col] = le.transform([le.classes_[0]])
                st.warning(f"⚠️ Nilai '{val}' pada '{col}' tidak dikenal, menggunakan default.")

    # Scaling
    df_scaled = scaler.transform(df_input.astype(float))

    # Prediksi
    pred = model.predict(df_scaled)[0]
    prob = model.predict_proba(df_scaled)[0] if hasattr(model, "predict_proba") else None

    # Tampilkan hasil
    st.subheader("📋 Hasil Prediksi")
    res_col1, res_col2 = st.columns(2)

    with res_col1:
        if pred == 1:
            st.error("🔴 **CHURN** — Pelanggan ini diprediksi akan berhenti menggunakan layanan.")
        else:
            st.success("🟢 **TIDAK CHURN** — Pelanggan ini diprediksi tetap menggunakan layanan.")

    with res_col2:
        if prob is not None:
            churn_prob     = prob[1] * 100
            not_churn_prob = prob[0] * 100
            st.metric("Probabilitas Churn",    f"{churn_prob:.1f}%")
            st.metric("Probabilitas Tidak Churn", f"{not_churn_prob:.1f}%")
            st.progress(int(churn_prob))

    # Tabel ringkasan input
    with st.expander("📌 Lihat Data Input yang Digunakan"):
        st.dataframe(
            pd.DataFrame([raw_input]).T.rename(columns={0: "Nilai"}),
            use_container_width=True
        )

# ── Footer ─────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "UAS Bengkel Koding Data Science · UDINUS · "
    "Arya Pratama Suriawibowo (A11.2023.15481)"
)
