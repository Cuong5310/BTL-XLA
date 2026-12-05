import csv
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src.color_space import rgb_to_hsv
from src.features import extract_color_moments, extract_histogram_feature
from src.histogram import compute_hsv_histogram, compute_rgb_histogram
from src.io_utils import load_dataset, load_image
from src.ranking import (
    build_feature_database,
    evaluate_method,
    precision_at_k,
    rank_images,
)

DATASET_DIR = "dataset"
REPORT_CSV_PATH = os.path.join("outputs", "comparison_report.csv")

METRIC_LABELS = {
    "bhattacharyya": "Bhattacharyya",
    "chi_square": "Chi-Square",
    "intersection": "Histogram Intersection",
    "euclidean": "Euclidean",
}

st.set_page_config(
    page_title="BTL XLA - Phân tích & So sánh Histogram Ảnh Màu",
    page_icon="🎨",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .badge-ok {
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        background-color: #e6f4ea; color: #137333; font-weight: 600; font-size: 0.8rem;
    }
    .badge-err {
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        background-color: #fce8e6; color: #c5221f; font-weight: 600; font-size: 0.8rem;
    }
    .badge-neutral {
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        background-color: #e8f0fe; color: #1967d2; font-weight: 600; font-size: 0.8rem;
    }
    .result-caption {
        font-size: 0.85rem; line-height: 1.4; margin-top: 4px; margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp bộ dữ liệu và trích xuất đặc trưng cho 180 ảnh...")
def load_all_databases(dataset_dir: str):
    dataset = load_dataset(dataset_dir)
    db_hist_rgb = build_feature_database(dataset, feature_type="histogram", color_space="rgb")
    db_hist_hsv = build_feature_database(dataset, feature_type="histogram", color_space="hsv")
    db_mom_rgb = build_feature_database(dataset, feature_type="moments", color_space="rgb")
    db_mom_hsv = build_feature_database(dataset, feature_type="moments", color_space="hsv")
    return dataset, {
        ("histogram", "rgb"): db_hist_rgb,
        ("histogram", "hsv"): db_hist_hsv,
        ("moments", "rgb"): db_mom_rgb,
        ("moments", "hsv"): db_mom_hsv,
    }


def pil_to_model_array(pil_img: Image.Image, size: tuple = (128, 128)) -> np.ndarray:
    img = pil_img.convert("RGB")
    if size is not None:
        img = img.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float64)


def extract_query_vector(img_rgb: np.ndarray, feature_type: str, color_space: str) -> np.ndarray:
    if feature_type == "histogram":
        return extract_histogram_feature(img_rgb, color_space=color_space)
    return extract_color_moments(img_rgb, color_space=color_space)


def create_histogram_figure(img_rgb: np.ndarray):
    img_hsv = rgb_to_hsv(img_rgb)
    hist_r, hist_g, hist_b = compute_rgb_histogram(img_rgb, bins=(16, 16, 16), normalize=True)
    hist_h, hist_s, hist_v = compute_hsv_histogram(img_hsv, bins=(16, 8, 8), normalize=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))

    axes[0].plot(hist_r, color="red", marker="o", markersize=3, label="Red (R)")
    axes[0].plot(hist_g, color="green", marker="o", markersize=3, label="Green (G)")
    axes[0].plot(hist_b, color="blue", marker="o", markersize=3, label="Blue (B)")
    axes[0].set_title("Histogram RGB (16-16-16 bins)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Bin")
    axes[0].set_ylabel("Tỉ lệ chuẩn hóa")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist_h, color="darkorange", marker="o", markersize=3, label="Hue (H)")
    axes[1].plot(hist_s, color="teal", marker="s", markersize=3, label="Saturation (S)")
    axes[1].plot(hist_v, color="dimgray", marker="^", markersize=3, label="Value (V)")
    axes[1].set_title("Histogram HSV (16-8-8 bins)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Bin")
    axes[1].set_ylabel("Tỉ lệ chuẩn hóa")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def create_benchmark_figure(rows: list, score_key: str, title: str):
    names = [r["Phương pháp"] for r in rows]
    values = [float(r[score_key]) for r in rows]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(names)))
    bars = ax.bar(names, values, color=colors, edgecolor="black", linewidth=0.6)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_ylabel(f"{score_key}")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(0, min(100, max(values) + 12))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=25, ha="right", fontsize=8.5)
    plt.tight_layout()
    return fig


def render_top_k_grid(results: list, query_label: str = None, cols_per_row: int = 5):
    for start in range(0, len(results), cols_per_row):
        row_items = results[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col_idx, (dist, path, label) in enumerate(row_items):
            rank = start + col_idx + 1
            with cols[col_idx]:
                with Image.open(path) as im:
                    st.image(im.convert("RGB"), width="stretch")

                if query_label is not None:
                    is_ok = label == query_label
                    badge = (
                        '<span class="badge-ok">ĐÚNG</span>'
                        if is_ok
                        else '<span class="badge-err">SAI</span>'
                    )
                else:
                    badge = '<span class="badge-neutral">KẾT QUẢ</span>'

                st.markdown(
                    f'<div class="result-caption">'
                    f'<b>#{rank}</b> · dist = <code>{dist:.4f}</code><br>'
                    f'{label} {badge}<br>'
                    f'<span style="color:#666;font-size:0.78rem;">{os.path.basename(path)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


def load_saved_benchmark(csv_path: str):
    if not os.path.isfile(csv_path):
        return None
    rows = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows if rows else None


def run_full_benchmark(databases: dict):
    experiments = [
        ("RGB Hist - Euclidean", "Histogram", "RGB", "euclidean", databases[("histogram", "rgb")]),
        ("RGB Hist - Chi-Square", "Histogram", "RGB", "chi_square", databases[("histogram", "rgb")]),
        ("RGB Hist - Bhattacharyya", "Histogram", "RGB", "bhattacharyya", databases[("histogram", "rgb")]),
        ("RGB Hist - Intersection", "Histogram", "RGB", "intersection", databases[("histogram", "rgb")]),
        ("HSV Hist - Euclidean", "Histogram", "HSV", "euclidean", databases[("histogram", "hsv")]),
        ("HSV Hist - Chi-Square", "Histogram", "HSV", "chi_square", databases[("histogram", "hsv")]),
        ("HSV Hist - Bhattacharyya", "Histogram", "HSV", "bhattacharyya", databases[("histogram", "hsv")]),
        ("HSV Hist - Intersection", "Histogram", "HSV", "intersection", databases[("histogram", "hsv")]),
        ("RGB Moments - Euclidean", "Color Moments", "RGB", "euclidean", databases[("moments", "rgb")]),
        ("HSV Moments - Euclidean", "Color Moments", "HSV", "euclidean", databases[("moments", "hsv")]),
    ]

    rows = []
    progress = st.progress(0, text="Đang đánh giá các phương pháp trên 180 ảnh...")
    for idx, (name, feat, cs, metric, db) in enumerate(experiments, start=1):
        p5 = evaluate_method(db, metric=metric, top_k=5)
        p10 = evaluate_method(db, metric=metric, top_k=10)
        rows.append(
            {
                "Phương pháp": name,
                "Đặc trưng": feat,
                "Hệ màu": cs,
                "Phép đo": metric,
                "Mean Precision@5 (%)": f"{p5 * 100:.2f}",
                "Mean Precision@10 (%)": f"{p10 * 100:.2f}",
            }
        )
        progress.progress(idx / len(experiments), text=f"Hoàn thành {idx}/{len(experiments)}: {name}")
    progress.empty()
    return rows


def main():
    st.title("🎨 Phân tích & So sánh Histogram Ảnh Màu")
    st.caption(
        "Đề tài 18 (BTL Xử Lý Ảnh) — Tính Histogram RGB/HSV, đo khoảng cách, xếp hạng ảnh tương đồng "
        "và so sánh với khoảng cách Euclidean giữa vector đặc trưng Color Moments."
    )

    if not os.path.isdir(DATASET_DIR):
        st.error(f"Không tìm thấy thư mục `{DATASET_DIR}/`. Hãy chạy Streamlit từ thư mục gốc của project.")
        return

    dataset, databases = load_all_databases(DATASET_DIR)

    # Nhóm đường dẫn ảnh theo từng lớp
    class_to_paths = {}
    for path, label in dataset:
        class_to_paths.setdefault(label, []).append(path)
    all_labels = list(class_to_paths.keys())

    # ================= SIDEBAR: CHỌN ẢNH MẪU =================
    st.sidebar.header("1. Chọn ảnh mẫu (Query)")
    source_mode = st.sidebar.radio(
        "Nguồn ảnh đầu vào:",
        ["Chọn từ bộ dữ liệu (180 ảnh)", "Tải ảnh từ máy tính"],
    )

    query_pil = None
    query_array = None
    query_path = None
    query_label = None
    query_name = None

    if source_mode == "Chọn từ bộ dữ liệu (180 ảnh)":
        default_class = "5_Hoa thiên nhiên" if "5_Hoa thiên nhiên" in class_to_paths else all_labels[0]
        default_paths = class_to_paths[default_class]
        default_path = next(
            (p for p in default_paths if os.path.basename(p) == "607.jpg"),
            default_paths[0],
        )

        if "selected_class" not in st.session_state:
            st.session_state.selected_class = default_class
        if "selected_path" not in st.session_state:
            st.session_state.selected_path = default_path

        if st.sidebar.button("🎲 Chọn ảnh ngẫu nhiên", width="stretch"):
            rand_path, rand_label = random.choice(dataset)
            st.session_state.selected_class = rand_label
            st.session_state.selected_path = rand_path

        selected_class = st.sidebar.selectbox(
            "Chủ đề ảnh:",
            all_labels,
            index=all_labels.index(st.session_state.selected_class),
        )
        st.session_state.selected_class = selected_class

        paths_in_class = class_to_paths[selected_class]
        if st.session_state.selected_path not in paths_in_class:
            st.session_state.selected_path = paths_in_class[0]

        selected_path = st.sidebar.selectbox(
            "Chọn file ảnh:",
            paths_in_class,
            index=paths_in_class.index(st.session_state.selected_path),
            format_func=lambda p: os.path.basename(p),
        )
        st.session_state.selected_path = selected_path

        query_path = selected_path
        query_label = selected_class
        query_name = os.path.basename(selected_path)
        with Image.open(selected_path) as im:
            query_pil = im.convert("RGB").copy()
        query_array = load_image(selected_path, size=(128, 128))
    else:
        uploaded = st.sidebar.file_uploader(
            "Tải lên 1 ảnh màu (.jpg, .png, .bmp):",
            type=["jpg", "jpeg", "png", "bmp"],
        )
        if uploaded is not None:
            query_pil = Image.open(uploaded).convert("RGB")
            query_array = pil_to_model_array(query_pil, size=(128, 128))
            query_name = uploaded.name

    st.sidebar.divider()
    st.sidebar.header("2. Tham số truy vấn")
    top_k = st.sidebar.slider("Số ảnh tương đồng (Top-K):", min_value=3, max_value=15, value=5, step=1)

    st.sidebar.divider()
    st.sidebar.info(
        f"**Kho dữ liệu:** {len(dataset)} ảnh ({len(all_labels)} lớp)\n\n"
        "Mọi thuật toán xử lý ảnh đều dùng trực tiếp mã nguồn tự cài đặt trong `src/`."
    )

    # ================= TABS CHÍNH =================
    tab_query, tab_compare, tab_benchmark = st.tabs(
        [
            "🔍 Truy vấn & Xếp hạng ảnh",
            "⚖️ So sánh 2 phương pháp",
            "📊 Bảng đánh giá toàn bộ (180 ảnh)",
        ]
    )

    # ---------- TAB 1: TRUY VẤN & XẾP HẠNG ----------
    with tab_query:
        if query_array is None:
            st.warning("Hãy tải lên một ảnh màu ở thanh bên trái để bắt đầu truy vấn.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                feature_label = st.selectbox(
                    "Đặc trưng sử dụng:",
                    ["Color Histogram", "Color Moments (Vector 9 chiều)"],
                )
                feature_type = "histogram" if feature_label == "Color Histogram" else "moments"
            with c2:
                color_space_label = st.selectbox("Không gian màu:", ["HSV", "RGB"])
                color_space = color_space_label.lower()
            with c3:
                if feature_type == "histogram":
                    metric = st.selectbox(
                        "Phép đo khoảng cách:",
                        ["bhattacharyya", "chi_square", "intersection", "euclidean"],
                        format_func=lambda m: METRIC_LABELS[m],
                    )
                else:
                    metric = st.selectbox(
                        "Phép đo khoảng cách:",
                        ["euclidean"],
                        format_func=lambda m: METRIC_LABELS[m],
                        disabled=True,
                        help="Color Moments sử dụng khoảng cách Euclidean giữa vector đặc trưng 9 chiều.",
                    )

            query_vec = extract_query_vector(query_array, feature_type=feature_type, color_space=color_space)
            db = databases[(feature_type, color_space)]
            results = rank_images(
                query_vec,
                db,
                metric=metric,
                top_k=top_k,
                exclude_path=query_path,
            )

            st.subheader("Ảnh mẫu & Biểu đồ Histogram RGB / HSV")
            col_img, col_hist = st.columns([1, 2.5], vertical_alignment="center")
            with col_img:
                st.image(query_pil, caption=f"Ảnh mẫu: {query_name}", width="stretch")
                if query_label is not None:
                    p_k = precision_at_k(query_label, results)
                    correct_cnt = sum(1 for _, _, lbl in results if lbl == query_label)
                    st.metric(
                        label=f"Precision@{top_k} (Lớp: {query_label})",
                        value=f"{p_k * 100:.1f}%",
                        delta=f"{correct_cnt}/{top_k} ảnh đúng lớp",
                    )
                else:
                    st.caption("Ảnh tải từ máy ngoài (không có nhãn đối chiếu).")

            with col_hist:
                fig_hist = create_histogram_figure(query_array)
                st.pyplot(fig_hist, width="stretch")
                plt.close(fig_hist)

            st.divider()
            st.subheader(
                f"Top-{top_k} ảnh tương đồng nhất — {color_space_label} {feature_label} + {METRIC_LABELS[metric]}"
            )
            render_top_k_grid(results, query_label=query_label, cols_per_row=5)

    # ---------- TAB 2: SO SÁNH 2 PHƯƠNG PHÁP ----------
    with tab_compare:
        if query_array is None:
            st.warning("Hãy chọn hoặc tải lên một ảnh mẫu ở thanh bên trái để so sánh.")
        else:
            st.markdown(
                "So sánh trực tiếp thứ hạng Top-K trên **cùng một ảnh mẫu** giữa **phép đo Histogram** "
                "và **khoảng cách Euclidean** (trên Histogram hoặc vector đặc trưng Color Moments)."
            )

            col_cfg_a, col_cfg_b = st.columns(2)
            with col_cfg_a:
                st.markdown("#### Phương pháp A")
                a_feat_lbl = st.selectbox(
                    "Đặc trưng (A):",
                    ["Color Histogram", "Color Moments"],
                    index=0,
                    key="a_feat",
                )
                a_cs = st.selectbox("Hệ màu (A):", ["HSV", "RGB"], index=0, key="a_cs").lower()
                a_feat = "histogram" if a_feat_lbl == "Color Histogram" else "moments"
                a_metrics = (
                    ["bhattacharyya", "chi_square", "intersection", "euclidean"]
                    if a_feat == "histogram"
                    else ["euclidean"]
                )
                a_metric = st.selectbox(
                    "Phép đo (A):",
                    a_metrics,
                    format_func=lambda m: METRIC_LABELS[m],
                    key="a_metric",
                )

            with col_cfg_b:
                st.markdown("#### Phương pháp B (Đối chứng)")
                b_feat_lbl = st.selectbox(
                    "Đặc trưng (B):",
                    ["Color Moments", "Color Histogram"],
                    index=0,
                    key="b_feat",
                )
                b_cs = st.selectbox("Hệ màu (B):", ["HSV", "RGB"], index=0, key="b_cs").lower()
                b_feat = "histogram" if b_feat_lbl == "Color Histogram" else "moments"
                b_metrics = (
                    ["euclidean", "bhattacharyya", "chi_square", "intersection"]
                    if b_feat == "histogram"
                    else ["euclidean"]
                )
                b_metric = st.selectbox(
                    "Phép đo (B):",
                    b_metrics,
                    format_func=lambda m: METRIC_LABELS[m],
                    key="b_metric",
                )

            q_vec_a = extract_query_vector(query_array, feature_type=a_feat, color_space=a_cs)
            q_vec_b = extract_query_vector(query_array, feature_type=b_feat, color_space=b_cs)

            res_a = rank_images(q_vec_a, databases[(a_feat, a_cs)], metric=a_metric, top_k=top_k, exclude_path=query_path)
            res_b = rank_images(q_vec_b, databases[(b_feat, b_cs)], metric=b_metric, top_k=top_k, exclude_path=query_path)

            title_a = f"{a_cs.upper()} {a_feat_lbl} + {METRIC_LABELS[a_metric]}"
            title_b = f"{b_cs.upper()} {b_feat_lbl} + {METRIC_LABELS[b_metric]}"

            if query_label is not None:
                pa = precision_at_k(query_label, res_a)
                pb = precision_at_k(query_label, res_b)
                m1, m2, m3 = st.columns([1, 1, 1])
                with m1:
                    st.image(query_pil, caption=f"Ảnh mẫu ({query_label})", width=180)
                with m2:
                    st.metric(f"A: {title_a}", f"{pa * 100:.1f}%", f"{sum(1 for _, _, l in res_a if l == query_label)}/{top_k} đúng")
                with m3:
                    st.metric(f"B: {title_b}", f"{pb * 100:.1f}%", f"{sum(1 for _, _, l in res_b if l == query_label)}/{top_k} đúng")

            st.divider()
            st.markdown(f"**Kết quả A — {title_a}**")
            render_top_k_grid(res_a, query_label=query_label, cols_per_row=5)

            st.divider()
            st.markdown(f"**Kết quả B — {title_b}**")
            render_top_k_grid(res_b, query_label=query_label, cols_per_row=5)

    # ---------- TAB 3: BẢNG ĐÁNH GIÁ TOÀN BỘ ----------
    with tab_benchmark:
        st.subheader("Đánh giá định lượng trên toàn bộ 180 ảnh (10 tổ hợp phương pháp)")

        if "benchmark_rows" not in st.session_state:
            st.session_state.benchmark_rows = load_saved_benchmark(REPORT_CSV_PATH)

        col_btn, col_note = st.columns([1, 3], vertical_alignment="center")
        with col_btn:
            if st.button("🔄 Tính toán lại toàn bộ 180 ảnh", width="stretch"):
                st.session_state.benchmark_rows = run_full_benchmark(databases)
        with col_note:
            st.caption(
                "Mặc định nạp nhanh kết quả từ `outputs/comparison_report.csv` (nếu đã chạy `main.py`). "
                "Bấm nút bên trái để chạy đánh giá trực tiếp."
            )

        rows = st.session_state.benchmark_rows
        if rows:
            best_row = max(rows, key=lambda r: float(r["Mean Precision@5 (%)"]))
            k1, k2, k3 = st.columns(3)
            k1.metric("Phương pháp tốt nhất (P@5)", best_row["Phương pháp"])
            k2.metric("Mean Precision@5 cao nhất", f"{best_row['Mean Precision@5 (%)']}%")
            k3.metric("Mean Precision@10 tương ứng", f"{best_row['Mean Precision@10 (%)']}%")

            st.dataframe(rows, width="stretch", hide_index=True)

            ch1, ch2 = st.columns(2)
            with ch1:
                fig_p5 = create_benchmark_figure(
                    rows, "Mean Precision@5 (%)", "So sánh Mean Precision@5 giữa các phương pháp (%)"
                )
                st.pyplot(fig_p5, width="stretch")
                plt.close(fig_p5)
            with ch2:
                fig_p10 = create_benchmark_figure(
                    rows, "Mean Precision@10 (%)", "So sánh Mean Precision@10 giữa các phương pháp (%)"
                )
                st.pyplot(fig_p10, width="stretch")
                plt.close(fig_p10)
        else:
            st.info("Chưa có file `outputs/comparison_report.csv`. Hãy bấm nút **Tính toán lại toàn bộ 180 ảnh** ở trên.")


if __name__ == "__main__":
    main()
