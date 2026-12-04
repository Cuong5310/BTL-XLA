import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    from src.color_space import rgb_to_hsv
    from src.histogram import compute_hsv_histogram, compute_rgb_histogram
    from src.io_utils import load_image
except ImportError:
    from color_space import rgb_to_hsv
    from histogram import compute_hsv_histogram, compute_rgb_histogram
    from io_utils import load_image


def _ensure_dir(save_path: str) -> None:
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def plot_image_histograms(
    image_path: str,
    rgb_bins: tuple = (16, 16, 16),
    hsv_bins: tuple = (16, 8, 8),
    save_path: str = None,
    show: bool = False,
) -> None:
    img_rgb = load_image(image_path, size=(128, 128))
    img_hsv = rgb_to_hsv(img_rgb)

    hist_r, hist_g, hist_b = compute_rgb_histogram(img_rgb, bins=rgb_bins, normalize=True)
    hist_h, hist_s, hist_v = compute_hsv_histogram(img_hsv, bins=hsv_bins, normalize=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    with Image.open(image_path) as orig:
        axes[0].imshow(orig.convert("RGB"))
    axes[0].set_title(f"Ảnh gốc\n{os.path.basename(image_path)}")
    axes[0].axis("off")

    axes[1].plot(hist_r, color="red", marker="o", markersize=3, label="Red (R)")
    axes[1].plot(hist_g, color="green", marker="o", markersize=3, label="Green (G)")
    axes[1].plot(hist_b, color="blue", marker="o", markersize=3, label="Blue (B)")
    axes[1].set_title("Histogram không gian màu RGB")
    axes[1].set_xlabel("Bin")
    axes[1].set_ylabel("Tỉ lệ chuẩn hóa")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(hist_h, color="darkorange", marker="o", markersize=3, label="Hue (H)")
    axes[2].plot(hist_s, color="teal", marker="s", markersize=3, label="Saturation (S)")
    axes[2].plot(hist_v, color="dimgray", marker="^", markersize=3, label="Value (V)")
    axes[2].set_title("Histogram không gian màu HSV")
    axes[2].set_xlabel("Bin")
    axes[2].set_ylabel("Tỉ lệ chuẩn hóa")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_retrieval_results(
    query_path: str,
    query_label: str,
    top_k_results: list,
    title: str = "Kết quả xếp hạng ảnh tương đồng",
    save_path: str = None,
    show: bool = False,
) -> None:
    total_cols = 1 + len(top_k_results)
    fig, axes = plt.subplots(1, total_cols, figsize=(3.2 * total_cols, 3.8))

    with Image.open(query_path) as q_img:
        axes[0].imshow(q_img.convert("RGB"))
    axes[0].set_title(f"ẢNH MẪU (Query)\n{query_label}", color="navy", fontweight="bold", fontsize=10)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for spine in axes[0].spines.values():
        spine.set_edgecolor("navy")
        spine.set_linewidth(2.5)

    for idx, (dist, path, label) in enumerate(top_k_results, start=1):
        with Image.open(path) as res_img:
            axes[idx].imshow(res_img.convert("RGB"))
        is_correct = label == query_label
        color = "green" if is_correct else "crimson"
        tag = "ĐÚNG" if is_correct else "SAI"
        axes[idx].set_title(
            f"#{idx} | dist={dist:.4f}\n{label} [{tag}]",
            color=color,
            fontsize=9,
        )
        axes[idx].set_xticks([])
        axes[idx].set_yticks([])
        for spine in axes[idx].spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.0)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_method_comparison(
    results: dict,
    title: str = "So sánh độ chính xác Mean Precision@K (%)",
    save_path: str = None,
    show: bool = False,
) -> None:
    names = list(results.keys())
    values = [results[k] * 100.0 for k in names]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.4), 5))
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(names)))
    bars = ax.bar(names, values, color=colors, edgecolor="black", linewidth=0.7)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.0,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_ylabel("Mean Precision@K (%)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, min(100, max(values) + 12))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    from io_utils import load_dataset
    from ranking import build_feature_database, evaluate_method, rank_images

    data = load_dataset("dataset")
    db_hsv = build_feature_database(data, feature_type="histogram", color_space="hsv")

    query_path, query_label, query_vec = db_hsv[0]
    plot_image_histograms(query_path, save_path="outputs/demo_histogram.png")

    top5 = rank_images(query_vec, db_hsv, metric="bhattacharyya", top_k=5, exclude_path=query_path)
    plot_retrieval_results(
        query_path,
        query_label,
        top5,
        title="Demo Top-5 (HSV Histogram - Bhattacharyya)",
        save_path="outputs/demo_top5.png",
    )

    scores = {}
    for m in ["euclidean", "chi_square", "bhattacharyya", "intersection"]:
        scores[f"HSV-{m}"] = evaluate_method(db_hsv, metric=m, top_k=5)
    plot_method_comparison(scores, title="So sánh Mean Precision@5 (HSV Histogram)", save_path="outputs/demo_comparison.png")

    print("Đã xuất thành công 3 hình ảnh vào thư mục outputs/:")
    print("  1. outputs/demo_histogram.png")
    print("  2. outputs/demo_top5.png")
    print("  3. outputs/demo_comparison.png")