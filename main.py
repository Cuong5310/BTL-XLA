import csv
import os

from src.io_utils import load_dataset
from src.ranking import (
    build_feature_database,
    evaluate_method,
    precision_at_k,
    rank_images,
)
from src.visualizer import (
    plot_image_histograms,
    plot_method_comparison,
    plot_retrieval_results,
)


def save_csv_report(rows: list, filepath: str) -> None:
    folder = os.path.dirname(filepath)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(filepath, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Phương pháp", "Đặc trưng", "Hệ màu", "Phép đo", "Mean Precision@5 (%)", "Mean Precision@10 (%)"])
        for r in rows:
            writer.writerow([
                r["name"],
                r["feature"],
                r["color_space"],
                r["metric"],
                f"{r['p5'] * 100:.2f}",
                f"{r['p10'] * 100:.2f}",
            ])


def find_illustrative_query_index(db_hist_hsv: list, db_mom_hsv: list) -> int:
    best_idx = 0
    best_gap = -1.0
    for i in range(len(db_hist_hsv)):
        q_path, q_label, q_hist = db_hist_hsv[i]
        _, _, q_mom = db_mom_hsv[i]

        top5_bhat = rank_images(q_hist, db_hist_hsv, metric="bhattacharyya", top_k=5, exclude_path=q_path)
        top5_mom = rank_images(q_mom, db_mom_hsv, metric="euclidean", top_k=5, exclude_path=q_path)

        p_bhat = precision_at_k(q_label, top5_bhat)
        p_mom = precision_at_k(q_label, top5_mom)
        gap = p_bhat - p_mom

        if p_bhat >= 0.8 and gap > best_gap:
            best_gap = gap
            best_idx = i
    return best_idx


def main() -> None:
    dataset = load_dataset("dataset")
    print(f"Đã nạp {len(dataset)} ảnh từ thư mục dataset/.\n")

    print("Đang trích xuất đặc trưng cho toàn bộ kho ảnh...")
    db_hist_rgb = build_feature_database(dataset, feature_type="histogram", color_space="rgb")
    db_hist_hsv = build_feature_database(dataset, feature_type="histogram", color_space="hsv")
    db_mom_rgb = build_feature_database(dataset, feature_type="moments", color_space="rgb")
    db_mom_hsv = build_feature_database(dataset, feature_type="moments", color_space="hsv")

    experiments = [
        ("RGB Hist - Euclidean", "Histogram", "RGB", "euclidean", db_hist_rgb),
        ("RGB Hist - Chi-Square", "Histogram", "RGB", "chi_square", db_hist_rgb),
        ("RGB Hist - Bhattacharyya", "Histogram", "RGB", "bhattacharyya", db_hist_rgb),
        ("RGB Hist - Intersection", "Histogram", "RGB", "intersection", db_hist_rgb),
        ("HSV Hist - Euclidean", "Histogram", "HSV", "euclidean", db_hist_hsv),
        ("HSV Hist - Chi-Square", "Histogram", "HSV", "chi_square", db_hist_hsv),
        ("HSV Hist - Bhattacharyya", "Histogram", "HSV", "bhattacharyya", db_hist_hsv),
        ("HSV Hist - Intersection", "Histogram", "HSV", "intersection", db_hist_hsv),
        ("RGB Moments - Euclidean", "Color Moments", "RGB", "euclidean", db_mom_rgb),
        ("HSV Moments - Euclidean", "Color Moments", "HSV", "euclidean", db_mom_hsv),
    ]

    rows = []
    results_p5 = {}
    results_p10 = {}

    print("\n" + "=" * 78)
    print(f"{'Phương pháp':<28} | {'Mean Precision@5':<20} | {'Mean Precision@10':<20}")
    print("-" * 78)

    for name, feat, cs, metric, db in experiments:
        p5 = evaluate_method(db, metric=metric, top_k=5)
        p10 = evaluate_method(db, metric=metric, top_k=10)
        rows.append({
            "name": name,
            "feature": feat,
            "color_space": cs,
            "metric": metric,
            "p5": p5,
            "p10": p10,
        })
        results_p5[name] = p5
        results_p10[name] = p10
        print(f"{name:<28} | {p5 * 100:>18.2f}% | {p10 * 100:>18.2f}%")

    print("=" * 78)

    save_csv_report(rows, "outputs/comparison_report.csv")
    plot_method_comparison(
        results_p5,
        title="So sánh độ chính xác Mean Precision@5 giữa các phương pháp (%)",
        save_path="outputs/comparison_p5.png",
    )
    plot_method_comparison(
        results_p10,
        title="So sánh độ chính xác Mean Precision@10 giữa các phương pháp (%)",
        save_path="outputs/comparison_p10.png",
    )

    sample_idx = find_illustrative_query_index(db_hist_hsv, db_mom_hsv)
    q_path, q_label, q_hist_hsv = db_hist_hsv[sample_idx]
    _, _, q_mom_hsv = db_mom_hsv[sample_idx]

    plot_image_histograms(q_path, save_path="outputs/sample_histogram.png")

    top5_bhat = rank_images(q_hist_hsv, db_hist_hsv, metric="bhattacharyya", top_k=5, exclude_path=q_path)
    plot_retrieval_results(
        q_path,
        q_label,
        top5_bhat,
        title="Top-5: HSV Histogram + Bhattacharyya",
        save_path="outputs/sample_top5_hsv_bhattacharyya.png",
    )

    top5_euclid = rank_images(q_hist_hsv, db_hist_hsv, metric="euclidean", top_k=5, exclude_path=q_path)
    plot_retrieval_results(
        q_path,
        q_label,
        top5_euclid,
        title="Top-5: HSV Histogram + Euclidean",
        save_path="outputs/sample_top5_hsv_euclidean.png",
    )

    top5_mom = rank_images(q_mom_hsv, db_mom_hsv, metric="euclidean", top_k=5, exclude_path=q_path)
    plot_retrieval_results(
        q_path,
        q_label,
        top5_mom,
        title="Top-5: HSV Color Moments + Euclidean",
        save_path="outputs/sample_top5_moments_euclidean.png",
    )

    print(f"\nĐã xuất báo cáo CSV và toàn bộ hình ảnh minh họa (ảnh mẫu: {q_path}) vào thư mục outputs/.")


if __name__ == "__main__":
    main()