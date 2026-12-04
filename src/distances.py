import numpy as np


def euclidean_distance(p: np.ndarray, q: np.ndarray) -> float:
    diff = p - q
    return float(np.sqrt(np.sum(diff ** 2)))


def chi_square_distance(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    return float(0.5 * np.sum(((p - q) ** 2) / (p + q + eps)))


def bhattacharyya_distance(p: np.ndarray, q: np.ndarray) -> float:
    bc = float(np.sum(np.sqrt(np.maximum(p * q, 0.0))))
    return float(np.sqrt(max(1.0 - bc, 0.0)))


def histogram_intersection(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(np.minimum(p, q)))


def intersection_distance(p: np.ndarray, q: np.ndarray) -> float:
    return float(max(0.0, 1.0 - histogram_intersection(p, q)))


def compute_distance(p: np.ndarray, q: np.ndarray, metric: str = "bhattacharyya") -> float:
    m = metric.lower()
    if m == "euclidean":
        return euclidean_distance(p, q)
    if m == "chi_square":
        return chi_square_distance(p, q)
    if m == "bhattacharyya":
        return bhattacharyya_distance(p, q)
    if m == "intersection":
        return intersection_distance(p, q)
    raise ValueError(f"Phép đo khoảng cách không hợp lệ: {metric}")


if __name__ == "__main__":
    from features import extract_histogram_feature
    from io_utils import load_dataset, load_image

    data = load_dataset("dataset")
    if len(data) >= 61:
        path_a, label_a = data[0]
        path_b, label_b = data[1]
        path_c, label_c = data[60]

        vec_a = extract_histogram_feature(load_image(path_a), color_space="hsv")
        vec_b = extract_histogram_feature(load_image(path_b), color_space="hsv")
        vec_c = extract_histogram_feature(load_image(path_c), color_space="hsv")

        metrics = ["euclidean", "chi_square", "bhattacharyya", "intersection"]

        print(f"Ảnh A: {path_a} ({label_a})")
        print(f"Ảnh B: {path_b} ({label_b})")
        print(f"Ảnh C: {path_c} ({label_c})\n")

        print(f"{'Phép đo':<16} | {'A vs A (Giống hệt)':<18} | {'A vs B (Cùng nhóm)':<18} | {'A vs C (Khác nhóm)':<18}")
        print("-" * 78)
        for m in metrics:
            d_aa = compute_distance(vec_a, vec_a, metric=m)
            d_ab = compute_distance(vec_a, vec_b, metric=m)
            d_ac = compute_distance(vec_a, vec_c, metric=m)
            print(f"{m:<16} | {d_aa:<18.4f} | {d_ab:<18.4f} | {d_ac:<18.4f}")