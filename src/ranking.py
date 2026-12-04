import numpy as np

try:
    from src.distances import compute_distance
    from src.features import extract_color_moments, extract_histogram_feature
    from src.io_utils import load_dataset, load_image
except ImportError:
    from distances import compute_distance
    from features import extract_color_moments, extract_histogram_feature
    from io_utils import load_dataset, load_image


def merge_sort(items: list) -> list:
    if len(items) <= 1:
        return items

    mid = len(items) // 2
    left = merge_sort(items[:mid])
    right = merge_sort(items[mid:])

    merged = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if left[i][0] <= right[j][0]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def build_feature_database(
    dataset: list,
    feature_type: str = "histogram",
    color_space: str = "hsv",
    image_size: tuple = (128, 128),
) -> list:
    database = []
    ft = feature_type.lower()

    for image_path, label in dataset:
        img_rgb = load_image(image_path, size=image_size)
        if ft == "histogram":
            vec = extract_histogram_feature(img_rgb, color_space=color_space)
        elif ft == "moments":
            vec = extract_color_moments(img_rgb, color_space=color_space)
        else:
            raise ValueError(f"Loại đặc trưng không hợp lệ: {feature_type}")
        database.append((image_path, label, vec))

    return database


def rank_images(
    query_vec: np.ndarray,
    database: list,
    metric: str = "bhattacharyya",
    top_k: int = 5,
    exclude_path: str = None,
) -> list:
    distances = []
    for image_path, label, vec in database:
        if exclude_path is not None and image_path == exclude_path:
            continue
        dist = compute_distance(query_vec, vec, metric=metric)
        distances.append((dist, image_path, label))

    ranked = merge_sort(distances)
    return ranked[:top_k]


def precision_at_k(query_label: str, top_k_results: list) -> float:
    if not top_k_results:
        return 0.0
    correct = sum(1 for _, _, label in top_k_results if label == query_label)
    return correct / len(top_k_results)


def evaluate_method(
    database: list,
    metric: str = "bhattacharyya",
    top_k: int = 5,
) -> float:
    if not database:
        return 0.0
    total_precision = 0.0
    for image_path, label, vec in database:
        top_k_results = rank_images(
            vec,
            database,
            metric=metric,
            top_k=top_k,
            exclude_path=image_path,
        )
        total_precision += precision_at_k(label, top_k_results)
    return total_precision / len(database)


if __name__ == "__main__":
    data = load_dataset("dataset")
    print(f"Đang trích xuất đặc trưng Histogram HSV cho {len(data)} ảnh...")
    db_hsv = build_feature_database(data, feature_type="histogram", color_space="hsv")

    query_path, query_label, query_vec = db_hsv[0]
    top5 = rank_images(query_vec, db_hsv, metric="bhattacharyya", top_k=5, exclude_path=query_path)

    print(f"\n--- Top-5 ảnh giống nhất với: {query_path} ({query_label}) [Bhattacharyya] ---")
    for rank, (dist, path, label) in enumerate(top5, start=1):
        status = "ĐÚNG" if label == query_label else "SAI"
        print(f"  #{rank}: dist={dist:.4f} | {label:<22} | {path} [{status}]")
    print(f"Precision@5 của ảnh mẫu này: {precision_at_k(query_label, top5) * 100:.2f}%")

    print("\n--- Đánh giá trung bình trên toàn bộ 180 ảnh (Mean Precision@5 - Histogram HSV) ---")
    for m in ["euclidean", "chi_square", "bhattacharyya", "intersection"]:
        mp5 = evaluate_method(db_hsv, metric=m, top_k=5)
        print(f"  {m:<15}: {mp5 * 100:.2f}%")