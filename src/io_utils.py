import os
import numpy as np
from PIL import Image

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def load_image(image_path: str, size: tuple = (128, 128)) -> np.ndarray:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if size is not None:
            img = img.resize(size, Image.Resampling.BILINEAR)
        img_array = np.asarray(img, dtype=np.float64)
    return img_array


def load_dataset(dataset_dir: str) -> list:
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {dataset_dir}")

    dataset = []
    for label in sorted(os.listdir(dataset_dir)):
        label_dir = os.path.join(dataset_dir, label)
        if not os.path.isdir(label_dir):
            continue

        for filename in sorted(os.listdir(label_dir)):
            if filename.lower().endswith(VALID_EXTENSIONS):
                image_path = os.path.join(label_dir, filename)
                dataset.append((image_path, label))

    return dataset


if __name__ == "__main__":
    data = load_dataset("dataset")
    print(f"Tổng số ảnh tìm thấy: {len(data)}")

    counts = {}
    for _, label in data:
        counts[label] = counts.get(label, 0) + 1
    print("Phân bố theo chủ đề:")
    for label, count in counts.items():
        print(f"  - {label}: {count} ảnh")

    if data:
        sample_path, sample_label = data[0]
        img = load_image(sample_path, size=(128, 128))
        print("\n--- Kiểm tra ảnh mẫu đầu tiên ---")
        print(f"Đường dẫn : {sample_path}")
        print(f"Nhãn      : {sample_label}")
        print(f"Kích thước: {img.shape}")
        print(f"Kiểu dữ liệu: {img.dtype}")
        print(f"Giá trị Min / Max: {img.min()} / {img.max()}")
        print(f"Pixel góc trên-trái [R, G, B]: {img[0, 0]}")