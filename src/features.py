import numpy as np

try:
    from src.color_space import rgb_to_hsv
    from src.histogram import (
        combine_histograms,
        compute_hsv_histogram,
        compute_rgb_histogram,
    )
except ImportError:
    from color_space import rgb_to_hsv
    from histogram import (
        combine_histograms,
        compute_hsv_histogram,
        compute_rgb_histogram,
    )


def extract_histogram_feature(
    img_rgb: np.ndarray,
    color_space: str = "hsv",
    bins: tuple = None,
) -> np.ndarray:
    cs = color_space.lower()
    if cs == "rgb":
        rgb_bins = bins if bins is not None else (16, 16, 16)
        hists = compute_rgb_histogram(img_rgb, bins=rgb_bins, normalize=True)
        return combine_histograms(hists, normalize=True)
    if cs == "hsv":
        hsv_bins = bins if bins is not None else (16, 8, 8)
        img_hsv = rgb_to_hsv(img_rgb)
        hists = compute_hsv_histogram(img_hsv, bins=hsv_bins, normalize=True)
        return combine_histograms(hists, normalize=True)
    raise ValueError(f"Không gian màu không hợp lệ: {color_space}")


def compute_channel_moments(channel: np.ndarray) -> tuple:
    flat = channel.ravel()
    n = flat.size
    if n == 0:
        return 0.0, 0.0, 0.0

    mean = float(np.sum(flat) / n)
    diff = flat - mean
    std = float(np.sqrt(np.sum(diff ** 2) / n))
    third_moment = float(np.sum(diff ** 3) / n)
    skew = float(np.cbrt(third_moment))
    return mean, std, skew


def extract_color_moments(
    img_rgb: np.ndarray,
    color_space: str = "hsv",
) -> np.ndarray:
    cs = color_space.lower()
    if cs == "rgb":
        img = img_rgb.astype(np.float64) / 255.0
    elif cs == "hsv":
        img = rgb_to_hsv(img_rgb).copy()
        img[:, :, 0] = img[:, :, 0] / 360.0
    else:
        raise ValueError(f"Không gian màu không hợp lệ: {color_space}")

    moments = []
    for c in range(3):
        mean, std, skew = compute_channel_moments(img[:, :, c])
        moments.extend([mean, std, skew])

    return np.array(moments, dtype=np.float64)


if __name__ == "__main__":
    from io_utils import load_dataset, load_image

    data = load_dataset("dataset")
    if data:
        sample_path, sample_label = data[0]
        img_rgb = load_image(sample_path, size=(128, 128))

        hist_rgb = extract_histogram_feature(img_rgb, color_space="rgb")
        hist_hsv = extract_histogram_feature(img_rgb, color_space="hsv")
        moments_rgb = extract_color_moments(img_rgb, color_space="rgb")
        moments_hsv = extract_color_moments(img_rgb, color_space="hsv")

        print(f"--- Kiểm tra Vector đặc trưng trên ảnh: {sample_path} ({sample_label}) ---")
        print(f"Histogram RGB: độ dài={len(hist_rgb)}, tổng={hist_rgb.sum():.4f}")
        print(f"Histogram HSV: độ dài={len(hist_hsv)}, tổng={hist_hsv.sum():.4f}")
        print(f"\nColor Moments RGB (9 giá trị): {np.round(moments_rgb, 4)}")
        print(f"Color Moments HSV (9 giá trị): {np.round(moments_hsv, 4)}")