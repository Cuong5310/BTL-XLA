import numpy as np


def compute_channel_histogram(
    channel: np.ndarray,
    num_bins: int,
    min_val: float,
    max_val: float,
    normalize: bool = True,
) -> np.ndarray:
    hist = np.zeros(num_bins, dtype=np.float64)
    flat = channel.ravel()

    bin_indices = ((flat - min_val) / (max_val - min_val) * num_bins).astype(np.int64)
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)

    for idx in bin_indices:
        hist[idx] += 1.0

    if normalize and flat.size > 0:
        hist = hist / flat.size

    return hist


def compute_rgb_histogram(
    img_rgb: np.ndarray,
    bins: tuple = (16, 16, 16),
    normalize: bool = True,
) -> tuple:
    hist_r = compute_channel_histogram(img_rgb[:, :, 0], bins[0], 0.0, 255.0, normalize)
    hist_g = compute_channel_histogram(img_rgb[:, :, 1], bins[1], 0.0, 255.0, normalize)
    hist_b = compute_channel_histogram(img_rgb[:, :, 2], bins[2], 0.0, 255.0, normalize)
    return hist_r, hist_g, hist_b


def compute_hsv_histogram(
    img_hsv: np.ndarray,
    bins: tuple = (16, 8, 8),
    normalize: bool = True,
) -> tuple:
    hist_h = compute_channel_histogram(img_hsv[:, :, 0], bins[0], 0.0, 360.0, normalize)
    hist_s = compute_channel_histogram(img_hsv[:, :, 1], bins[1], 0.0, 1.0, normalize)
    hist_v = compute_channel_histogram(img_hsv[:, :, 2], bins[2], 0.0, 1.0, normalize)
    return hist_h, hist_s, hist_v


def combine_histograms(hists: tuple, normalize: bool = True) -> np.ndarray:
    combined = np.concatenate(hists)
    if normalize:
        total = combined.sum()
        if total > 0:
            combined = combined / total
    return combined


if __name__ == "__main__":
    from color_space import rgb_to_hsv
    from io_utils import load_dataset, load_image

    data = load_dataset("dataset")
    if data:
        sample_path, sample_label = data[0]
        img_rgb = load_image(sample_path, size=(128, 128))
        img_hsv = rgb_to_hsv(img_rgb)

        hist_r, hist_g, hist_b = compute_rgb_histogram(img_rgb, bins=(16, 16, 16))
        rgb_vec = combine_histograms((hist_r, hist_g, hist_b))

        hist_h, hist_s, hist_v = compute_hsv_histogram(img_hsv, bins=(16, 8, 8))
        hsv_vec = combine_histograms((hist_h, hist_s, hist_v))

        print(f"--- Kiểm tra Histogram trên ảnh: {sample_path} ({sample_label}) ---")
        print(f"RGB - Số bin từng kênh: ({len(hist_r)}, {len(hist_g)}, {len(hist_b)})")
        print(f"RGB - Tổng xác suất R/G/B: {hist_r.sum():.4f} / {hist_g.sum():.4f} / {hist_b.sum():.4f}")
        print(f"RGB - Vector ghép: độ dài={len(rgb_vec)}, tổng={rgb_vec.sum():.4f}")

        print(f"\nHSV - Số bin từng kênh: ({len(hist_h)}, {len(hist_s)}, {len(hist_v)})")
        print(f"HSV - Tổng xác suất H/S/V: {hist_h.sum():.4f} / {hist_s.sum():.4f} / {hist_v.sum():.4f}")
        print(f"HSV - Vector ghép: độ dài={len(hsv_vec)}, tổng={hsv_vec.sum():.4f}")

        dominant_h_bin = int(np.argmax(hist_h))
        angle_start = dominant_h_bin * (360.0 / len(hist_h))
        angle_end = (dominant_h_bin + 1) * (360.0 / len(hist_h))
        print(f"\nBin màu H chiếm nhiều nhất: bin #{dominant_h_bin} ({angle_start:.1f}° - {angle_end:.1f}°), tỉ lệ {hist_h[dominant_h_bin] * 100:.2f}%")