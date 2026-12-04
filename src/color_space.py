import numpy as np


def rgb_to_hsv(img_rgb: np.ndarray) -> np.ndarray:
    rgb = img_rgb.astype(np.float64) / 255.0
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = c_max - c_min

    h = np.zeros_like(c_max)
    s = np.zeros_like(c_max)
    v = c_max

    non_zero_max = c_max != 0
    s[non_zero_max] = delta[non_zero_max] / c_max[non_zero_max]

    non_zero_delta = delta != 0
    mask_r = non_zero_delta & (c_max == r)
    mask_g = non_zero_delta & (c_max == g) & (~mask_r)
    mask_b = non_zero_delta & (~mask_r) & (~mask_g)

    h[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0)
    h[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0)
    h[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0)
    h = np.mod(h, 360.0)

    return np.stack([h, s, v], axis=-1)


if __name__ == "__main__":
    from io_utils import load_dataset, load_image

    test_colors = {
        "Đỏ thuần": [255, 0, 0],
        "Xanh lá ": [0, 255, 0],
        "Xanh dương": [0, 0, 255],
        "Vàng    ": [255, 255, 0],
        "Đen     ": [0, 0, 0],
        "Trắng   ": [255, 255, 255],
    }

    print("--- Kiểm tra trên các màu cơ bản ---")
    for name, rgb_val in test_colors.items():
        pixel = np.array([[rgb_val]], dtype=np.float64)
        hsv_val = rgb_to_hsv(pixel)[0, 0]
        print(f"{name} RGB={rgb_val} -> HSV=[H={hsv_val[0]:.1f}, S={hsv_val[1]:.2f}, V={hsv_val[2]:.2f}]")

    data = load_dataset("dataset")
    if data:
        sample_path, _ = data[0]
        img_rgb = load_image(sample_path, size=(128, 128))
        img_hsv = rgb_to_hsv(img_rgb)

        print(f"\n--- Kiểm tra trên ảnh thật ({sample_path}) ---")
        print(f"Kích thước HSV: {img_hsv.shape}")
        print(f"Kênh H (Min/Max): {img_hsv[:, :, 0].min():.2f} / {img_hsv[:, :, 0].max():.2f}")
        print(f"Kênh S (Min/Max): {img_hsv[:, :, 1].min():.2f} / {img_hsv[:, :, 1].max():.2f}")
        print(f"Kênh V (Min/Max): {img_hsv[:, :, 2].min():.2f} / {img_hsv[:, :, 2].max():.2f}")
        print(f"Pixel [0,0] RGB: {img_rgb[0, 0]}")
        print(f"Pixel [0,0] HSV: {np.round(img_hsv[0, 0], 4)}")