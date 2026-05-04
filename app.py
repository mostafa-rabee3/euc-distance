import os
import struct
import sys
import numpy as np
from PIL import Image, ImageOps

DATA_ROOT = "./data"
RAW_EMNIST_DIR = os.path.join(DATA_ROOT, "EMNIST", "raw")
CACHE_PATH = os.path.join(DATA_ROOT, "emnist_uppercase_knn_cache.npz")
PREVIEW_PATH = "processed_input.png"
CACHE_VERSION = 1
MAX_SAMPLES_PER_CLASS = 800
K_NEIGHBORS = 5
CLASS_SCORE_NEIGHBORS = 3
IMAGE_SIZE = 28
GLYPH_SIZE = 20
ZONE_GRID = 4
PIXEL_FEATURE_WEIGHT = 1.0
PROJECTION_FEATURE_WEIGHT = 2.0
ZONE_FEATURE_WEIGHT = 3.0
LETTER_LABELS = range(1, 27)
BYCLASS_UPPERCASE_LABELS = range(10, 36)
BYCLASS_TO_LETTER_OFFSET = 9


def euclidean_distance_batch(query_vector, matrix):
    diff = matrix - query_vector
    return np.sqrt(np.sum(diff * diff, axis=1))


def emnist_to_upright(arr):
    return np.fliplr(np.rot90(arr, -1))


def center_by_mass(arr):
    ys, xs = np.nonzero(arr > 0)
    if len(xs) == 0:
        return arr

    weights = arr[ys, xs]
    cy = np.sum(ys * weights) / np.sum(weights)
    cx = np.sum(xs * weights) / np.sum(weights)

    target_y = arr.shape[0] / 2.0
    target_x = arr.shape[1] / 2.0

    shift_y = int(round(target_y - cy))
    shift_x = int(round(target_x - cx))

    shifted = np.roll(arr, shift_y, axis=0)
    shifted = np.roll(shifted, shift_x, axis=1)

    if shift_y > 0:
        shifted[:shift_y, :] = 0
    elif shift_y < 0:
        shifted[shift_y:, :] = 0

    if shift_x > 0:
        shifted[:, :shift_x] = 0
    elif shift_x < 0:
        shifted[:, shift_x:] = 0

    return shifted


def fit_to_canvas(arr, canvas_size=IMAGE_SIZE, glyph_size=GLYPH_SIZE):
    coords = np.argwhere(arr > 0)
    if coords.size == 0:
        raise ValueError("No handwriting detected in the image.")

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = arr[y0:y1, x0:x1]

    cropped_img = Image.fromarray((cropped * 255).astype(np.uint8))
    w, h = cropped_img.size

    if w > h:
        new_w = glyph_size
        new_h = max(1, int(round(h * glyph_size / w)))
    else:
        new_h = glyph_size
        new_w = max(1, int(round(w * glyph_size / h)))

    resized = cropped_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (canvas_size, canvas_size), 0)
    paste_x = (canvas_size - new_w) // 2
    paste_y = (canvas_size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))

    arr = np.array(canvas).astype(np.float32) / 255.0
    return center_by_mass(arr)


def foreground_from_background(img):
    arr = np.array(img).astype(np.float32)
    border = np.concatenate((arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]))
    background = float(np.median(border))

    # Works for both dark ink on light paper and light ink on dark canvases.
    foreground = np.abs(arr - background)
    noise_floor = max(20.0, foreground.max() * 0.12)
    foreground[foreground < noise_floor] = 0

    if foreground.max() > 0:
        foreground /= foreground.max()

    return foreground


def normalize_letter_array(arr):
    arr = fit_to_canvas(arr)
    return center_by_mass(arr)


def normalize_feature_vector(features):
    norm = np.linalg.norm(features)
    if norm == 0:
        return features.astype(np.float32)
    return (features / norm).astype(np.float32)


def extract_shape_features(arr):
    pixels = arr.flatten() * PIXEL_FEATURE_WEIGHT
    rows = arr.mean(axis=1) * PROJECTION_FEATURE_WEIGHT
    cols = arr.mean(axis=0) * PROJECTION_FEATURE_WEIGHT

    zones = []
    for row_block in np.array_split(arr, ZONE_GRID, axis=0):
        for block in np.array_split(row_block, ZONE_GRID, axis=1):
            zones.append(block.mean())
    zones = np.array(zones, dtype=np.float32) * ZONE_FEATURE_WEIGHT

    features = np.concatenate((pixels, rows, cols, zones))
    return normalize_feature_vector(features)


def is_normalized_canvas(arr):
    if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
        return False

    coords = np.argwhere(arr > 0.05)
    if coords.size == 0:
        return False

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return x0 >= 2 and y0 >= 2 and x1 <= IMAGE_SIZE - 2 and y1 <= IMAGE_SIZE - 2


def composite_on_detected_background(img):
    alpha = np.array(img.getchannel("A"))
    if alpha.min() == 255:
        return img.convert("L")

    rgb = img.convert("RGB")
    visible = np.array(rgb)[alpha > 0]
    if visible.size == 0:
        return Image.new("L", img.size, 255)

    visible_gray = np.array(rgb.convert("L"))[alpha > 0]
    background = 0 if np.median(visible_gray) > 127 else 255
    bg = Image.new("RGBA", img.size, (background, background, background, 255))
    return Image.alpha_composite(bg, img).convert("L")


def preprocess_user_image(path, save_preview=True):
    img = Image.open(path).convert("RGBA")

    img = composite_on_detected_background(img)
    img = ImageOps.autocontrast(img)
    arr = foreground_from_background(img)

    coords = np.argwhere(arr > 0)
    if coords.size == 0:
        raise ValueError("No handwriting detected in the image.")

    if is_normalized_canvas(arr):
        arr = center_by_mass(arr)
    else:
        arr = normalize_letter_array(arr)

    if save_preview and os.path.abspath(path) != os.path.abspath(PREVIEW_PATH):
        preview = Image.fromarray((arr * 255).astype(np.uint8))
        preview.save(PREVIEW_PATH)

    return extract_shape_features(arr)


def read_idx_images(path):
    with open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file.")
        data = np.frombuffer(f.read(), dtype=np.uint8)

    expected = count * rows * cols
    if data.size != expected:
        raise ValueError(f"{path} is incomplete: expected {expected} pixels, found {data.size}.")

    return data.reshape(count, rows, cols)


def read_idx_labels(path):
    with open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file.")
        data = np.frombuffer(f.read(), dtype=np.uint8)

    if data.size != count:
        raise ValueError(f"{path} is incomplete: expected {count} labels, found {data.size}.")

    return data


def load_emnist_uppercase_source():
    image_path = os.path.join(RAW_EMNIST_DIR, "emnist-byclass-train-images-idx3-ubyte")
    label_path = os.path.join(RAW_EMNIST_DIR, "emnist-byclass-train-labels-idx1-ubyte")

    if not os.path.exists(image_path) or not os.path.exists(label_path):
        raise FileNotFoundError(
            "EMNIST ByClass files were not found under data/EMNIST/raw. "
            "Expected emnist-byclass-train-images-idx3-ubyte and "
            "emnist-byclass-train-labels-idx1-ubyte."
        )

    print("Loading EMNIST ByClass uppercase files...")
    images = read_idx_images(image_path)
    labels = read_idx_labels(label_path)
    return images, labels


def prepare_reference_image(image):
    arr = image.astype(np.float32) / 255.0
    arr = emnist_to_upright(arr)
    arr = normalize_letter_array(arr)
    return extract_shape_features(arr)


def build_reference_set(images, source_labels, max_samples_per_class=MAX_SAMPLES_PER_CLASS):
    print("Building uppercase reference set from real EMNIST samples...")

    counts = {i: 0 for i in LETTER_LABELS}
    vectors = []
    reference_labels = []

    for img, source_label in zip(images, source_labels):
        source_label = int(source_label)
        if source_label not in BYCLASS_UPPERCASE_LABELS:
            continue

        label = source_label - BYCLASS_TO_LETTER_OFFSET
        if counts[label] >= max_samples_per_class:
            continue

        arr = prepare_reference_image(img)
        vectors.append(arr.flatten().astype(np.float32))
        reference_labels.append(label)
        counts[label] += 1

        if all(counts[i] >= max_samples_per_class for i in LETTER_LABELS):
            break

    X = np.stack(vectors)
    y = np.array(reference_labels, dtype=np.uint8)

    print(f"Reference set built: {len(y)} samples")
    return X, y


def load_or_build_reference_set(max_samples_per_class=MAX_SAMPLES_PER_CLASS):
    os.makedirs(DATA_ROOT, exist_ok=True)

    if os.path.exists(CACHE_PATH):
        cache = np.load(CACHE_PATH)
        cache_version = int(cache["cache_version"]) if "cache_version" in cache else 0
        if (
            cache_version == CACHE_VERSION
            and int(cache["max_samples_per_class"]) == max_samples_per_class
        ):
            print(f"Loaded cached reference set: {CACHE_PATH}")
            return cache["X"], cache["y"]

    images, labels = load_emnist_uppercase_source()
    X, y = build_reference_set(images, labels, max_samples_per_class)
    np.savez_compressed(
        CACHE_PATH,
        X=X,
        y=y,
        max_samples_per_class=np.array(max_samples_per_class),
        cache_version=np.array(CACHE_VERSION),
    )
    print(f"Saved reference cache: {CACHE_PATH}")
    return X, y


def label_to_char(label):
    return chr(label + 64)


def predict_knn(query_vector, X, y, k=K_NEIGHBORS):
    distances = euclidean_distance_batch(query_vector, X)
    k = min(k, len(y))
    nn_idx = np.argpartition(distances, k - 1)[:k]
    nn_idx = nn_idx[np.argsort(distances[nn_idx])]

    nn_labels = y[nn_idx]
    nn_distances = distances[nn_idx]

    class_best = {
        label: float(np.min(distances[y == label]))
        for label in LETTER_LABELS
        if np.any(y == label)
    }
    class_scores = {}
    for label in class_best:
        label_distances = distances[y == label]
        score_k = min(CLASS_SCORE_NEIGHBORS, len(label_distances))
        closest = np.partition(label_distances, score_k - 1)[:score_k]
        class_scores[label] = float(np.mean(closest))

    top3 = sorted(class_scores.items(), key=lambda x: x[1])[:3]
    predicted_label = top3[0][0]
    best_distance = class_scores[predicted_label]

    return predicted_label, best_distance, top3, list(zip(nn_labels, nn_distances))


def similarity_score(distance):
    max_dist = 1.1
    sim = max(0.0, 100.0 * (1.0 - distance / max_dist))
    return round(sim, 2)


def feedback_text(predicted_letter, similarity):
    if similarity >= 85:
        return f"Very strong match. This looks like '{predicted_letter}'."
    if similarity >= 70:
        return f"Good match. The system recognizes it as '{predicted_letter}'."
    if similarity >= 55:
        return f"Acceptable match. It is probably '{predicted_letter}', but not very clear."
    if similarity >= 40:
        return f"Weak match. It may be '{predicted_letter}', but the writing is ambiguous."
    return f"Very weak match. The system is not confident, though the nearest class is '{predicted_letter}'."


def print_result(path, X, y):
    query = preprocess_user_image(path, save_preview=True)

    pred_label, best_dist, _, _ = predict_knn(query, X, y, k=K_NEIGHBORS)
    pred_char = label_to_char(pred_label)
    sim = similarity_score(best_dist)
    feedback = feedback_text(pred_char, sim)

    print("\nRESULT")
    print("Predicted Letter:", pred_char)
    print("Euclidean Distance:", round(float(best_dist), 4))
    print("Similarity:", f"{sim}%")
    print("Feedback:", feedback)


def main():
    print("\nHandwriting Recognition with Euclidean Distance + EMNIST KNN\n")

    X, y = load_or_build_reference_set()

    if len(sys.argv) > 1:
        path = " ".join(sys.argv[1:]).strip().strip('"')
        if not os.path.exists(path):
            print("Image not found.")
            return
        try:
            print_result(path, X, y)
        except Exception as e:
            print("Error:", e)
        return

    while True:
        print("\nMenu")
        print("1 - Test handwriting image")
        print("2 - Exit")
        choice = input("Select option: ").strip()

        if choice == "1":
            path = input("Enter image path: ").strip().strip('"')

            if not os.path.exists(path):
                print("Image not found.")
                continue

            try:
                print_result(path, X, y)

            except Exception as e:
                print("Error:", e)

        elif choice == "2":
            print("Goodbye.")
            break
        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()
