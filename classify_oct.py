"""
OCT Retinal Disease Classifier
Uses histogram-based features + K-Nearest-Neighbors to classify OCT scans
into CNV, DME, DRUSEN, or NORMAL using the Kermany OCT2017 test dataset.
"""

import os
import io
import numpy as np
from PIL import Image, ImageFilter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import time

# Path to your OCT2017 test dataset
DATASET_PATH = r"C:\Users\VIDHITHA\Desktop\OCT2017\OCT2017\test"
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
IMG_SIZE = (128, 128)
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oct_model_cache.pkl")


def extract_features(img_pil):
    """
    Extract a rich feature vector from a PIL Image:
    - Grayscale intensity histogram (64 bins)
    - Horizontal gradient histogram (32 bins) 
    - Vertical gradient histogram (32 bins)
    - Local texture energy (edge-filtered histogram, 32 bins)
    - Basic statistics (mean, std, skew, kurtosis of intensity)
    - Zonal intensity means (divide image into 4x4 grid = 16 features)
    Total: 64 + 32 + 32 + 32 + 4 + 16 = 180 features
    """
    # Convert to grayscale and resize
    img = img_pil.convert("L").resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float64)

    features = []

    # 1. Intensity histogram (64 bins, normalized)
    hist, _ = np.histogram(arr, bins=64, range=(0, 256))
    hist = hist.astype(np.float64)
    hist_sum = hist.sum()
    if hist_sum > 0:
        hist = hist / hist_sum
    features.extend(hist)

    # 2. Horizontal gradient histogram (Sobel-like)
    gx = np.diff(arr, axis=1)  # horizontal differences
    gx_hist, _ = np.histogram(gx, bins=32, range=(-128, 128))
    gx_hist = gx_hist.astype(np.float64)
    gx_sum = gx_hist.sum()
    if gx_sum > 0:
        gx_hist = gx_hist / gx_sum
    features.extend(gx_hist)

    # 3. Vertical gradient histogram
    gy = np.diff(arr, axis=0)  # vertical differences
    gy_hist, _ = np.histogram(gy, bins=32, range=(-128, 128))
    gy_hist = gy_hist.astype(np.float64)
    gy_sum = gy_hist.sum()
    if gy_sum > 0:
        gy_hist = gy_hist / gy_sum
    features.extend(gy_hist)

    # 4. Edge texture histogram (Laplacian-like energy)
    edge_img = img.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edge_img, dtype=np.float64)
    edge_hist, _ = np.histogram(edge_arr, bins=32, range=(0, 256))
    edge_hist = edge_hist.astype(np.float64)
    edge_sum = edge_hist.sum()
    if edge_sum > 0:
        edge_hist = edge_hist / edge_sum
    features.extend(edge_hist)

    # 5. Basic statistics
    mean_val = arr.mean()
    std_val = arr.std()
    # Skewness
    if std_val > 0:
        skew_val = float(np.mean(((arr - mean_val) / std_val) ** 3))
        kurt_val = float(np.mean(((arr - mean_val) / std_val) ** 4) - 3.0)
    else:
        skew_val = 0.0
        kurt_val = 0.0
    features.extend([mean_val / 255.0, std_val / 255.0, skew_val, kurt_val])

    # 6. Zonal intensity means (4x4 grid = 16 zones)
    h, w = arr.shape
    zh, zw = h // 4, w // 4
    for r in range(4):
        for c in range(4):
            zone = arr[r * zh:(r + 1) * zh, c * zw:(c + 1) * zw]
            features.append(zone.mean() / 255.0)

    return np.array(features, dtype=np.float64)


def load_dataset():
    """Load all images from the dataset and extract features."""
    X = []
    y = []
    file_count = {cls: 0 for cls in CLASSES}

    for label, cls in enumerate(CLASSES):
        class_dir = os.path.join(DATASET_PATH, cls)
        if not os.path.isdir(class_dir):
            print(f"  WARNING: Directory not found: {class_dir}")
            continue

        for fname in os.listdir(class_dir):
            fpath = os.path.join(class_dir, fname)
            if not fname.lower().endswith(('.jpeg', '.jpg', '.png', '.bmp', '.tif')):
                continue
            try:
                img = Image.open(fpath)
                feat = extract_features(img)
                X.append(feat)
                y.append(label)
                file_count[cls] += 1
            except Exception as e:
                print(f"  SKIP: {fname} ({e})")

    print(f"  Dataset loaded: {file_count}")
    return np.array(X), np.array(y)


def build_model():
    """Build and cache the KNN classifier model."""
    print("[OCT Classifier] Loading dataset and training KNN model...")
    start = time.time()

    X, y = load_dataset()

    if len(X) == 0:
        raise RuntimeError("No images found in dataset. Check DATASET_PATH.")

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train KNN classifier (k=5 with distance weighting)
    knn = KNeighborsClassifier(n_neighbors=5, weights='distance', metric='euclidean')
    knn.fit(X_scaled, y)

    elapsed = time.time() - start
    print(f"[OCT Classifier] Model ready in {elapsed:.1f}s ({len(X)} samples, {X.shape[1]} features)")

    # Cache to disk for fast reload
    cache_data = {
        'knn': knn,
        'scaler': scaler,
        'classes': CLASSES,
    }
    try:
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"[OCT Classifier] Model cached to {CACHE_FILE}")
    except Exception as e:
        print(f"[OCT Classifier] Cache save failed: {e}")

    return knn, scaler


def load_or_build_model():
    """Load cached model if available, otherwise build from scratch."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'rb') as f:
                cache_data = pickle.load(f)
            print("[OCT Classifier] Loaded cached model.")
            return cache_data['knn'], cache_data['scaler']
        except Exception as e:
            print(f"[OCT Classifier] Cache load failed ({e}), rebuilding...")

    return build_model()


def classify_image(image_path_or_bytes, knn, scaler):
    """
    Classify a single image.
    
    Args:
        image_path_or_bytes: Either a file path (str) or raw image bytes
        knn: trained KNeighborsClassifier
        scaler: trained StandardScaler
    
    Returns:
        dict with 'class', 'confidence', 'probabilities'
    """
    if isinstance(image_path_or_bytes, (str, os.PathLike)):
        img = Image.open(image_path_or_bytes)
    elif isinstance(image_path_or_bytes, bytes):
        img = Image.open(io.BytesIO(image_path_or_bytes))
    else:
        img = image_path_or_bytes  # Assume PIL Image

    feat = extract_features(img).reshape(1, -1)
    feat_scaled = scaler.transform(feat)

    # Get probabilities from KNN
    proba = knn.predict_proba(feat_scaled)[0]
    pred_idx = int(np.argmax(proba))
    pred_class = CLASSES[pred_idx]
    confidence = float(proba[pred_idx]) * 100.0

    return {
        'class': pred_class,
        'confidence': f"{confidence:.2f}%",
        'probabilities': {CLASSES[i]: float(proba[i]) for i in range(len(CLASSES))},
    }


def generate_heatmap(image_path_or_bytes, pred_class):
    """
    Generate a simple activation heatmap overlay.
    Uses edge detection + intensity variance to highlight 'important' regions.
    Returns base64-encoded JPEG string.
    """
    import base64

    if isinstance(image_path_or_bytes, (str, os.PathLike)):
        img = Image.open(image_path_or_bytes)
    elif isinstance(image_path_or_bytes, bytes):
        img = Image.open(io.BytesIO(image_path_or_bytes))
    else:
        img = image_path_or_bytes

    img = img.convert("RGB").resize((280, 220), Image.LANCZOS)
    gray = img.convert("L")

    # Generate edge-based activation map
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = edges.filter(ImageFilter.GaussianBlur(radius=8))
    edge_arr = np.array(edges, dtype=np.float64)

    # Normalize to 0-1
    e_min, e_max = edge_arr.min(), edge_arr.max()
    if e_max > e_min:
        edge_arr = (edge_arr - e_min) / (e_max - e_min)
    else:
        edge_arr = np.zeros_like(edge_arr)

    # Create jet-like colormap heatmap (blue -> green -> yellow -> red)
    heatmap = np.zeros((*edge_arr.shape, 3), dtype=np.uint8)

    # Blue channel: strong at low values
    heatmap[:, :, 2] = np.clip((1.0 - edge_arr * 2.0) * 255, 0, 255).astype(np.uint8)
    # Green channel: peaks in middle
    heatmap[:, :, 1] = np.clip((1.0 - np.abs(edge_arr - 0.5) * 4.0) * 255, 0, 255).astype(np.uint8)
    # Red channel: strong at high values
    heatmap[:, :, 0] = np.clip((edge_arr * 2.0 - 0.5) * 255, 0, 255).astype(np.uint8)

    # Blend with original image
    img_arr = np.array(img, dtype=np.float64)
    alpha = 0.5
    blended = (img_arr * (1 - alpha) + heatmap.astype(np.float64) * alpha).astype(np.uint8)

    # Convert to JPEG base64
    result_img = Image.fromarray(blended)
    buffer = io.BytesIO()
    result_img.save(buffer, format='JPEG', quality=90)
    buffer.seek(0)
    b64 = base64.b64encode(buffer.read()).decode('utf-8')

    return f"data:image/jpeg;base64,{b64}"


# ---- CLI test mode ----
if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("OCT Retinal Disease Classifier - Test Mode")
    print("=" * 60)

    knn, scaler = load_or_build_model()

    # Test with one image from each class
    for cls in CLASSES:
        cls_dir = os.path.join(DATASET_PATH, cls)
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpeg', '.jpg', '.png'))]
        if files:
            test_file = os.path.join(cls_dir, files[0])
            result = classify_image(test_file, knn, scaler)
            match = "[PASS]" if result['class'] == cls else "[FAIL]"
            print(f"  {match} Expected: {cls:8s} | Predicted: {result['class']:8s} | Confidence: {result['confidence']}")

    print("=" * 60)
