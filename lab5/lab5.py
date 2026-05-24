import math as mt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram

import warnings
warnings.filterwarnings('ignore')


# =====================================================================
# GROUP 1 — Clustering of HW1 npm-react-releases dataset
# =====================================================================

# ---- 1.1 Data loading ----

def load_releases_dataset(path):
    """Load HW1 monthly release counts; add MonthIndex feature."""
    df = pd.read_csv(path)
    df['MonthIndex'] = (df['Year'] - df['Year'].min()) * 12 + (df['Month'] - 1)
    print(f'Loaded {len(df)} monthly records from {df["Year"].min()}-{df["Year"].max()}')
    print(f'Total releases: {df["ReleaseCount"].sum()}')
    return df


# ---- 1.2 KMeans + elbow + silhouette on monthly data ----

def kmeans_elbow(X, k_range=range(2, 11)):
    """Sweep k, return inertia and silhouette per k."""
    inertias, silhouettes = [], []
    print('--- KMeans elbow sweep ---')
    for k in k_range:
        km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=0).fit(X)
        inertias.append(km.inertia_)
        sil = silhouette_score(X, km.labels_)
        silhouettes.append(sil)
        print(f'  k={k}  inertia={km.inertia_:9.2f}  silhouette={sil:.4f}')
    return list(k_range), inertias, silhouettes


def plot_elbow(ks, inertias, silhouettes):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(ks, inertias, 'o-', color='steelblue', linewidth=2)
    axes[0].set_title('Elbow method: WCSS vs k')
    axes[0].set_xlabel('Number of clusters k')
    axes[0].set_ylabel('Inertia (WCSS)')
    axes[0].grid(True)

    axes[1].plot(ks, silhouettes, 'o-', color='coral', linewidth=2)
    axes[1].set_title('Silhouette score vs k')
    axes[1].set_xlabel('Number of clusters k')
    axes[1].set_ylabel('Silhouette score')
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('results/group1_elbow.png', dpi=150, bbox_inches='tight')
    plt.show()


def kmeans_run_and_plot(X, k_opt):
    km     = KMeans(n_clusters=k_opt, init='k-means++', n_init=10, random_state=0).fit(X)
    labels = km.labels_
    centers = km.cluster_centers_

    plt.figure(figsize=(11, 5))
    sc = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=55, alpha=0.8, edgecolors='k', linewidths=0.3)
    plt.scatter(centers[:, 0], centers[:, 1], c='black', s=220, marker='X', label='Centroids', edgecolors='white', linewidths=1.2)
    plt.title(f'k-Means clustering (k={k_opt}) — npm-react monthly releases')
    plt.xlabel('Month index (0 = Jan of the first year)')
    plt.ylabel('Release count')
    plt.colorbar(sc, label='Cluster id')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/group1_kmeans.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f'KMeans final  k={k_opt}  silhouette={silhouette_score(X, labels):.4f}')
    print('Cluster sizes:', np.bincount(labels))
    return labels


# ---- 1.3 Hierarchical clustering on yearly aggregates ----

def aggregate_yearly(df):
    """Aggregate monthly data to per-year feature vectors."""
    agg = df.groupby('Year').agg(
        ReleaseSum =('ReleaseCount', 'sum'),
        ReleaseMean=('ReleaseCount', 'mean'),
        ReleaseMax =('ReleaseCount', 'max'),
        ReleaseStd =('ReleaseCount', 'std'),
    ).fillna(0).reset_index()
    print('--- Yearly aggregates ---')
    print(agg.to_string(index=False))
    return agg


def hierarchical_clustering(agg, k=3):
    """Build dendrogram + AgglomerativeClustering on yearly features."""
    X = agg[['ReleaseSum', 'ReleaseMean', 'ReleaseMax', 'ReleaseStd']].values
    years = agg['Year'].astype(int).astype(str).tolist()

    # Dendrogram
    linked = linkage(X, method='ward')
    plt.figure(figsize=(11, 5))
    dendrogram(linked, labels=years, distance_sort='descending', show_leaf_counts=True)
    plt.title('Hierarchical clustering dendrogram — yearly aggregates (Ward linkage)')
    plt.xlabel('Year')
    plt.ylabel('Distance')
    plt.tight_layout()
    plt.savefig('results/group1_dendrogram.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Agglomerative clustering
    cluster = AgglomerativeClustering(n_clusters=k, linkage='ward').fit(X)
    agg = agg.copy()
    agg['Cluster'] = cluster.labels_

    cmap = plt.cm.viridis
    colors = [cmap(c / max(1, k - 1)) for c in cluster.labels_]

    plt.figure(figsize=(11, 5))
    plt.bar(agg['Year'].astype(int).astype(str), agg['ReleaseSum'], color=colors)
    plt.title(f'Hierarchical clustering result (k={k}) — yearly release totals')
    plt.xlabel('Year')
    plt.ylabel('Total releases per year')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/group1_hierarchy_bars.png', dpi=150, bbox_inches='tight')
    plt.show()

    print('--- Hierarchical cluster assignments ---')
    for c in sorted(set(cluster.labels_)):
        ys = agg.loc[agg['Cluster'] == c, 'Year'].astype(int).tolist()
        print(f'  Cluster {c}: years {ys}')
    return cluster.labels_


def group1_main(csv_path):
    print('\n=============== GROUP 1: Data Clustering ===============')
    df = load_releases_dataset(csv_path)
    X_monthly = df[['MonthIndex', 'ReleaseCount']].values.astype(np.float64)

    ks, inertias, silhouettes = kmeans_elbow(X_monthly)
    plot_elbow(ks, inertias, silhouettes)
    k_opt = ks[int(np.argmax(silhouettes))]
    print(f'Optimal k by silhouette: {k_opt}')

    kmeans_run_and_plot(X_monthly, k_opt)

    agg = aggregate_yearly(df)
    hierarchical_clustering(agg, k=3)


# =====================================================================
# GROUP 2 — Color-based image segmentation via k-means
# =====================================================================

# ---- 2.1 KMeans on pixels (BGR) ----

def segment_image_kmeans(img_rgb, K, attempts=10):
    """OpenCV k-means on flattened pixels; returns segmented image + centers."""
    pixels   = img_rgb.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    ret, label, center = cv2.kmeans(pixels, K, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
    center    = np.uint8(center)
    segmented = center[label.flatten()].reshape(img_rgb.shape)
    print(f'  K={K:2d}  compactness={ret:.0f}')
    return segmented, center


# ---- 2.2 Grid of segmentations for different K ----

def plot_segmentation_grid(img_rgb, K_list, save_name):
    n_panels = len(K_list) + 1
    rows = 2
    cols = mt.ceil(n_panels / rows)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    axes = axes.flatten()

    axes[0].imshow(img_rgb)
    axes[0].set_title('Original (after blur)')
    axes[0].axis('off')

    palettes = {}
    for idx, K in enumerate(K_list, start=1):
        seg, centers = segment_image_kmeans(img_rgb, K)
        axes[idx].imshow(seg)
        axes[idx].set_title(f'k-Means K={K}')
        axes[idx].axis('off')
        palettes[K] = centers

    for j in range(n_panels, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()
    return palettes


# ---- 2.3 Dominant colour palette ----

def plot_palette(palette, K, save_name):
    fig, ax = plt.subplots(figsize=(K * 1.6, 2.2))
    for i, color in enumerate(palette):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=tuple(c / 255 for c in color)))
        hex_code = '#{:02X}{:02X}{:02X}'.format(*color)
        ax.text(i + 0.5, -0.18, hex_code, ha='center', va='top', fontsize=10)
    ax.set_xlim(0, K)
    ax.set_ylim(-0.45, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f'Dominant colour palette (K={K})', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()


def enhance_contrast_lab(img_rgb):
    """Enhance contrast via CLAHE on L channel of LAB colour space."""
    lab        = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b    = cv2.split(lab)
    clahe      = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    lab_out    = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)


def group2_main(image_path):
    print('\n=============== GROUP 2: Color-based clustering ===============')
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f'Cannot read {image_path}')
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    print(f'Image shape: {img_rgb.shape}, total pixels: {img_rgb.shape[0] * img_rgb.shape[1]}')

    # Contrast enhancement (CLAHE on L channel) — sharpens cluster separation
    img_rgb = enhance_contrast_lab(img_rgb)
    img_blur = cv2.GaussianBlur(img_rgb, (5, 5), 0)
    K_list   = [2, 3, 5, 8, 12]

    print('--- KMeans pixel clustering, varying K ---')
    palettes = plot_segmentation_grid(img_blur, K_list, 'results/group2_segmentation_grid.png')

    K_best = 5
    plot_palette(palettes[K_best], K_best, f'results/group2_palette_K{K_best}.png')

    seg_best, _ = segment_image_kmeans(img_blur, K_best)
    cv2.imwrite(f'results/group2_segmented_K{K_best}.jpg',
                cv2.cvtColor(seg_best, cv2.COLOR_RGB2BGR))
    print(f'Saved: results/group2_segmented_K{K_best}.jpg')


# =====================================================================
# GROUP 3 — Counting objects on a digital image
# =====================================================================

# ---- 3.1 Preprocessing pipeline ----

def image_processing_pipeline(img_bgr, blur_ksize=(3, 3),
                              canny_low=10, canny_high=250,
                              morph_ksize=(7, 7)):
    """Gray → Gaussian blur → Canny → morphology close.  Returns all stages."""
    gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, blur_ksize, 0)
    edges  = cv2.Canny(blur, canny_low, canny_high)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_ksize)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return gray, blur, edges, closed


# ---- 3.2 Contour extraction + 4-vertex filter ----

def find_rect_contours(closed, min_vertices=4, max_vertices=6, min_area_frac=3e-4, eps=0.04):
    """Return polygon approximations of contours: vertex count in range, area > min_area_frac of image."""
    cnts, _   = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W      = closed.shape[:2]
    min_area  = min_area_frac * H * W
    selected  = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        peri   = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if min_vertices <= len(approx) <= max_vertices:
            selected.append(approx)
    return selected


# ---- 3.3 Drawing ----

def draw_count(img_bgr, contours, color=(0, 255, 0), thickness=4):
    out = img_bgr.copy()
    for c in contours:
        cv2.drawContours(out, [c], -1, color, thickness)
    total = len(contours)
    cv2.putText(out, f'Total: {total}', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    return out, total


# ---- 3.4 Pipeline visualisation ----

def plot_pipeline(img_bgr, stages, total, save_name):
    gray, blur, edges, closed, result = stages
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)); axes[0].set_title('1. Original');              axes[0].axis('off')
    axes[1].imshow(gray,   cmap='gray');                      axes[1].set_title('2. Grayscale');             axes[1].axis('off')
    axes[2].imshow(blur,   cmap='gray');                      axes[2].set_title('3. Gaussian blur');         axes[2].axis('off')
    axes[3].imshow(edges,  cmap='gray');                      axes[3].set_title('4. Canny edges');           axes[3].axis('off')
    axes[4].imshow(closed, cmap='gray');                      axes[4].set_title('5. Morphological close');   axes[4].axis('off')
    axes[5].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB));  axes[5].set_title(f'6. Detected: {total} objects'); axes[5].axis('off')
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()


# ---- 3.5 R&D — Canny threshold sensitivity ----

def canny_sensitivity_study(img_bgr, save_name):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    thresholds = [(10, 100), (10, 200), (10, 250), (50, 150), (50, 250), (100, 250)]
    print('--- R&D: Canny threshold sensitivity ---')
    for ax, (lo, hi) in zip(axes, thresholds):
        _, _, _, c = image_processing_pipeline(img_bgr, canny_low=lo, canny_high=hi)
        cs   = find_rect_contours(c)
        r, t = draw_count(img_bgr, cs)
        ax.imshow(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Canny({lo},{hi}) → {t} objects')
        ax.axis('off')
        print(f'  Canny({lo:3d}, {hi:3d}) -> {t} objects')
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()


def resize_max_width(img, max_w=1400):
    """Downscale image so its width <= max_w, preserving aspect ratio."""
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    scale = max_w / w
    new_size = (max_w, int(h * scale))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


# ---- 3.6 Alternative pipeline — saturation-based segmentation ----

def count_by_saturation(img_bgr, sat_thresh=80, min_area_frac=2e-4,
                        open_ksize=(5, 5), close_ksize=(15, 15)):
    """Detect saturated colour blobs on neutral background.

    Pipeline: BGR -> HSV -> threshold by saturation -> morphology open/close -> contours.
    """
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s    = hsv[:, :, 1]
    mask = cv2.inRange(s, sat_thresh, 255)

    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, open_ksize)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, close_ksize)
    mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    cnts, _   = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W      = mask.shape[:2]
    min_area  = min_area_frac * H * W
    selected  = [c for c in cnts if cv2.contourArea(c) >= min_area]
    return mask, selected


def plot_saturation_pipeline(img_bgr, save_name, sat_thresh=80, min_area_frac=2e-4):
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat  = hsv[:, :, 1]
    mask, cnts = count_by_saturation(img_bgr, sat_thresh, min_area_frac)
    result, total = draw_count(img_bgr, cnts)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)); axes[0].set_title('1. Original');                axes[0].axis('off')
    axes[1].imshow(sat,  cmap='magma');                       axes[1].set_title('2. Saturation channel (HSV)'); axes[1].axis('off')
    axes[2].imshow(mask, cmap='gray');                        axes[2].set_title(f'3. Mask (S > {sat_thresh}) + morphology'); axes[2].axis('off')
    axes[3].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB));  axes[3].set_title(f'4. Detected: {total} blobs');  axes[3].axis('off')
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()
    return total


def group3_main(image_path):
    print('\n=============== GROUP 3: Object counting ===============')
    img_raw = cv2.imread(image_path)
    if img_raw is None:
        raise FileNotFoundError(f'Cannot read {image_path}')
    print(f'Image raw shape: {img_raw.shape}')

    img = resize_max_width(img_raw, max_w=1400)
    print(f'Image scaled shape: {img.shape}')

    gray, blur, edges, closed = image_processing_pipeline(
        img, blur_ksize=(5, 5), canny_low=100, canny_high=250, morph_ksize=(5, 5))
    cnts = find_rect_contours(closed)
    result, total = draw_count(img, cnts)
    print(f'Objects counted (default params): {total}')

    plot_pipeline(img, (gray, blur, edges, closed, result), total,
                  'results/group3_pipeline.png')
    cv2.imwrite('results/group3_counted.jpg', result)
    print('Saved: results/group3_counted.jpg')

    canny_sensitivity_study(img, 'results/group3_canny_sensitivity.png')

    # Alternative pipeline: saturation-based segmentation
    print('--- Alternative pipeline: HSV saturation threshold ---')
    total_sat = plot_saturation_pipeline(img, 'results/group3_saturation_pipeline.png',
                                         sat_thresh=80, min_area_frac=2e-4)
    print(f'Saturation-method count: {total_sat}')


# =====================================================================
# Main
# =====================================================================

if __name__ == '__main__':
    np.random.seed(42)
    group1_main('npm_react_releases.csv')
    group2_main('images/group2_image1.png')
    group3_main('images/group3_image1.jpg')
    print('\nAll three groups completed. See results/ folder.')
