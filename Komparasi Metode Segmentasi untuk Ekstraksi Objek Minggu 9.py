import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import seaborn as sns
from skimage import measure
from skimage.segmentation import watershed
from scipy import ndimage as ndi

# =================================================================
# 1. PERSIAPAN DATA & GROUND TRUTH
# =================================================================
def load_and_preprocess():
    # Daftar file sesuai instruksi Anda
    files = {
        "Bimodal": "bimodal.jpg",
        "Illumination": "iluminasi.jpg",
        "Overlapping": "koin.jpg"
    }
    
    images = {}
    gt_dict = {}
    
    for name, path in files.items():
        img = cv2.imread(path, 0) # Read as Grayscale
        if img is None:
            print(f"Peringatan: {path} tidak ditemukan. Membuat dummy untuk demo.")
            img = np.zeros((300, 300), dtype=np.uint8)
            cv2.putText(img, "MISSING", (80, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
        
        # Resize standar agar waktu komputasi adil antar citra
        img = cv2.resize(img, (300, 300))
        images[name] = img
        
        # Membuat Ground Truth (GT) yang bersih untuk evaluasi
        if name == "Illumination":
            gt = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
        else:
            _, gt = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morfologi untuk memastikan GT solid (menghapus noise kecil)
        kernel = np.ones((3,3), np.uint8)
        gt = cv2.morphologyEx(gt, cv2.MORPH_CLOSE, kernel)
        gt_dict[name] = gt
        
    return images, gt_dict

# =================================================================
# 2. FUNGSI EVALUASI METRIK
# =================================================================
def evaluate_metrics(gt, pred):
    gt = (gt > 0).astype(np.uint8)
    pred = (pred > 0).astype(np.uint8)
    
    tp = np.logical_and(gt == 1, pred == 1).sum()
    tn = np.logical_and(gt == 0, pred == 0).sum()
    fp = np.logical_and(gt == 0, pred == 1).sum()
    fn = np.logical_and(gt == 1, pred == 0).sum()
    
    # Menghindari ZeroDivisionError
    epsilon = 1e-7
    iou = tp / (tp + fp + fn + epsilon)
    dice = 2 * tp / (2 * tp + fp + fn + epsilon)
    acc = (tp + tn) / (tp + tn + fp + fn + epsilon)
    prec = tp / (tp + fp + epsilon)
    rec = tp / (tp + fn + epsilon)
    
    return iou, dice, acc, prec, rec

# =================================================================
# 3. KUMPULAN METODE SEGMENTASI
# =================================================================

def apply_thresholding(img):
    res = {}
    # Global Manual
    t = time.time(); _, m = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    res["Global (T127)"] = (m, time.time()-t)
    # Otsu
    t = time.time(); _, m = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    res["Otsu"] = (m, time.time()-t)
    # Adaptive Mean & Gaussian
    t = time.time(); m = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
    res["Adapt Mean"] = (m, time.time()-t)
    t = time.time(); m = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    res["Adapt Gauss"] = (m, time.time()-t)
    return res

def apply_edge_detection(img):
    res = {}
    # Sobel
    t = time.time()
    sx = cv2.Sobel(img, cv2.CV_64F, 1, 0); sy = cv2.Sobel(img, cv2.CV_64F, 0, 1)
    mag = np.uint8(np.clip(np.sqrt(sx**2 + sy**2), 0, 255))
    _, m = cv2.threshold(mag, 50, 255, cv2.THRESH_BINARY)
    res["Sobel"] = (m, time.time()-t)
    # Prewitt
    t = time.time()
    kx = np.array([[1,1,1],[0,0,0],[-1,-1,-1]]); ky = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
    px = cv2.filter2D(img, -1, kx); py = cv2.filter2D(img, -1, ky)
    res["Prewitt"] = (cv2.add(px, py), time.time()-t)
    # Canny Variasi
    t = time.time(); res["Canny (100,200)"] = (cv2.Canny(img, 100, 200), time.time()-t)
    return res

def apply_region_based(img):
    res = {}
    # Watershed
    t = time.time()
    _, thr = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dist = cv2.distanceTransform(thr, cv2.DIST_L2, 5)
    _, fg = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    markers = measure.label(np.uint8(fg))
    labels = watershed(-dist, markers, mask=thr)
    res["Watershed"] = ((labels > 0).astype(np.uint8)*255, time.time()-t)
    # Region Growing (FloodFill)
    t = time.time()
    f_img = img.copy(); mask = np.zeros((img.shape[0]+2, img.shape[1]+2), np.uint8)
    cv2.floodFill(f_img, mask, (img.shape[1]//2, img.shape[0]//2), 255, 10, 10)
    res["Region Growing"] = (np.where(f_img==255, 255, 0).astype(np.uint8), time.time()-t)
    # CCA
    t = time.time(); _, labels_cca = cv2.connectedComponents(thr)
    res["CCA"] = ((labels_cca > 0).astype(np.uint8)*255, time.time()-t)
    return res

# =================================================================
# 4. EKSEKUSI & VISUALISASI UTAMA
# =================================================================

images, gts = load_and_preprocess()
results_list = []

for name, img in images.items():
    print(f"Memproses Citra: {name}...")
    gt = gts[name]
    
    # Gabungkan semua kategori metode
    methods = {**apply_thresholding(img), **apply_edge_detection(img), **apply_region_based(img)}
    
    # Visualisasi
    plt.figure(figsize=(20, 10))
    plt.subplot(3, 4, 1); plt.imshow(img, cmap='gray'); plt.title(f"Original: {name}"); plt.axis('off')
    plt.subplot(3, 4, 2); plt.imshow(gt, cmap='gray'); plt.title("Ground Truth"); plt.axis('off')
    
    # Overlay Contour (Otsu sebagai representatif visualisasi tugas)
    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(methods["Otsu"][0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (255,0,0), 2)
    plt.subplot(3, 4, 3); plt.imshow(overlay); plt.title("Overlay (Otsu)"); plt.axis('off')

    # Plot hasil segmentasi lainnya
    plot_idx = 4
    for m_name, (mask, duration) in methods.items():
        iou, dice, acc, prec, rec = evaluate_metrics(gt, mask)
        results_list.append([name, m_name, iou, dice, acc, prec, rec, duration])
        
        if plot_idx <= 12:
            plt.subplot(3, 4, plot_idx)
            plt.imshow(mask, cmap='gray')
            plt.title(f"{m_name}\nIoU: {iou:.2f}")
            plt.axis('off')
            plot_idx += 1
            
    plt.tight_layout()
    plt.show()

# =================================================================
# 5. LAPORAN AKHIR (TABEL & HEATMAP)
# =================================================================

df = pd.DataFrame(results_list, columns=["Image", "Method", "IoU", "Dice", "Accuracy", "Precision", "Recall", "Time(s)"])

# Heatmap untuk melihat kelemahan/kelebihan tiap metode
plt.figure(figsize=(14, 8))
summary_pivot = df.pivot_table(index="Method", columns="Image", values="IoU")
sns.heatmap(summary_pivot, annot=True, cmap="RdYlGn", fmt=".3f")
plt.title("Perbandingan Skor IoU Per Metode dan Jenis Citra")
plt.tight_layout()
plt.show()

print("\n===== TABEL PERBANDINGAN METRIK LENGKAP =====")
print(df.sort_values(by=["Image", "IoU"], ascending=[True, False]).to_string(index=False))

# Kesimpulan sederhana di konsol
print("\n===== ANALISIS SINGKAT =====")
best_methods = df.loc[df.groupby("Image")["IoU"].idxmax()]
print("Metode terbaik berdasarkan IoU untuk setiap citra:")
print(best_methods[["Image", "Method", "IoU", "Time(s)"]])