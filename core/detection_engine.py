import torch
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, MaskRCNN_ResNet50_FPN_Weights
from ultralytics import YOLO, RTDETR
import time
import cv2
import os

class DetectionEngine:
    def __init__(self, logger):
        # CUDA (NVIDIA GPU) kontrolü ve cihaz ataması
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logger
        self.loaded_models = {}
        
        # Torchvision modelleri için COCO sınıf isimlerini bir kez önbelleğe alıyoruz
        self.coco_names = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]

    def load_model(self, model_name):
        """Modelleri ilk çağrıldıklarında VRAM'e yükler (Lazy Loading)"""
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]

        print(f"Belleğe Yükleniyor: {model_name} (Hedef Donanım: {self.device})")
        
        if model_name == "YOLOv8":
            # x (extra large) modeli analiz için yüksek doğruluk sunar. 
            # FPS çok düşerse 'yolov8m.pt' veya 'yolov8n.pt' yapabilirsiniz.
            model = YOLO("yolov8x.pt").to(self.device) 
            
        elif model_name == "RT-DETR":
            model = RTDETR("rtdetr-l.pt").to(self.device)
            
        elif model_name == "Faster R-CNN":
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights).to(self.device)
            model.eval() # Modeli test moduna alıyoruz (Eğitim katmanlarını kapatır)
            
        elif model_name == "Mask R-CNN":
            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=weights).to(self.device)
            model.eval()
        else:
            raise ValueError(f"Sistemde tanımlı olmayan mimari: {model_name}")

        self.loaded_models[model_name] = model
        return model

    def process_frame(self, frame, model_name, conf_threshold=0.25):
        """
        Gelen OpenCV karesini (BGR) ilgili modele uygun şekilde işler ve çıkarım yapar.
        """
        model = self.load_model(model_name)
        h, w, _ = frame.shape
        resolution = f"{w}x{h}"
        
        detections = []
        inference_time = 0.0

        if model_name in ["YOLOv8", "RT-DETR"]:
            # 1. ULTRALYTICS MİMARİLERİ (Doğrudan BGR Matris Kabul Eder)
            
            # verbose=False konsola sürekli log basılmasını engeller
            results = model(frame, conf=conf_threshold, verbose=False)[0]
            inference_time = results.speed['inference'] # Ms cinsinden çıkarım süresi
            
            for box in results.boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                detections.append({
                    "class": class_name,
                    "confidence": conf,
                    "bbox": [int(i) for i in xyxy],
                    "area": (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
                })

        elif model_name in ["Faster R-CNN", "Mask R-CNN"]:
            # 2. PYTORCH MİMARİLERİ (BGR -> RGB ve Tensor Dönüşümü GEREKTİRİR)
            
            # OpenCV BGR formatını RGB'ye çeviriyoruz
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Matrisi 0-1 aralığında Tensöre çevirip [1, C, H, W] boyutuna getiriyoruz
            img_tensor = F.to_tensor(rgb_frame).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # CUDA zamanlamasını doğru ölçmek için senkronizasyon yapıyoruz
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                t0 = time.time()
                outputs = model(img_tensor)[0]
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    
                inference_time = (time.time() - t0) * 1000 # Saniyeyi milisaniyeye çevir
            
            # Çıktıları GPU'dan (CUDA) CPU'ya ve Numpy formatına alıyoruz
            scores = outputs["scores"].cpu().numpy()
            boxes = outputs["boxes"].cpu().numpy()
            labels = outputs["labels"].cpu().numpy()

            for box, score, label in zip(boxes, scores, labels):
                if score >= conf_threshold:
                    detections.append({
                        "class": self.coco_names[label],
                        "confidence": float(score),
                        "bbox": [int(i) for i in box],
                        "area": (box[2] - box[0]) * (box[3] - box[1])
                    })

        # Teknik Raporlama İçin Log Kaydı
        # Not: Videolarda her saniye 30 kare loglandığı için JSON dosyası çok büyüyebilir.
        # Bu nedenle loglama metoduna spesifik bir 'frame_id' veya periyot eklenebilir.
        self.logger.log_inference("video_stream", model_name, inference_time, detections, resolution)
        
        return frame, detections, inference_time
    
    import os

def calculate_iou(boxA, boxB):
    """İki kutu arasındaki Intersection over Union (IoU) oranını hesaplar"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def load_yolo_labels(image_path, img_w, img_h):
    """
    Görüntü yolundan yola çıkarak labels klasöründeki .txt dosyasını okur
    ve normalize değerleri piksel koordinatlarına çevirir.
    """
    # Örnek: .../images/foto1.jpg -> .../labels/foto1.txt Dönüşümü
    possible_label_path = image_path.replace("images", "labels")
    possible_label_path = os.path.splitext(possible_label_path)[0] + ".txt"

    gt_boxes = []
    if os.path.exists(possible_label_path):
        with open(possible_label_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    # YOLO Formatı: x_merkez, y_merkez, genişlik, yükseklik (0-1 arası)
                    x_c, y_c, w, h = map(float, parts[1:])
                    
                    # Piksele geri çevirme formülü
                    x1 = int((x_c - w / 2) * img_w)
                    y1 = int((y_c - h / 2) * img_h)
                    x2 = int((x_c + w / 2) * img_w)
                    y2 = int((y_c + h / 2) * img_h)
                    
                    gt_boxes.append({"class_id": cls_id, "bbox": [x1, y1, x2, y2]})
    return gt_boxes

def evaluate_metrics(gt_boxes, pred_boxes, iou_threshold=0.45):
    """
    Ground Truth ve Tahmin kutularını kıyaslayarak TP, FP ve FN sayılarını döner.
    """
    tp, fp, fn = 0, 0, 0
    matched_gts = set()

    for pred in pred_boxes:
        p_box = pred["bbox"]
        best_iou = 0
        best_gt_idx = -1

        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gts:
                continue
            iou = calculate_iou(p_box, gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        # Eğer en iyi örtüşme eşik değerinden büyükse DOĞRU POZİTİF
        if best_iou >= iou_threshold:
            tp += 1
            matched_gts.add(best_gt_idx)
        else:
            # Model bir kutu çizmiş ama orada aslında öyle bir nesne yoksa YANLIŞ POZİTİF
            fp += 1

    # Orijinalde olan ama modelin hiçbir kutuyla eşleştiremediği nesneler YANLIŞ NEGATİF (Kaçırılan)
    fn = len(gt_boxes) - len(matched_gts)
    return tp, fp, fn