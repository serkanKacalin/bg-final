import json
import os
from datetime import datetime
import numpy as np

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

class DetectionLogger:
    def __init__(self, output_dir="output/logs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # O anki oturum için benzersiz bir log dosyası oluştur
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(self.output_dir, f"analysis_log_{timestamp}.json")
        self.session_data = []

    def log_inference(self, image_name, model_name, inference_time_ms, detections, resolution):
        """
        detections: [{'class': 'defect', 'confidence': 0.92, 'bbox': [x, y, w, h], 'area': 120}]
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "image_id": image_name,
            "model_architecture": model_name,
            "resolution": resolution,
            "inference_time_ms": inference_time_ms,
            "total_objects_detected": len(detections),
            "detections": detections,
            # Küçük nesne analizi için bounding box alanlarına göre sınıflandırma eklenebilir
            "small_objects_count": sum(1 for d in detections if d.get('area', 0) < 1024) # 32x32 piksel altı
        }
        
        self.session_data.append(log_entry)
        self._save_to_disk()

    def _save_to_disk(self):
        with open(self.log_file, 'w', encoding='utf-8') as f:
            # Sona cls=NumpyEncoder parametresini ekliyoruz
            json.dump(self.session_data, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)
            
    def log_failure_case(self, image_name, model_name, issue_type, description):
        """
        Raporda istenen 5 başarısız durum analizi için özel loglama.
        issue_type: 'False Positive', 'False Negative', 'Crowded Scene Failure' vb.
        """
        failure_log = os.path.join(self.output_dir, "failure_cases.json")
        entry = {
            "image_id": image_name,
            "model": model_name,
            "issue_type": issue_type,
            "technical_description": description
        }
        # Mevcut hataları oku ve yenisini ekle
        failures = []
        if os.path.exists(failure_log):
            with open(failure_log, 'r', encoding='utf-8') as f:
                failures = json.load(f)
        failures.append(entry)
        with open(failure_log, 'w', encoding='utf-8') as f:
            json.dump(failures, f, indent=4, ensure_ascii=False)