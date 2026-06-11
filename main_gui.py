import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
import threading
import time

# Çekirdek motor ve loglama sınıflarını dahil ediyoruz
from core.logger import DetectionLogger
from core.detection_engine import DetectionEngine

from core.detection_engine import load_yolo_labels, evaluate_metrics

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class SideBySideDetectionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Yan Yana Nesne Tespiti Analiz Laboratuvarı")
        self.geometry("1400x850")

        # Altyapı bileşenleri
        self.logger = DetectionLogger()
        self.engine = DetectionEngine(self.logger)

        # Durum Değişkenleri
        self.source_path = None
        self.is_running = False
        
        # Kullanılabilir tüm mimariler
        self.available_models = ["YOLOv8", "Faster R-CNN", "RT-DETR", "Mask R-CNN"]
        
        self.setup_ui()

    def setup_ui(self):
        # 1. SOL KONTROL PANELİ
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar.pack(side="left", fill="y", padx=0, pady=0)

        ctk.CTkLabel(self.sidebar, text="KONTROL PANELİ", font=("Arial", 16, "bold")).pack(pady=20)

        # Dosya İşlemleri
        self.btn_load = ctk.CTkButton(self.sidebar, text="Medya Seç (Video/Görüntü)", command=self.load_source)
        self.btn_load.pack(pady=10, fill="x", padx=20)
        
        self.lbl_file = ctk.CTkLabel(self.sidebar, text="Dosya seçilmedi", text_color="gray", wraplength=220)
        self.lbl_file.pack(pady=5, padx=20)

        # Model A Seçimi
        ctk.CTkLabel(self.sidebar, text="Sol Model (Model A):", font=("Arial", 12, "bold")).pack(pady=(20, 5), anchor="w", padx=25)
        self.combo_model_a = ctk.CTkOptionMenu(self.sidebar, values=self.available_models)
        self.combo_model_a.pack(fill="x", padx=20)
        self.combo_model_a.set("YOLOv8")

        # Model B Seçimi
        ctk.CTkLabel(self.sidebar, text="Sağ Model (Model B):", font=("Arial", 12, "bold")).pack(pady=(15, 5), anchor="w", padx=25)
        self.combo_model_b = ctk.CTkOptionMenu(self.sidebar, values=self.available_models)
        self.combo_model_b.pack(fill="x", padx=20)
        self.combo_model_b.set("Faster R-CNN")

        # Güven Eşiği (Confidence)
        ctk.CTkLabel(self.sidebar, text="Güven Eşiği (Confidence):", font=("Arial", 12)).pack(pady=(20, 5), anchor="w", padx=25)
        self.slider_conf = ctk.CTkSlider(self.sidebar, from_=0.1, to=0.9, number_of_steps=16)
        self.slider_conf.pack(fill="x", padx=20)
        self.slider_conf.set(0.25)

        # Kontrol Butonları
        self.btn_start = ctk.CTkButton(self.sidebar, text="Kıyaslamayı Başlat", fg_color="green", hover_color="darkgreen", command=self.start_analysis_thread)
        self.btn_start.pack(pady=(30, 10), fill="x", padx=20)

        self.btn_stop = ctk.CTkButton(self.sidebar, text="Durdur", fg_color="red", hover_color="darkred", command=self.stop_analysis)
        self.btn_stop.pack(pady=5, fill="x", padx=20)

        # Konsol Çıktısı
        self.txt_console = ctk.CTkTextbox(self.sidebar, height=180, font=("Courier", 11))
        self.txt_console.pack(side="bottom", fill="x", padx=15, pady=15)
        self.log_to_console("Sistem hazır. CUDA aktif.")

    def setup_main_display(self):
        if hasattr(self, 'main_display'):
            self.main_display.destroy()

        self.main_display = ctk.CTkFrame(self)
        self.main_display.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.main_display.grid_columnconfigure(0, weight=1)
        self.main_display.grid_columnconfigure(1, weight=1)
        self.main_display.grid_rowconfigure(0, weight=1) # Video Alanı
        self.main_display.grid_rowconfigure(1, weight=0) # Metrik Alanı

        # --- MODEL A GÖRSELLEŞTİRME ---
        self.frame_a = ctk.CTkFrame(self.main_display)
        self.frame_a.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        self.lbl_title_a = ctk.CTkLabel(self.frame_a, text=f"MODEL A: {self.model_a_name}", font=("Arial", 14, "bold"))
        self.lbl_title_a.pack(pady=5)
        
        self.view_a = ctk.CTkLabel(self.frame_a, text="Görüntü Bekleniyor...")
        self.view_a.pack(fill="both", expand=True, padx=5, pady=5)

        # MODEL A METRİK PANELİ
        self.metrics_frame_a = ctk.CTkFrame(self.frame_a, fg_color="transparent")
        self.metrics_frame_a.pack(fill="x", padx=10, pady=5)
        
        self.lbl_perf_a = ctk.CTkLabel(self.metrics_frame_a, text="Hız: -- FPS | -- ms", font=("Consolas", 12, "bold"), text_color="#00FF00")
        self.lbl_perf_a.pack(anchor="w")
        
        self.lbl_dets_a = ctk.CTkLabel(self.metrics_frame_a, text="Nesneler: Toplam: 0 | Küçük (<32px): 0", font=("Consolas", 12))
        self.lbl_dets_a.pack(anchor="w")
        
        self.lbl_acc_a = ctk.CTkLabel(self.metrics_frame_a, text="Ort. Güven: %0 | FP/FN Analizi: Loglara Kaydediliyor", font=("Consolas", 12))
        self.lbl_acc_a.pack(anchor="w")


        # --- MODEL B GÖRSELLEŞTİRME ---
        self.frame_b = ctk.CTkFrame(self.main_display)
        self.frame_b.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        
        self.lbl_title_b = ctk.CTkLabel(self.frame_b, text=f"MODEL B: {self.model_b_name}", font=("Arial", 14, "bold"))
        self.lbl_title_b.pack(pady=5)
        
        self.view_b = ctk.CTkLabel(self.frame_b, text="Görüntü Bekleniyor...")
        self.view_b.pack(fill="both", expand=True, padx=5, pady=5)

        # MODEL B METRİK PANELİ
        self.metrics_frame_b = ctk.CTkFrame(self.frame_b, fg_color="transparent")
        self.metrics_frame_b.pack(fill="x", padx=10, pady=5)
        
        self.lbl_perf_b = ctk.CTkLabel(self.metrics_frame_b, text="Hız: -- FPS | -- ms", font=("Consolas", 12, "bold"), text_color="#00FF00")
        self.lbl_perf_b.pack(anchor="w")
        
        self.lbl_dets_b = ctk.CTkLabel(self.metrics_frame_b, text="Nesneler: Toplam: 0 | Küçük (<32px): 0", font=("Consolas", 12))
        self.lbl_dets_b.pack(anchor="w")
        
        self.lbl_acc_b = ctk.CTkLabel(self.metrics_frame_b, text="Ort. Güven: %0 | FP/FN Analizi: Loglara Kaydediliyor", font=("Consolas", 12))
        self.lbl_acc_b.pack(anchor="w")

    def load_source(self):
        self.source_path = filedialog.askopenfilename(
            title="Video veya Fotoğraf Seçin",
            filetypes=[("Medya Dosyaları", "*.mp4 *.avi *.jpg *.jpeg *.png")]
        )
        if self.source_path:
            filename = self.source_path.split("/")[-1]
            self.lbl_file.configure(text=filename)
            self.log_to_console(f"Yüklendi: {filename}")

    def log_to_console(self, msg):
        self.txt_console.insert("end", f">> {msg}\n")
        self.txt_console.see("end")

    def start_analysis_thread(self):
        self.model_a_name = self.combo_model_a.get()
        self.model_b_name = self.combo_model_b.get()
        self.conf_thresh = self.slider_conf.get()

        if self.model_a_name == self.model_b_name:
            messagebox.showerror("Hata", "Lütfen karşılaştırmak için iki farklı model mimarisi seçin!")
            return

        if not self.source_path:
            messagebox.showwarning("Uyarı", "Lütfen önce bir test medyası yükleyin!")
            return

        if self.is_running:
            return

        self.setup_main_display()
        self.is_running = True
        
        # GUI'nin donmaması için işleme döngüsünü thread ile başlatıyoruz
        self.loop_thread = threading.Thread(target=self.analysis_loop, daemon=True)
        self.loop_thread.start()

    def stop_analysis(self):
        self.is_running = False
        self.log_to_console("Analiz kullanıcı tarafından durduruldu.")

    def draw_boxes(self, img, detections, gt_boxes=None):
        """Kutuları kare üzerine çizer. Orijinal etiketler varsa sarı kesikli çizgilerle ekler."""
        img_canvas = img.copy()
        
        # 1. Varsa Orijinal Etiketleri (Ground Truth) Sarı Çizgiyle Çiz
        if gt_boxes:
            for gt in gt_boxes:
                box = gt["bbox"]
                cv2.rectangle(img_canvas, (box[0], box[1]), (box[2], box[3]), (0, 215, 255), 1) # Sarı/Altın rengi
                cv2.putText(img_canvas, "GT", (box[0], box[3] + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 215, 255), 1)

        # 2. Modelin Tahminlerini Yeşil Çizgiyle Çiz
        for det in detections:
            box = det["bbox"]
            cls = det["class"]
            conf = det["confidence"]
            cv2.rectangle(img_canvas, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(img_canvas, f"{cls} {conf:.2f}", (box[0], box[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return img_canvas

    def convert_to_tk(self, cv_img, max_width=550, max_height=450):
        """OpenCV matrisini CustomTkinter etiketine basılabilecek formata getirir"""
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        
        # Standart PhotoImage yerine CustomTkinter'ın CTkImage sınıfını kullanıyoruz
        return ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(max_width, max_height))

    def analysis_loop(self):
        self.log_to_console(f"Modeller yükleniyor: {self.model_a_name} vs {self.model_b_name}")
        
        # Video veya Fotoğraf kontrolü
        is_video = self.source_path.lower().endswith(('.mp4', '.avi'))
        
        # --- MATEMATİKSEL METRİK HESAPLAMALARI YARDIMCI FONKSİYONU ---
        def calculate_metrics(dets):
            total = len(dets)
            if total == 0:
                return 0, 0, 0
            
            # 1024 piksel kare (32x32) altındaki kutuları "Küçük Nesne" kabul ediyoruz
            small_obj = sum(1 for d in dets if d["area"] < 1024)
            
            # Ortalama güven (Confidence) skorunu % cinsinden hesaplıyoruz
            avg_conf = sum(d["confidence"] for d in dets) / total * 100
            return total, small_obj, avg_conf

        if is_video:
            cap = cv2.VideoCapture(self.source_path)
            while cap.isOpened() and self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break

                # --- MODEL A ÇALIŞTIRMA ---
                img_a, dets_a, inf_time_a = self.engine.process_frame(frame, self.model_a_name, self.conf_thresh)
                fps_a = 1000.0 / inf_time_a if inf_time_a > 0 else 0
                canvas_a = self.draw_boxes(frame, dets_a)
                tk_img_a = self.convert_to_tk(canvas_a)

                # --- MODEL B ÇALIŞTIRMA ---
                img_b, dets_b, inf_time_b = self.engine.process_frame(frame, self.model_b_name, self.conf_thresh)
                fps_b = 1000.0 / inf_time_b if inf_time_b > 0 else 0
                canvas_b = self.draw_boxes(frame, dets_b)
                tk_img_b = self.convert_to_tk(canvas_b)

                # Metrikleri Hesapla
                total_a, small_a, conf_a = calculate_metrics(dets_a)
                total_b, small_b, conf_b = calculate_metrics(dets_b)

                # --- UI GÜNCELLEMELERİ (VİDEO İÇİN) ---
                self.view_a.configure(image=tk_img_a)
                self.view_a.image = tk_img_a
                self.lbl_perf_a.configure(text=f"Hız: {fps_a:.1f} FPS | Çıkarım: {inf_time_a:.1f} ms")
                self.lbl_dets_a.configure(text=f"Nesneler: Toplam: {total_a} | Küçük (<32px): {small_a}")
                self.lbl_acc_a.configure(text=f"Ort. Güven: %{conf_a:.1f} | FP/FN Analizi: Zemin Gerçeği Gerekli")

                self.view_b.configure(image=tk_img_b)
                self.view_b.image = tk_img_b
                self.lbl_perf_b.configure(text=f"Hız: {fps_b:.1f} FPS | Çıkarım: {inf_time_b:.1f} ms")
                self.lbl_dets_b.configure(text=f"Nesneler: Toplam: {total_b} | Küçük (<32px): {small_b}")
                self.lbl_acc_b.configure(text=f"Ort. Güven: %{conf_b:.1f} | FP/FN Analizi: Zemin Gerçeği Gerekli")
                
                self.update_idletasks()
            cap.release()
            
        else:
            # Fotoğraf işleme mantığı
            frame = cv2.imread(self.source_path)
            
            if frame is not None:
                self.log_to_console("Fotoğraf işleniyor ve Zemin Gerçeği aranıyor...")
                h, w, _ = frame.shape
                
                # Arka planda otomatik olarak .txt dosyasını oku
                gt_boxes = load_yolo_labels(self.source_path, w, h)
                if len(gt_boxes) > 0:
                    self.log_to_console(f"Başarılı: Orijinal etiket dosyasından {len(gt_boxes)} nesne yüklendi.")
                else:
                    self.log_to_console("Bilgi: Bu görsel için eşleşen bir .txt etiket dosyası bulunamadı.")

                # --- MODEL A ÇALIŞTIRMA VE DEĞERLENDİRME ---
                img_a, dets_a, inf_time_a = self.engine.process_frame(frame, self.model_a_name, self.conf_thresh)
                tp_a, fp_a, fn_a = evaluate_metrics(gt_boxes, dets_a) if len(gt_boxes) > 0 else (0, 0, 0)
                canvas_a = self.draw_boxes(frame, dets_a, gt_boxes)
                tk_img_a = self.convert_to_tk(canvas_a)

                # --- MODEL B ÇALIŞTIRMA VE DEĞERLENDİRME ---
                img_b, dets_b, inf_time_b = self.engine.process_frame(frame, self.model_b_name, self.conf_thresh)
                tp_b, fp_b, fn_b = evaluate_metrics(gt_boxes, dets_b) if len(gt_boxes) > 0 else (0, 0, 0)
                canvas_b = self.draw_boxes(frame, dets_b, gt_boxes)
                tk_img_b = self.convert_to_tk(canvas_b)

                # Metrikleri Hesapla (Toplam ve Küçük Nesne)
                total_a, small_a, conf_a = calculate_metrics(dets_a)
                total_b, small_b, conf_b = calculate_metrics(dets_b)

                # --- UI GÜNCELLEMELERİ ---
                fp_fn_text_a = f"TP: {tp_a} | FP: {fp_a} | FN: {fn_a}" if len(gt_boxes) > 0 else "FP/FN: Etiket Dosyası Yok"
                fp_fn_text_b = f"TP: {tp_b} | FP: {fp_b} | FN: {fn_b}" if len(gt_boxes) > 0 else "FP/FN: Etiket Dosyası Yok"

                self.view_a.configure(image=tk_img_a)
                self.view_a.image = tk_img_a
                self.lbl_perf_a.configure(text=f"Durum: Tek Kare | Çıkarım: {inf_time_a:.1f} ms")
                self.lbl_dets_a.configure(text=f"Nesneler: Toplam: {total_a} | Küçük (<32px): {small_a}")
                self.lbl_acc_a.configure(text=f"Ort. Güven: %{conf_a:.1f} | {fp_fn_text_a}")

                self.view_b.configure(image=tk_img_b)
                self.view_b.image = tk_img_b
                self.lbl_perf_b.configure(text=f"Durum: Tek Kare | Çıkarım: {inf_time_b:.1f} ms")
                self.lbl_dets_b.configure(text=f"Nesneler: Toplam: {total_b} | Küçük (<32px): {small_b}")
                self.lbl_acc_b.configure(text=f"Ort. Güven: %{conf_b:.1f} | {fp_fn_text_b}")
                
            else:
                self.log_to_console("Hata: Fotoğraf dosyası okunamadı!")

        self.is_running = False
        self.log_to_console("İşlem tamamlandı. Analiz verileri başarıyla üretildi.")

        self.is_running = False
        self.log_to_console("İşlem tamamlandı. Loglar kaydedildi.")

if __name__ == "__main__":
    app = SideBySideDetectionApp()
    app.mainloop()