import os
import urllib.request

def download_sample_videos(save_dir="data/samples"):
    """
    Test için endüstriyel ve trafik senaryolarına uygun açık kaynaklı 
    örnek videoları belirtilen klasöre indirir.
    """
    # Klasör yoksa oluştur
    os.makedirs(save_dir, exist_ok=True)
    
    # İndirilecek videoların isimleri ve doğrudan bağlantıları
    videos = {
        # Intel IoT Devkit - Sokak/Trafik/Yaya tespiti için ideal
        "traffic_sample.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4",
        
        # Intel IoT Devkit - Endüstriyel bant ve çalışan tespiti için ideal
        "industrial_sample.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/factory-assembly-lineworkers.mp4"
    }
    
    for filename, url in videos.items():
        save_path = os.path.join(save_dir, filename)
        
        if not os.path.exists(save_path):
            print(f"İndiriliyor: {filename}...")
            try:
                urllib.request.urlretrieve(url, save_path)
                print(f"Başarıyla indirildi: {save_path}")
            except Exception as e:
                print(f"İndirme sırasında hata oluştu ({filename}): {e}")
        else:
            print(f"Dosya zaten mevcut: {save_path}")

if __name__ == "__main__":
    print("Test verileri kontrol ediliyor...")
    download_sample_videos()