import yt_dlp

def download_best_mp4(url):
    ydl_opts = {
        'format': 'bestvideo+bestaudio/best',  # En iyi video + ses
        'merge_output_format': 'mp4',          # Çıktıyı MP4 olarak birleştir
        'outtmpl': '%(title)s.%(ext)s'         # Dosya adı video başlığı olur
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

if __name__ == "__main__":
    video_url = input("YouTube linkini girin: ")
    download_best_mp4(video_url)
