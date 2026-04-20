# Hand Light Control

Kameradan ellerini algılayıp, açtığın parmak sayısına göre görselin sol ve sağ tarafındaki ışık şiddetini canlı olarak değiştiren minik ama keyifli bir deneme projesi.

## Ne işe yarar?

- El jestlerini (parmak sayısını) anlık olarak okur.
- Sol el ve sağ el için ayrı ışık şiddeti hesaplar.
- Solda efekt uygulanmış görseli, sağda webcam akışını yan yana gösterir.
- Kısacası: Ellerle “ışık kapalı / yarım / tam açık” kontrolü yapma deneyimi sunar.

## Nasıl çalışıyor?

Parmak sayısı mantığı şu şekilde:

- `0-1` parmak -> `%0` ışık
- `2-3` parmak -> `%50` ışık
- `4-5` parmak -> `%100` ışık

## Gereksinimler

- Python 3.10+ (3.12 ile test edilmiştir)
- Webcam
- `assets/hand_landmarker.task` modeli
- `assets/image.jpeg` görseli

## Kurulum

Proje klasöründe:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
python src/main.py
```

Uygulama açıldığında:

- Sol panelde efektli görsel,
- Sağ panelde landmark çizimli webcam görüntüsü görürsün.

Çıkmak için `q` veya `ESC` tuşuna basman yeterli.

## Proje yapısı

- `src/main.py`: Uygulamanın giriş noktası
- `src/hand_tracker.py`: MediaPipe ile el/landmark tespiti
- `src/gesture_logic.py`: Parmak sayma ve şiddet eşlemesi
- `src/image_effects.py`: Görsel ışık efektleri ve ekran birleştirme
- `assets/`: Model ve örnek görsel dosyaları



