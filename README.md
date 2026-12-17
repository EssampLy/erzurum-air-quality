# İstanbul - Aksaray Saatlik Hava Kalitesi Tahmini

Python, Streamlit ve hosted PostgreSQL kullanan uygulama; istasyon Excel
dosyasından saatlik ölçümleri yükler, SVR, Random Forest Regressor ve LSTM
modellerini eğitir, Kasım 2026 saatlik tahminlerini gerçeklerle karşılaştırır
ve tahmin çalışması, saatlik sonuçlar ile kirletici bazlı metrikleri PostgreSQL'e
kaydeder.

## Veri ve değerlendirme aralıkları

Uygulamanın kaynağı `data\istanbul-aksaray-hourly.xlsx` dosyasıdır. İlk satır
istasyon başlığını, ikinci satır `Tarih` ve kirletici sütunlarını içerir.
İçe aktarıcı Excel'in Türkçe sayı biçimini (binlik nokta, ondalık virgül) ve
`-` eksik değerlerini tanır. Saat damgaları istasyon dosyasındaki yerel saatler
olarak, saat dilimi eklenmeden saklanır. Altı hedefin birimi kaynakta
µg/m³'tür: PM10, PM2.5, SO₂, CO, NO₂ ve O₃. NO ve NOX kaynakta bulunsa da
mevcut model hedefleriyle uyumlu tutulması için tahmin edilmez.

- **Eğitim:** `[2024-01-01 00:00, 2026-11-01 00:00)` — 1 Ocak 2024 ile
  31 Ekim 2026 dâhil.
- **Test:** `[2026-11-01 00:00, 2026-12-01 00:00)` — Kasım 2026'nın 720 saati.
- Kaynakta 24.833 eğitim saati ve 720 Kasım saati vardır. Eğitim aralığının
  00:00–06:00 saatleri kaynakta yoktur; eğitim serisi bu yedi başlangıç saatini
  yalnızca eğitim dönemindeki ölçümlerle doldurur. Kasım ayındaki 720 zaman
  damgasının tamamı mevcuttur; ancak `-` değerleri nedeniyle gerçek gözlem
  sayıları kirleticiye göre değişir: PM2.5 572, PM10 654, O₃ 649, NO₂ 649,
  SO₂ 621 ve CO 649 saat. Eğitimde eksik hedef ölçümleri de yalnızca eğitim
  serisi içinde doldurulur. Arayüz hem boş saatleri hem kirletici bazında eksik
  ölçüm ve metrik örnek adetlerini gösterir.
- Aralık 2026 gözlemleri tohumlama aralığına veya modele alınmaz. Kasım gerçek
  değerleri yalnız tahmin üretildikten sonra karşılaştırma ve metrikler için
  kullanılır; hiçbir eğitim özelliğine girmez.

Modeller son 24 saati ve saat/takvim özelliklerini kullanarak bir sonraki saati
tahmin eder; Kasım boyunca tahminler yinelemeli biçimde üretilir. Büyük saatlik
eğitim kümesinde SVR seçimi doğrusal `LinearSVR` uygulamasını kullanır. MAE,
RMSE ve R² her kirletici için Kasım tahminleri ile aynı saatlerdeki gerçek
ölçümler üzerinde hesaplanır. MAE ve RMSE birimleri µg/m³, R² birimsizdir;
karşılaştırılan örnek sayısı mevcut eşleşen saat adedidir. Kaynak gaz ölçümlerinin
birimleri mevcut AQI dönüşümleriyle uyuşmadığından yeni HKİ/AQI hesaplanmaz.

## Windows kurulumu

Python 3.11 önerilir. Proje klasöründe PowerShell açın:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`py` başlatıcısı yoksa kurulu Python 3.11'in `python` komutunu kullanın.

## PostgreSQL ve ilk veri aktarımı

Neon, Supabase veya başka bir hosted PostgreSQL sağlayıcısında bir veritabanı
oluşturun. Bağlantı URL'sini `.env` dosyasına veya dağıtım ortamındaki
`DATABASE_URL` secret'ına yerleştirin:

```powershell
Copy-Item .env.example .env
notepad .env
```

Biçim örneği:

```text
DATABASE_URL=postgresql+psycopg://KULLANICI:SIFRE@SUNUCU:5432/VERITABANI?sslmode=require
```

Gerçek `.env`, veritabanı parolaları ve Streamlit secrets depoya eklenmemelidir.
Uygulama yalnız PostgreSQL kabul eder; yerel veritabanına düşmez.

Kaynak Excel'i doğrulayıp yalnız eğitim ve Kasım test aralığını PostgreSQL'e
yükleyin:

```powershell
.\.venv\Scripts\python.exe -m air_quality.bootstrap
```

Aktarım, saatlik kaynak tablosunu tek transaction içinde temizler/upsert eder
ve saklanan zaman damgalarını doğrular. Bu işlem mevcut günlük tabloları veya
eski tahmin geçmişini silmez. `streamlit_app.py` ilk açılışta aynı güvenli
şemayı ve kaynak aktarımını yapar.

## Uygulamayı çalıştırma ve kayıtlar

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

İlk açılışta geçerli ve tamamlanmış bir çalışma yoksa modeller eğitilir,
tahminler ve metrikler PostgreSQL'e atomik olarak kaydedilir. Sonraki açılışlar
aynı veri kümesi ve yöntem sürümüne ait tam çalışmayı veritabanından okur.
**Modelleri yeniden eğit ve Kasım tahminlerini kaydet** yeni bir geçmiş kaydı
oluşturur. Tahminler saatlik grafikte, modellerin MAE/RMSE/R² değerleri ise
kirletici başına karşılaştırma tablosunda gösterilir.

Yeni saatlik tablolar:

- `air_quality_hourly_observations`: zaman damgası ve altı kaynak kirleticisi.
- `hourly_forecast_runs`: eğitim/test aralıkları, çalışma zamanı, kaynak
  parmak izi ve yöntem sürümü.
- `hourly_forecasts`: çalışma, saat, model ve kirletici başına tahmin ve
  karşılaştırılan gerçek değer.
- `hourly_model_metrics`: çalışma, model ve kirletici başına MAE, RMSE, R² ve
  eşleşen saat sayısı.

## Testler

Hosted PostgreSQL gerektirmeyen testleri çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Dağıtım

Streamlit Community Cloud'da `streamlit_app.py` giriş dosyasını seçin ve hosted
PostgreSQL bağlantısını uygulamanın **Secrets** alanında `DATABASE_URL` olarak
tanımlayın. Gizli bağlantı bilgisini GitHub'a veya kaynak dosyalara yazmayın.
