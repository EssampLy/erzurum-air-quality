# Erzurum Hava Kalitesi Tahmini

Python, Streamlit ve hosted PostgreSQL kullanan uygulama; CSV verisini
veritabanına aktarır, SVR, Random Forest Regressor ve LSTM modellerini eğitir,
Kasım 2026 tahminlerini gerçek değerlerle karşılaştırır ve sonuçları PostgreSQL'e
kaydeder.

## Veri kapsamı

Arşivdeki `data\erzurum-air-quality.csv`, 4.326 günlük kayıt ve şu sütunları
içerir: `date`, `pm25`, `pm10`, `o3`, `no2`, `so2`, `co`. Dosyada meteoroloji
değişkenleri veya saatlik ölçümler yoktur. Bu nedenle uygulama saatlik ya da
gerçek anlamda 24 saat çözünürlüklü tahmin değil, altı kirletici için günlük
tahmin yapar. Veritabanına yalnızca **2024-01-01–2026-11-30** tarih aralığındaki
945 kaynak satırı alınır. Eğitim penceresi **2024-01-01–2026-10-31** (iki uç
tarih dahil), test penceresi ise **2026-11-01–2026-11-30** tarihlerini kapsar.
Kasım için altı hedefin tümünde 30 günlük gerçek değer bulunur. Eğitim
penceresindeki eksik gün/değerler yalnızca eğitim verisi içinden doldurulur;
Kasım gerçekleri model eğitiminde kullanılmaz.

## Öğretmen için Windows kurulumu

### 1. Arşivi çıkarın

ZIP dosyasını Windows Gezgini ile bir klasöre çıkarın. Örneğin:
`C:\Projects\Erzurum-Hava-Kalitesi`.

### 2. Python ortamını hazırlayın

Python 3.11 önerilir. Proje klasöründe PowerShell açın ve sanal ortamı oluşturup
bağımlılıkları yükleyin:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Windows'ta `py` başlatıcısı yoksa `py -3.11` yerine kurulu Python 3.11'in
`python` komutunu kullanın.

### 3. Hosted PostgreSQL bağlantısını ayarlayın

Neon, Supabase veya başka bir hosted PostgreSQL sağlayıcısında bir veritabanı
oluşturun ve sağlayıcının bağlantı URL'sini alın. Proje klasöründe örnek ayar
dosyasını kopyalayın:

```powershell
Copy-Item .env.example .env
notepad .env
```

`.env` içindeki örnek `DATABASE_URL` değerini sağlayıcının gerçek bağlantı
bilgisiyle değiştirin. Biçim örneği:

```text
DATABASE_URL=postgresql+psycopg://KULLANICI:SIFRE@SUNUCU:5432/VERITABANI?sslmode=require
```

Sağlayıcının verdiği URL'yi kullanın; özel karakter içeren kullanıcı adı/şifre
URL-encoded olmalıdır. Gerçek `.env` ve bağlantı bilgileri ZIP'e dahil edilmez.
`.env.example` yalnızca yer tutucu şablondur. Aynı hosted veritabanını
kullanacaksanız bağlantı bilgisini ZIP'ten ayrı, güvenli bir kanaldan paylaşın.
Alternatif olarak öğretmen kendi veritabanını açıp kendi `DATABASE_URL` değerini
kullanabilir. Uygulama yerel SQLite veya başka bir yerel veritabanına düşmez.

### 4. Tabloları oluşturup CSV'yi yükleyin

`.env` dosyasındaki bağlantı hazırken proje klasöründe:

```powershell
.\.venv\Scripts\python.exe -m air_quality.bootstrap
```

Komut tabloları oluşturur ve arşivdeki CSV'yi tarihe göre PostgreSQL'e ekler.
Komut önce CSV'yi aralık, eğitim verisi ve Kasım gerçekleri bakımından doğrular;
sonra tek bir transaction içinde yalnızca `air_quality_observations` tablosunda
2024-01-01'den eski veya 2026-11-30'dan yeni kayıtları siler ve aralık içi CSV
satırlarını tarihe göre upsert eder. Kaydedilen tarih kümesi kaynakla eşleşmezse
transaction geri alınır; kısmi temizlik/yükleme bırakılmaz. Tekrar çalıştırılması
güvenlidir. Başka tablolar, tahmin geçmişi ve çalışma kayıtları silinmez. CSV'yi
Streamlit arayüzünden yüklemek gerekmez; uygulama her yeni başlangıçta aynı
doğrulanmış bootstrap işlemini yapar.

### 5. Uygulamayı başlatın

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Tarayıcıda açılan sayfa veritabanındaki kayıt aralığını, model metriklerini ve
Kasım tahminleri ile gerçek değerleri gösterir. İlk çalışmada modeller eğitilir
ve tahminler PostgreSQL'e kaydedilir. Daha sonra **Modelleri yeniden eğit ve
tahminleri kaydet** düğmesiyle yeni bir çalışma başlatabilirsiniz.

## Kayıtlar ve karşılaştırma

- `air_quality_observations`: CSV'den alınan günlük kaynak kayıtları.
- `forecast_runs`: eğitim/test tarih aralıkları ve çalıştırma zaman damgaları.
- `forecasts`: model, kirletici ve gün bazında tahmin ile gerçek değer.
- `model_metrics`: hedef/model başına MAE, RMSE, R² ve karşılaştırılan gün sayısı.
- `aqi_daily_forecasts`: model/gün bazında genel HKİ, kategori, baskın kirletici,
  alt indeksler ve gerçek değerlerle karşılaştırma.
- `aqi_model_metrics`: model başına HKİ MAE, RMSE, R² ve kategori uyumu.
- `aqi_run_metadata`: her çalışmanın HKİ hesaplama sürümü ve birim temelini
  kaydeder; birim/hesaplama değişikliklerinde eski çalışma güncel sayılmaz.

Streamlit tablosunda her kirletici için en düşük MAE'li model ayrıca işaretlenir;
ayrıca genel HKİ için her modelin MAE ve RMSE değerlerini aynı puan ölçeğinde
gösteren dikey, gruplanmış sütun grafiği sunulur. Modeller MAE'ye göre sıralanır;
MAE ve RMSE'de düşük değer daha iyidir. Günlük tahmin/gerçek HKİ grafiği ve
seçilen günün model-kategori tablosu da gösterilir. Sonuçlar yalnızca Kasım
2026'daki tek bir test dönemi için geçerlidir; düşük veya negatif R² değerleri
model uyumunun sınırlı olduğunu gösterir.

### HKİ/AQI varsayımları ve sınırlamalar

CSV başlıkları birimleri belirtmiyor; kullanıcı birimleri şu şekilde doğruladı:
PM2.5/PM10 **µg/m³**, O₃/SO₂/NO₂ **ppb**, CO **ppm**. Hesaplamada PM değerleri
doğrudan kullanılır; O₃ ppb'den ppm'e çevrilir (1000'e bölünür), NO₂ ve SO₂
ppb değerleri ile CO ppm değeri EPA kırılma noktalarına doğrudan uyar. Gazlar
için sıcaklık/basınç varsayımı veya kütle-birim dönüşümü yapılmaz.

Arayüzdeki HKİ, resmî EPA AQI, doğrulanmış sağlık yönlendirmesi veya mevzuata
uygun ölçüm değil; **EPA kırılma noktalarına dayalı gösterim amaçlı tahmindir**.
Veriler günlük ortalamadır; EPA'nın kirleticiye özel pencerelerini (ör. PM için
24 saat, ozon için 8 saat) ve gerekli saatlik gözlemleri doğrulamaya yetmez.
Sonuçları resmî hava kalitesi değeri olarak kullanmayın.

Hesaplama ABD AQI kırılma noktaları ve kategori ölçeğine dayanır:
[AirNow AQI temelleri](https://www.airnow.gov/aqi/aqi-basics/),
[kirleticiye göre zaman pencereleri](https://www.airnow.gov/aqi/aqi-basics/using-air-quality-index/)
ve [günlük AQI teknik belgesi](https://www.airnow.gov/publications/air-quality-index/technical-assistance-document-for-reporting-the-daily-aqi/).
Şema kurulumu mevcut kayıt tablolarını korur; yeni HKİ tablolarını `create_all`
ile ekler ve mevcut çalıştırmalar altı kirletici/HKİ kayıtlarını içermiyorsa
veya eğitim tarihleri yeni pencereyle eşleşmiyorsa yeni bir değerlendirme
çalıştırması oluşturur. HKİ hesaplama sürümü/birim temeli de doğrulanır; eski
birim varsayımıyla yapılmış çalışmalar yeniden kullanılmaz. Eski çalışma/audit
geçmişi korunur; daraltılmış aralık temizliği yalnızca ham gözlem tablosuna
uygulanır.

## Testleri çalıştırma

Hosted PostgreSQL bağlantısı olmadan, proje klasöründe:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Testler model/evaluasyon akışı için sentetik veri kullanır ve canlı veritabanı
gerektirmez.

## Güvenlik ve dağıtım notları

Proje ZIP'i uygulama kodunu, testleri, bağımlılık listesini, bu README'yi,
`.env.example` şablonunu ve istenen CSV veri varlığını içerir. Gerçek `.env`,
veritabanı kimlik bilgileri, sanal ortamlar, önbellekler ve geçici dosyalar
paketlenmez. Veritabanını ve erişim bilgilerini proje sahibi hosted PostgreSQL
sağlayıcısında oluşturup yönetmelidir; bu arşiv üçüncü taraf hesap veya
veritabanı oluşturmaz.

### Streamlit Community Cloud dağıtımı

Kaynak kodu `https://github.com/EssampLy/erzurum-air-quality` herkese açık
GitHub deposunda tutulur. Uygulamayı web linki olarak yayımlamak için:

1. [Streamlit Community Cloud](https://share.streamlit.io/) hesabınızla giriş
   yapın ve **Create app** seçin.
2. Depo olarak `EssampLy/erzurum-air-quality`, branch olarak `main`, ana dosya
   yolu olarak `streamlit_app.py` seçin.
3. Gelişmiş ayarlardaki **Secrets** alanına, kendi hosted PostgreSQL
   sağlayıcınızın bağlantısını şu TOML biçiminde ekleyin:

   ```toml
   DATABASE_URL = "postgresql+psycopg://KULLANICI:SIFRE@SUNUCU:5432/VERITABANI?sslmode=require"
   ```

   Gerçek bağlantı bilgisini GitHub deposuna, PowerPoint'e veya kaynak koda
   yazmayın. Streamlit Cloud Secrets, `DATABASE_URL` değerini uygulamaya
   güvenli biçimde sağlar.
4. **Deploy** seçin. İlk açılışta uygulama tabloları oluşturur, CSV'yi
   veritabanına yükler ve modelleri çalıştırır. Deploy tamamlanınca Cloud'un
   verdiği gerçek uygulama URL'sini kopyalayıp PowerPoint metnine hyperlink
   olarak ekleyin; bu URL deploy edilmeden önce belirlenemez.

Streamlit Community Cloud hesabında ilk dağıtımın onaylanması ve Secrets
değerinin girilmesi hesap sahibi tarafından yapılmalıdır. Bu adımlar
tamamlanmadan herkese açık uygulama URL'si oluşmaz.
