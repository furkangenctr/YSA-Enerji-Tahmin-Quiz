# YSA-Enerji-Tahmin-Quiz

## Projenin amaci
Akilli evlerde sicaklik, kisi sayisi, aktif cihaz sayisi ve kullanim suresinden gunluk enerji tuketimini (kWh) tahmin etmek.

## Veri seti
700 satir sentetik veri. Enerji tuketimi; kisi, cihaz, kullanim suresi ve sicakliktan uzaklasma arttikca artacak sekilde, kucuk rastgele hata eklenerek olusturulmustur.

## Model mimarisi
4 giris ozelligi -> 64 ReLU -> 32 ReLU -> 16 ReLU -> 1 Linear cikis.
Toplam parametre: 2945.
Optimizer: Adam, learning rate: 0.001, epoch: 20, batch size: 32, validation split: 0.20.

## Karsilastirma
                          MSE     MAE    RMSE      R2
MSE kaybiyla egitilen  1.8963  1.0981  1.3771  0.8154
MAE kaybiyla egitilen  1.1199  0.8598  1.0582  0.8910

Daha dusuk test MSE degerine sahip model secilerek `enerji_tahmin_modeli.keras` dosyasina kaydedilmistir. Olcekleyici `enerji_scaler.pkl` dosyasindadir.

## Degerlendirme sorulari
1. Bu problem neden regresyondur? Cunku tahmin edilmek istenen gunluk enerji tuketimi sayisal ve surekli bir degerdir.
2. MSE ve MAE farki nedir? MSE hatalarin karelerinin ortalamasini, MAE mutlak hatalarin ortalamasini alir.
3. Buyuk hatalara hangisi daha duyarlidir? MSE; hata kareye alindigi icin buyuk hatalari daha fazla agirliklandirir.
4. Optimizer ve kayip fonksiyonu farki nedir? Kayip fonksiyonu tahmin hatasini olcer; optimizer bu hatayi azaltmak icin model agirliklarini gunceller.
5. Kaydetme ve yeniden yuklemenin avantaji nedir? Modeli yeniden egitmeden kullanmayi, zaman kazandirmayi ve ayni egitilmis modeli tekrar kullanmayi saglar.

## Dosyalar
- `enerji_tahmin.py`: Tum veri olusturma, egitim, test ve kaydetme kodu
- `enerji_veri_seti.csv`: Sentetik veri
- `enerji_tahmin_modeli.keras`: Secilen egitilmis model
- `enerji_scaler.pkl`: Ozellik olcekleyici
- `egitim_kayip_grafigi.png`: Kayip grafigi
- `gercek_tahmin_karsilastirma.png`: Gercek-tahmin grafigi
- `model_karsilastirma_sonuclari.csv`: Test metrikleri
