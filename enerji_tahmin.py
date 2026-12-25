from pathlib import Path
# YSA Enerji Tahmin Quiz
# Gerekli kutuphaneler: pip install tensorflow scikit-learn pandas matplotlib joblib

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

# 1) Tekrarlanabilirlik
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 2) En az 500 satirlik sentetik veri seti
n = 700
sicaklik = np.random.uniform(10, 38, n)
kisi = np.random.randint(1, 7, n)
cihaz = np.random.randint(2, 16, n)
kullanim = np.random.uniform(1, 12, n)

# Sicaklik uctukca klima/isitma ihtiyaci, kisi/cihaz/kullanim arttikca tuketim artar.
sicaklik_etkisi = 0.10 * np.abs(sicaklik - 22)
enerji = (
    1.2
    + 0.32 * kisi
    + 0.42 * cihaz
    + 0.78 * kullanim
    + sicaklik_etkisi
    + np.random.normal(0, 0.45, n)
)
enerji = np.maximum(enerji, 0.5)

df = pd.DataFrame({
    "Ortam sicakligi (C)": sicaklik,
    "Evde bulunan kisi sayisi": kisi,
    "Aktif elektronik cihaz sayisi": cihaz,
    "Ortalama cihaz kullanim suresi (saat)": kullanim,
    "Gunluk enerji tuketimi (kWh)": enerji
})
df.to_csv("enerji_veri_seti.csv", index=False)
print("\nVeri seti kaydedildi: enerji_veri_seti.csv")
print(df.head())
print("Satir sayisi:", len(df))

# 3) Veri on isleme
data = pd.read_csv("enerji_veri_seti.csv")
print("\nEksik veri sayilari:\n", data.isnull().sum())

X = data.drop("Gunluk enerji tuketimi (kWh)", axis=1).values
y = data["Gunluk enerji tuketimi (kWh)"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # scaler sadece egitim verisine fit edilir
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "enerji_scaler.pkl")

# 4) YSA mimarisi
def model_olustur(loss_name):
    model = Sequential([
        Input(shape=(4,)),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(1, activation="linear")
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=loss_name,
        metrics=["mae", "mse"]
    )
    return model

# Ayni baslangic agirliklarini iki modele kopyala
tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
base_model = model_olustur("mse")
initial_weights = base_model.get_weights()

model_mse = model_olustur("mse")
model_mse.set_weights(initial_weights)

model_mae = model_olustur("mae")
model_mae.set_weights(initial_weights)

print("\nMODEL OZETI (MSE modeli):")
model_mse.summary()
print("Toplam parametre:", model_mse.count_params())

# 5) Egitim
common_args = dict(
    x=X_train_scaled,
    y=y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.20,
    verbose=1,
    shuffle=True
)
history_mse = model_mse.fit(**common_args)
history_mae = model_mae.fit(**common_args)

# 6) Ayni test verisinde performans
def metrikler(model, X_eval, y_true):
    pred = model.predict(X_eval, verbose=0).reshape(-1)
    mse = mean_squared_error(y_true, pred)
    mae = mean_absolute_error(y_true, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, pred)
    return pred, {"MSE": mse, "MAE": mae, "RMSE": rmse, "R2": r2}

pred_mse, scores_mse = metrikler(model_mse, X_test_scaled, y_test)
pred_mae, scores_mae = metrikler(model_mae, X_test_scaled, y_test)

results = pd.DataFrame([scores_mse, scores_mae], index=["MSE kaybiyla egitilen", "MAE kaybiyla egitilen"])
print("\nTEST SONUCLARI:\n", results.round(4))
results.to_csv("model_karsilastirma_sonuclari.csv")

# Egitim ve dogrulama kayip grafigi
plt.figure(figsize=(10, 5))
plt.plot(history_mse.history["loss"], label="MSE egitim")
plt.plot(history_mse.history["val_loss"], label="MSE dogrulama")
plt.plot(history_mae.history["loss"], label="MAE egitim")
plt.plot(history_mae.history["val_loss"], label="MAE dogrulama")
plt.xlabel("Epoch")
plt.ylabel("Kayip")
plt.title("Egitim ve dogrulama kayiplari")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("egitim_kayip_grafigi.png", dpi=150)
plt.show()

# Gercek-tahmin karsilastirma grafigi
plt.figure(figsize=(7, 6))
plt.scatter(y_test, pred_mse, alpha=0.7, label="MSE modeli")
plt.scatter(y_test, pred_mae, alpha=0.7, label="MAE modeli")
low = min(y_test.min(), pred_mse.min(), pred_mae.min())
high = max(y_test.max(), pred_mse.max(), pred_mae.max())
plt.plot([low, high], [low, high], "k--", label="Ideal tahmin")
plt.xlabel("Gercek tuketim (kWh)")
plt.ylabel("Tahmin (kWh)")
plt.title("Gercek ve tahmin edilen enerji tuketimi")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("gercek_tahmin_karsilastirma.png", dpi=150)
plt.show()

# Ortak test metriklerinde MSE daha dusuk olani sec
best_name = "mse" if scores_mse["MSE"] <= scores_mae["MSE"] else "mae"
best_model = model_mse if best_name == "mse" else model_mae
best_model.save("enerji_tahmin_modeli.keras")
print("\nSecilen model:", best_name.upper(), "(test MSE daha dusuk)")
print("Model enerji_tahmin_modeli.keras olarak kaydedildi.")
print("Olcekleyici enerji_scaler.pkl olarak kaydedildi.")

# 7) Kaydedilen modeli yeniden yukle ve 3 senaryo tahmin et
loaded_model = tf.keras.models.load_model("enerji_tahmin_modeli.keras")
loaded_scaler = joblib.load("enerji_scaler.pkl")

senaryolar = pd.DataFrame([
    [22, 2, 5, 4],
    [30, 4, 10, 7],
    [15, 3, 7, 5.5]
], columns=[
    "Ortam sicakligi (C)",
    "Evde bulunan kisi sayisi",
    "Aktif elektronik cihaz sayisi",
    "Ortalama cihaz kullanim suresi (saat)"
])
senaryo_scaled = loaded_scaler.transform(senaryolar.values)
tahminler = loaded_model.predict(senaryo_scaled, verbose=0).reshape(-1)

print("\n3 EV SENARYOSU TAHMINLERI:")
for i, tahmin in enumerate(tahminler, start=1):
    print(f"Senaryo {i}: {tahmin:.2f} kWh/gun")
senaryolar["Tahmin edilen tuketim (kWh)"] = tahminler
senaryolar.to_csv("uc_ev_senaryosu_tahminleri.csv", index=False)

# 8) README ve degerlendirme cevaplari
readme = f"""# YSA-Enerji-Tahmin-Quiz

## Projenin amaci
Akilli evlerde sicaklik, kisi sayisi, aktif cihaz sayisi ve kullanim suresinden gunluk enerji tuketimini (kWh) tahmin etmek.

## Veri seti
700 satir sentetik veri. Enerji tuketimi; kisi, cihaz, kullanim suresi ve sicakliktan uzaklasma arttikca artacak sekilde, kucuk rastgele hata eklenerek olusturulmustur.

## Model mimarisi
4 giris ozelligi -> 64 ReLU -> 32 ReLU -> 16 ReLU -> 1 Linear cikis.
Toplam parametre: {model_mse.count_params()}.
Optimizer: Adam, learning rate: 0.001, epoch: 20, batch size: 32, validation split: 0.20.

## Karsilastirma
{results.round(4).to_string()}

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
"""
Path("README.md").write_text(readme, encoding="utf-8")
print("\nREADME.md olusturuldu. Tum dosyalar calisma klasorune kaydedildi.")
