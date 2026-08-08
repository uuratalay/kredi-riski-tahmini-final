# Kredi Riski Tahmini — Uçtan Uca Makine Öğrenmesi Final Ödevi

## Amaç
Bu proje, bir kredi başvurusunun **temerrüde düşüp düşmeyeceğini** (`default`)
tahmin eden uçtan uca bir makine öğrenmesi akışını uygular: veri inceleme →
eksik/aykırı değer analizi → encoding & ölçekleme → özellik mühendisliği →
özellik seçimi → train/validation/test bölme → 5 farklı model → validation
karşılaştırması → GridSearchCV ile hiperparametre ayarlama → test seti
değerlendirmesi → sonuç yorumu ve açıklanabilirlik (bonus).

## Problem Türü
**İkili sınıflandırma.** Hedef değişken `default`: `0` = krediyi ödedi,
`1` = temerrüde düştü.

## Veri Seti
Ders kapsamında paylaşılan bir veri seti bulunmadığı için, gerçekçi
varsayımlara dayanan **600 satırlık sentetik bir kredi başvurusu veri seti**
script içinde üretilmektedir (`create_dataset` fonksiyonu). Sütunlar:

| Sütun | Açıklama |
|---|---|
| yas | Başvuran yaşı |
| aylik_gelir | Aylık gelir (TL) |
| kredi_notu | 300–900 arası kredi notu |
| calisma_yili | Toplam çalışma süresi (yıl) |
| mevcut_borc | Mevcut toplam borç |
| kredi_tutari | Talep edilen kredi tutarı |
| egitim_durumu | Lise / Lisans / Yüksek Lisans / Doktora |
| medeni_durum | Bekar / Evli / Boşanmış |
| ev_sahipligi | Kira / Ev Sahibi / Aile Yanında |
| **default** | Hedef değişken (0/1) |

`default` olasılığı; düşük kredi notu, yüksek borç/gelir oranı ve yüksek
kredi/gelir oranı ile pozitif ilişkili olacak şekilde kurgulanmıştır,
böylece modellerin öğrenebileceği gerçekçi bir sinyal oluşur.

## Nasıl Çalıştırılır
```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
python credit_risk_prediction.py
```

## Akış Özeti
1. **Veri inceleme:** ilk satırlar, satır/sütun sayısı, veri tipleri, temel
   istatistikler (`describe`), hedef değişken dağılımı, eksik değerler.
2. **Eksik değer temizliği:** `aylik_gelir` ve `kredi_notu` medyan ile
   dolduruldu.
3. **Aykırı değer analizi:** `kredi_tutari` üzerinde IQR yöntemiyle üst
   sınır belirlenip aykırı değerler bu sınıra sabitlendi (capping) —
   veri kaybı yaşanmadan etkisi azaltıldı.
4. **Özellik mühendisliği (2+):**
   - `borc_gelir_orani` = mevcut_borc / aylik_gelir
   - `kredi_gelir_orani` = kredi_tutari / aylik_gelir
   - `kredi_notu_grubu` = kredi notuna göre kategorik risk grubu
5. **Encoding:** kategorik sütunlar One-Hot Encoding ile sayısala çevrildi.
6. **Özellik seçimi:** hedef değişkenle mutlak korelasyonu en yüksek 10
   öznitelik seçildi (korelasyon tabanlı, yorumlanabilir bir yaklaşım).
7. **Bölme:** stratify ile %60 train / %20 validation / %20 test.
8. **Ölçekleme:** `StandardScaler`, yalnızca train setine fit edildi.
9. **Modelleme (5 model):** Logistic Regression, KNN, Decision Tree,
   Random Forest, SVM (RBF) — validation setinde accuracy, precision,
   recall, F1-score ile karşılaştırıldı.
10. **Hiperparametre ayarlama:** validation F1-score'a göre en iyi model
    seçilip `GridSearchCV` (5-fold, F1 skorlanarak) ile ayarlandı.
11. **Test değerlendirmesi:** ayarlanmış model test setinde confusion
    matrix ve aynı metriklerle değerlendirildi.
12. **Bonus açıklanabilirlik:** modele göre `feature_importances_` veya
    lojistik regresyon katsayıları yazdırıldı.

## Sonuç Yorumu
Veri setinde sınıflar dengesiz olmadığı için (default oranı ~%40'a yakın)
model seçimi yine de tutarlılık açısından **F1-score** üzerinden yapıldı.
Denemelerde genellikle **Logistic Regression**, `borc_gelir_orani`,
`kredi_gelir_orani` ve `kredi_notu` gibi değişkenlerle güçlü ve büyük
ölçüde doğrusal bir ilişki kurabildiği için en iyi/en yakın performansı
gösterdi; Random Forest da yakın bir performansla takip etti. Katsayı
yorumuna göre `kredi_notu` negatif (kredi notu arttıkça risk azalıyor),
`borc_gelir_orani` ve `kredi_gelir_orani` pozitif yönde (oranlar arttıkça
risk artıyor) etkili çıktı — bu, gerçek dünya kredi risk mantığıyla
örtüşmektedir.

**Sınırlılıklar:** veri sentetik olduğu için gerçek kredi verisindeki daha
karmaşık, doğrusal olmayan ilişkileri ve nadir görülen kritik örüntüleri
(örn. dolandırıcılık) tam yansıtmıyor olabilir. Ayrıca örneklem küçük
(600 satır) olduğundan sonuçlar örnekleme göre bir miktar değişkenlik
gösterebilir; gerçek bir uygulamada daha büyük ve gerçek bir veri seti ile
çapraz doğrulamanın genişletilmesi önerilir. Tam sayısal sonuçlar
`python credit_risk_prediction.py` çalıştırıldığında konsola yazdırılır
(`random_state=42` ile sabitlenmiştir, sonuçlar tekrarlanabilirdir).
