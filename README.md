# Sentiment Analysis RPJPN 2025–2045 menggunakan IndoBERT + SVM + GridSearch

Proyek ini merupakan implementasi **analisis sentimen** terhadap opini publik di media sosial **X (sebelumnya Twitter)** mengenai **kebijakan Rencana Pembangunan Jangka Panjang Nasional (RPJPN) 2025–2045**.
Metode yang digunakan mengombinasikan **IndoBERT** untuk ekstraksi fitur berbasis transformer dengan **Support Vector Machine (SVM)** sebagai model klasifikasi, serta **GridSearchCV** untuk optimasi hyperparameter.


## 🎯 Tujuan
- Mengumpulkan dan menganalisis opini publik mengenai RPJPN 2025–2045.
- Membangun pipeline analisis sentimen berbasis **IndoBERT + SVM**.
- Mengevaluasi kinerja model dengan **Confusion Matrix** dan metrik evaluasi lainnya (Accuracy, Precision, Recall, F1-score).


## 📊 Metodologi Penelitian
Proyek ini menggunakan pendekatan **SEMMA (Sample, Explore, Modify, Model, Assess)**:
1. **Sample**
   - Crawling data dari X API v2 (periode 2019–2024).
   - Filtering data: hanya bahasa Indonesia, topik terkait RPJPN.
   - Manual labeling: sentimen **positif, negatif, netral**.

2. **Explore**
   - **EDA** (Exploratory Data Analysis): distribusi data per tahun, distribusi label, word cloud, identifikasi outlier.

3. **Modify**
   - Preprocessing: case folding, cleaning (URL, hashtag, mention, angka, tanda baca), normalisasi teks (slang → baku), tokenizing, stopwords removal.
   - Dataset splitting: Train (70%), Validation (20%), Test (10%).

4. **Model**
   - **IndoBERT** fine-tuning (learning rate 2e-5 / 3e-5, epoch 3 / 4, batch size 16 / 32).
   - Ekstraksi embedding vektor [CLS] dari lapisan terakhir IndoBERT.
   - **SVM classifier** dengan optimasi **GridSearchCV** (C = [0.1, 1, 10], kernel = [linear, rbf], gamma = [scale, auto]).

5. **Assess**
   - Evaluasi dengan **Confusion Matrix** dan metrik: Accuracy, Precision, Recall, F1-score.


## 🛠️ Tools & Teknologi
- **Python**
- **Transformers (HuggingFace)** – IndoBERT
- **scikit-learn** – SVM, GridSearchCV, train_test_split
- **imbalanced-learn** – handling imbalance data
- **pandas, seaborn, matplotlib** – data processing & visualization
- **Google Colab (GPU Tesla T4)** – training dan eksperimen
- **Visual Studio Code** – eksplorasi dan manajemen kode lokal


## 👨‍💻 Author

Ahmad Arif – aa2851214@gmail.com
