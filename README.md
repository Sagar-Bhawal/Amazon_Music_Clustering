# 🎵 Amazon Music Clustering using K-Means

## 📌 Project Overview

This project focuses on clustering Amazon Music tracks into meaningful groups using audio characteristics such as danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, and duration.

The objective is to identify hidden listening patterns and segment songs into distinct categories that can be used for music recommendation systems, playlist generation, and business decision-making.

---

## 🎯 Problem Statement

Music streaming platforms contain millions of songs with diverse characteristics. Understanding similarities between tracks can improve:

* Personalized recommendations
* Playlist generation
* Content categorization
* User engagement
* Listening experience

This project applies **K-Means Clustering** to group songs with similar audio properties into meaningful clusters.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Plotly
* Scikit-Learn
* Streamlit

---

## 📂 Dataset

The dataset contains Amazon Music tracks and their audio features.

### Features Used

| Feature          | Description                            |
| ---------------- | -------------------------------------- |
| danceability     | Suitability of a track for dancing     |
| energy           | Intensity and activity level           |
| loudness         | Overall loudness of a song             |
| speechiness      | Presence of spoken words               |
| acousticness     | Confidence measure of acoustic content |
| instrumentalness | Likelihood of containing no vocals     |
| liveness         | Presence of audience/performance       |
| valence          | Musical positivity                     |
| tempo            | Beats per minute (BPM)                 |
| duration_ms      | Track duration in milliseconds         |

---

## 🔍 Exploratory Data Analysis (EDA)

The following visualizations were performed:

* Danceability Distribution
* Energy Distribution
* Tempo Distribution
* Popularity Distribution
* Feature Correlation Heatmap
* Energy vs Danceability
* Popularity vs Energy

### Key Findings

* Most songs exhibit moderate to high danceability.
* Energy and loudness are positively correlated.
* Acousticness and energy show negative correlation.
* Popularity is distributed across multiple audio profiles.

---

## ⚙️ Feature Engineering

### Feature Matrix

A feature matrix was created using the selected audio attributes:

```python
features = [
    'danceability',
    'energy',
    'loudness',
    'speechiness',
    'acousticness',
    'instrumentalness',
    'liveness',
    'valence',
    'tempo',
    'duration_ms'
]
```

### Feature Scaling

StandardScaler was applied to normalize all features before clustering.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

---

## 🤖 K-Means Clustering

### Elbow Method

The Elbow Method was used to determine the optimal number of clusters.

### Silhouette Analysis

Silhouette Score was calculated to validate cluster separation quality.

### Final Model

```python
KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
```

---

## 📊 PCA Visualization

Principal Component Analysis (PCA) was applied to reduce dimensionality and visualize clusters.

### Variance Explained

| Component | Variance |
| --------- | -------- |
| PC1       | 27.08%   |
| PC2       | 18.82%   |
| Total     | 45.90%   |

---

## 🎵 Cluster Analysis

### Cluster 0 – Party & Mainstream Hits

Characteristics:

* High energy
* High danceability
* Positive mood
* Low acousticness

Examples:

* Pop
* Dance
* EDM

---

### Cluster 1 – Acoustic & Chill Tracks

Characteristics:

* High acousticness
* Lower energy
* Relaxed listening experience

Examples:

* Acoustic Pop
* Folk
* Singer-Songwriter

---

### Cluster 2 – Spoken Word & Vocal Content

Characteristics:

* Extremely high speechiness
* Short duration
* Speech-oriented content

Examples:

* Podcasts
* Interviews
* Comedy Clips

---

### Cluster 3 – Instrumental & Ambient Music

Characteristics:

* High instrumentalness
* Minimal vocals
* Calm atmosphere

Examples:

* Classical Music
* Ambient Tracks
* Study Music

---

## 💡 Business Insights

### Recommendation 1

Use Cluster 0 for:

* Trending Playlists
* Workout Mixes
* Radio Recommendations

### Recommendation 2

Use Cluster 1 for:

* Relaxation Playlists
* Coffee House Sessions
* Acoustic Collections

### Recommendation 3

Use Cluster 2 for:

* Podcast Discovery
* Spoken Content Recommendations

### Recommendation 4

Use Cluster 3 for:

* Focus Music
* Meditation Playlists
* Instrumental Collections

---

## 🖥️ Streamlit Dashboard

The interactive dashboard includes:

### Overview

* Total Songs
* Total Artists
* Total Clusters
* Cluster Distribution

### Cluster Analysis

* PCA Visualization
* Cluster Profile Table

### Song Explorer

* Browse songs by cluster

### Recommendations

* Cluster-based song recommendations

---

## 🚀 Running the Project

### Clone Repository

```bash
git clone https://github.com/your-username/Amazon_Music_Clustering.git
cd Amazon_Music_Clustering
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Streamlit Dashboard

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
Amazon_Music_Clustering/
│
├── app.py
├── clustered_songs.csv
├── requirements.txt
├── README.md
│
├── notebooks/
│   └── Amazon_Music_Clustering.ipynb
│
└── outputs/
    ├── elbow_method.png
    ├── pca_cluster_plot.png
    └── correlation_heatmap.png
```

---

## 📈 Future Improvements

* Content-based recommendation system
* Hybrid recommendation engine
* Real-time music clustering
* Genre prediction
* Deep learning-based song embeddings

---

## 👨‍💻 Author

**Sagar Bhawal**

Data Science & Machine Learning Enthusiast

Projects:

* Luxury Housing Sales Analysis
* PhonePe Data Analysis
* Content Monetization Modeler
* Amazon Music Clustering
* Comment Toxicity Classification

---

## ⭐ Conclusion

This project successfully applied K-Means Clustering to segment Amazon Music tracks into four meaningful groups. The resulting clusters provide valuable insights for recommendation systems, playlist generation, and business decision-making while demonstrating practical applications of unsupervised machine learning.
