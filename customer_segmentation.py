
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
import os
warnings.filterwarnings('ignore')

# Create graph directory if it doesn't exist
os.makedirs('graph', exist_ok=True)

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Load and explore data
df = pd.read_csv("Mall_Customers.csv")

print("="*60)
print("CUSTOMER SEGMENTATION ANALYSIS")
print("="*60)

print("\nFirst few records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())

plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=20)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.savefig('graph/00_age_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6,4))

sns.countplot(x='Gender', data=df)

plt.title("Gender Distribution")
plt.savefig('graph/00_gender_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(8,5))

sns.histplot(df['Annual Income (k$)'], bins=20)

plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Count")

plt.savefig('graph/00_income_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(8,5))

sns.histplot(df['Spending Score (1-100)'], bins=20)

plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Count")

plt.savefig('graph/00_spending_score_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10,6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    data=df
)

plt.title("Income vs Spending Score")

plt.savefig('graph/00_income_vs_spending.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6,4))

numeric_df = df.select_dtypes(include=['number'])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Matrix")

plt.savefig('graph/00_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# Prepare features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].copy()

# Elbow Method to find optimal clusters
print("\n" + "="*60)
print("DETERMINING OPTIMAL NUMBER OF CLUSTERS")
print("="*60)

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker='o', linewidth=2, markersize=8)
plt.title("Elbow Method For Optimal K", fontsize=14, fontweight='bold')
plt.xlabel("Number of Clusters (K)", fontsize=12)
plt.ylabel("WCSS (Within-Cluster Sum of Squares)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graph/01_elbow_method.png', dpi=300, bbox_inches='tight')
plt.close()

# Apply KMeans with optimal clusters
print("\nPerforming K-Means Clustering with k=5...")
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

print("Clustering completed!")
print(f"\nCluster distribution:")
print(df['Cluster'].value_counts().sort_index())

# Analyze cluster characteristics
print("\n" + "="*60)
print("CLUSTER CHARACTERISTICS ANALYSIS")
print("="*60)

cluster_stats = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].agg(['mean', 'std', 'min', 'max'])
print("\nDetailed Statistics by Cluster:")
print(cluster_stats)

# Create segment profiles
segment_profiles = df.groupby('Cluster').agg({
    'CustomerID': 'count',
    'Age': 'mean',
    'Annual Income (k$)': 'mean',
    'Spending Score (1-100)': 'mean'
}).round(2)
segment_profiles.columns = ['Count', 'Avg Age', 'Avg Income', 'Avg Spending Score']
print("\nSegment Summary:")
print(segment_profiles)

# Define segment names based on characteristics
segment_names = {}
for cluster in range(5):
    avg_income = df[df['Cluster'] == cluster]['Annual Income (k$)'].mean()
    avg_spending = df[df['Cluster'] == cluster]['Spending Score (1-100)'].mean()
    
    if avg_income > df['Annual Income (k$)'].median() and avg_spending > df['Spending Score (1-100)'].median():
        segment_names[cluster] = "High-Value Spenders"
    elif avg_income > df['Annual Income (k$)'].median() and avg_spending <= df['Spending Score (1-100)'].median():
        segment_names[cluster] = "High-Income Low-Spenders"
    elif avg_income <= df['Annual Income (k$)'].median() and avg_spending > df['Spending Score (1-100)'].median():
        segment_names[cluster] = "Low-Income High-Spenders"
    else:
        segment_names[cluster] = "Budget-Conscious Shoppers"

print("\nSegment Names/Profiles:")
for cluster, name in segment_names.items():
    print(f"  Cluster {cluster}: {name}")

# Visualize clusters in 2D space
plt.figure(figsize=(12, 8))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
for cluster in range(5):
    cluster_data = df[df['Cluster'] == cluster]
    plt.scatter(
        cluster_data['Annual Income (k$)'],
        cluster_data['Spending Score (1-100)'],
        c=colors[cluster],
        label=f'Cluster {cluster}: {segment_names[cluster]}',
        s=100,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )

# Plot cluster centers
centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=400, 
            edgecolors='black', linewidth=2, label='Centroids')

plt.title("Customer Segments - Income vs Spending Score", fontsize=14, fontweight='bold')
plt.xlabel("Annual Income (k$)", fontsize=12)
plt.ylabel("Spending Score (1-100)", fontsize=12)
plt.legend(loc='best', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graph/02_cluster_visualization.png', dpi=300, bbox_inches='tight')
plt.close()

# Visualize cluster characteristics
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Age by Cluster
axes[0, 0].bar(range(5), [df[df['Cluster']==i]['Age'].mean() for i in range(5)], color=colors, edgecolor='black')
axes[0, 0].set_title('Average Age by Cluster', fontweight='bold')
axes[0, 0].set_xlabel('Cluster')
axes[0, 0].set_ylabel('Average Age')
axes[0, 0].grid(True, alpha=0.3, axis='y')

# Income by Cluster
axes[0, 1].bar(range(5), [df[df['Cluster']==i]['Annual Income (k$)'].mean() for i in range(5)], color=colors, edgecolor='black')
axes[0, 1].set_title('Average Income by Cluster', fontweight='bold')
axes[0, 1].set_xlabel('Cluster')
axes[0, 1].set_ylabel('Average Income (k$)')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Spending Score by Cluster
axes[1, 0].bar(range(5), [df[df['Cluster']==i]['Spending Score (1-100)'].mean() for i in range(5)], color=colors, edgecolor='black')
axes[1, 0].set_title('Average Spending Score by Cluster', fontweight='bold')
axes[1, 0].set_xlabel('Cluster')
axes[1, 0].set_ylabel('Average Spending Score')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Cluster sizes
axes[1, 1].bar(range(5), df['Cluster'].value_counts().sort_index().values, color=colors, edgecolor='black')
axes[1, 1].set_title('Cluster Sizes', fontweight='bold')
axes[1, 1].set_xlabel('Cluster')
axes[1, 1].set_ylabel('Number of Customers')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('graph/03_cluster_characteristics.png', dpi=300, bbox_inches='tight')
plt.close()

# Gender distribution in clusters
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for cluster in range(5):
    cluster_data = df[df['Cluster'] == cluster]
    gender_counts = cluster_data['Gender'].value_counts()
    axes[cluster].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
                      colors=['#FF69B4', '#4169E1'], startangle=90)
    axes[cluster].set_title(f'Cluster {cluster}: {segment_names[cluster]}\n({len(cluster_data)} customers)', 
                             fontweight='bold')

# Remove the extra subplot
fig.delaxes(axes[5])
plt.tight_layout()
plt.savefig('graph/04_gender_distribution_by_cluster.png', dpi=300, bbox_inches='tight')
plt.close()

# Detailed segment insights
print("\n" + "="*60)
print("DETAILED SEGMENT INSIGHTS & RECOMMENDATIONS")
print("="*60)

for cluster in range(5):
    cluster_data = df[df['Cluster'] == cluster]
    print(f"\n{'='*60}")
    print(f"CLUSTER {cluster}: {segment_names[cluster]}")
    print(f"{'='*60}")
    print(f"Segment Size: {len(cluster_data)} customers ({len(cluster_data)/len(df)*100:.1f}%)")
    print(f"Gender Split: {cluster_data['Gender'].value_counts().to_dict()}")
    print(f"Age Range: {cluster_data['Age'].min():.0f} - {cluster_data['Age'].max():.0f} years (Avg: {cluster_data['Age'].mean():.1f})")
    print(f"Income Range: ${cluster_data['Annual Income (k$)'].min():.0f}k - ${cluster_data['Annual Income (k$)'].max():.0f}k (Avg: ${cluster_data['Annual Income (k$)'].mean():.1f}k)")
    print(f"Spending Score Range: {cluster_data['Spending Score (1-100)'].min():.0f} - {cluster_data['Spending Score (1-100)'].max():.0f} (Avg: {cluster_data['Spending Score (1-100)'].mean():.1f})")
    
    # Business recommendations
    if avg_income > df['Annual Income (k$)'].quantile(0.75) and avg_spending > df['Spending Score (1-100)'].quantile(0.75):
        print("Recommendation: Premium tier - VIP programs, exclusive offers, personalized services")
    elif avg_income > df['Annual Income (k$)'].quantile(0.75) and avg_spending <= df['Spending Score (1-100)'].quantile(0.25):
        print("Recommendation: Convert to spenders - Bundle deals, loyalty programs, targeted promotions")
    elif avg_income <= df['Annual Income (k$)'].quantile(0.25) and avg_spending > df['Spending Score (1-100)'].quantile(0.75):
        print("Recommendation: Affordable premium - Value-for-money products, budget-friendly premium options")
    else:
        print("Recommendation: Entry-level focus - Discount campaigns, student/first-time buyer programs")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
