
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ----------------------------------
# 1. Load trained machine learning model
# ----------------------------------

model_data = joblib.load("isoko_model.pkl")

kmeans = model_data["model"]
scaler = model_data["scaler"]
features = model_data["features"]

# ----------------------------------
# 2. Load and prepare customer dataset
# ----------------------------------

df = pd.read_csv("isoko_customers.csv")

# Remove duplicate records
df = df.drop_duplicates().copy()

# Handle missing values
df[features] = df[features].fillna(df[features].median())

# Scale customer data
X_scaled = scaler.transform(df[features])

# Predict customer clusters
df["Cluster"] = kmeans.predict(X_scaled)

# ----------------------------------
# 3. PCA visualization
# ----------------------------------

pca = PCA(n_components=2)
pca_data = pca.fit_transform(X_scaled)

df["PCA1"] = pca_data[:, 0]
df["PCA2"] = pca_data[:, 1]

# ----------------------------------
# 4. Page configuration
# ----------------------------------

st.set_page_config(
    page_title="Isoko Supermarket Customer Segmentation",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Isoko Supermarket")
st.subheader("Customer Segmentation System")

st.write(
    "This application uses K-Means clustering to identify "
    "different customer groups and support data-driven "
    "marketing decisions."
)

st.divider()

# ----------------------------------
# 5. Customer segmentation overview
# ----------------------------------

st.header("1. Customer Segmentation Overview")

cluster_counts = df["Cluster"].value_counts().sort_index()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(df))
col2.metric("Cluster 0", cluster_counts.get(0, 0))
col3.metric("Cluster 1", cluster_counts.get(1, 0))
col4.metric("Cluster 2", cluster_counts.get(2, 0))

# ----------------------------------
# 6. PCA cluster visualization
# ----------------------------------

st.header("2. PCA Visualization of Customer Clusters")

st.write(
    "The PCA technique reduces the seven customer features "
    "into two principal components to visualize the three "
    "customer clusters."
)

fig, ax = plt.subplots(figsize=(10, 6))

cluster_names = {
    0: "High-Value Customers",
    1: "Low-Spending Customers",
    2: "Frequent and Loyal Customers"
}

for cluster in sorted(df["Cluster"].unique()):
    cluster_data = df[df["Cluster"] == cluster]

    ax.scatter(
        cluster_data["PCA1"],
        cluster_data["PCA2"],
        label=cluster_names[cluster],
        alpha=0.7,
        s=50
    )

ax.set_title("PCA Visualization of Three Customer Clusters")
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.legend()
ax.grid(alpha=0.3)

st.pyplot(fig)
plt.close(fig)

st.write(
    "The first two principal components explain approximately "
    "87.94% of the total variance in the original dataset."
)

# ----------------------------------
# 7. Cluster distribution
# ----------------------------------

st.header("3. Customer Cluster Distribution")

distribution = pd.DataFrame({
    "Cluster": cluster_counts.index,
    "Number of Customers": cluster_counts.values
})

st.bar_chart(
    distribution.set_index("Cluster")
)

# ----------------------------------
# 8. Cluster profiles
# ----------------------------------

st.header("4. Customer Cluster Profiles")

cluster_profiles = df.groupby("Cluster")[features].mean().round(2)

cluster_profiles.insert(
    0,
    "Customer Segment",
    [cluster_names[i] for i in cluster_profiles.index]
)

st.dataframe(
    cluster_profiles,
    use_container_width=True
)

# ----------------------------------
# 9. Predict a new customer's segment
# ----------------------------------

st.header("5. Predict a New Customer Segment")

st.write(
    "Enter customer information below to identify "
    "which customer segment they belong to."
)

with st.form("customer_prediction_form"):

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    income = st.number_input(
        "Monthly Income (RWF)",
        min_value=0,
        value=300000
    )

    visits = st.number_input(
        "Visits Per Month",
        min_value=0,
        value=5
    )

    basket = st.number_input(
        "Average Basket Value (RWF)",
        min_value=0,
        value=15000
    )

    momo = st.number_input(
        "MoMo Payment (%)",
        min_value=0,
        max_value=100,
        value=50
    )

    distance = st.number_input(
        "Distance from Store (km)",
        min_value=0.0,
        value=3.0
    )

    membership = st.number_input(
        "Membership Duration (Months)",
        min_value=0,
        value=12
    )

    submit = st.form_submit_button("Predict Customer Segment")

if submit:

    customer_data = pd.DataFrame(
        [[
            age,
            income,
            visits,
            basket,
            momo,
            distance,
            membership
        ]],
        columns=features
    )

    scaled_customer = scaler.transform(customer_data)

    prediction = int(kmeans.predict(scaled_customer)[0])

    st.success("Customer prediction completed!")

    st.subheader(
        f"Customer Segment: {cluster_names[prediction]}"
    )

    st.write(f"Assigned Cluster: {prediction}")

    recommendations = {
        0: "Offer premium products, exclusive discounts, and loyalty rewards.",
        1: "Offer affordable bundles and promotional deals.",
        2: "Reward frequent visits and encourage higher basket spending."
    }

    st.info(
        f"Marketing Recommendation: {recommendations[prediction]}"
    )

# ----------------------------------
# 10. Footer
# ----------------------------------

st.divider()

st.caption(
    "Isoko Supermarket | Customer Segmentation "
    "using K-Means Clustering and PCA"
)
