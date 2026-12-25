# Customer Segmentation Using K-Means Clustering

## Project Overview
This project uses Machine Learning to group customers based on their annual income and spending score using the K-Means Clustering algorithm.

## Objectives
- Analyze customer purchasing behaviour.
- Identify different customer groups.
- Apply K-Means clustering.
- Visualize customer segments.
- Predict the cluster of a new customer.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## Dataset
Mall Customers Dataset

- Total Records: 200
- Features: CustomerID, Gender, Age, Annual Income, Spending Score.

## Algorithm
K-Means Clustering

Number of clusters: 5

## Results
- Silhouette Score: 0.5547
- Total Customers: 200
- Customer Groups: 5

## Cluster Analysis
- Cluster 0: Average customers
- Cluster 1: High-income, high-spending customers
- Cluster 2: Low-income, high-spending customers
- Cluster 3: High-income, low-spending customers
- Cluster 4: Low-income, low-spending customers

## Project Structure
```text
Customer_Segmentation/
├── data/
├── src/
│   ├── pipeline.py
│   └── predict.py
├── outputs/
│   ├── plots/
│   ├── reports/
│   └── models/
├── main.py
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

Predict a new customer's cluster:

```bash
python src/predict.py
```

## Conclusion
The project successfully groups 200 customers into five segments using K-Means clustering. These segments can help businesses understand customer behaviour and plan suitable marketing strategies.