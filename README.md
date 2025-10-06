Scope :- 
Based on Historical Data (generated mimicing iGaming user behaviour) this project attempts to classify users based on RFM, Wallet & Wager Behaviour.
Then using a supervised classification Model, it predicts the churn probability by assigning a churn_probability score.

This allows Marketers to provide personalized & reaction provoking offers and ultimately reduces churn in iGaming Platform.

To convert this into a Real Time AI Strategy : A Real Time API Trigger is required that constantly monitors a user's affinity towards taking action in the app versus churning away.
A live Churn Probability Metric and its variance can be monitored real time to trigger Real Time Offers. 
But it is beyond the scope of this Project.


Generate Data ( To generate random 3000 iGaming behavior specific data to aid with the Churn Prevention Model )
Segmentation of Users on generated Data ( K Means Clustering Elbow Method was used. The model assigns a cluster ID (e.g., 0,1,2,3) to each of the 3,000 users. )


 
    features = [
        'Days_Since_Last_Login', 
        'total_wagers_log', 
        'Profit_by_user_log', 
        'average_wager_amount_log'
    ]
    Cluster Logic : - 
    # Cluster with LOWEST Recency (Days_Since_Last_Login) and HIGHEST Profit/Wagers -> Champion/VIP
    # Cluster with LOWEST Recency and MID Profit/Wagers -> Active
    # Cluster with HIGH Recency and LOW Profit/Wagers -> Lapsed/Churn Risk
    # Cluster with HIGH Recency and HIGH Profit/Wagers -> Hibernating High-Value

    Here Recency indicates Days Since Last Login.
    So Higher Recency means the user has been inactive for higher duration. (Counter Intuitive, but GPT enabled, so did not tear through it)
    <img width="1292" height="136" alt="image" src="https://github.com/user-attachments/assets/8c826bb3-0101-46dd-9df9-2488a9b13be8" />

**We'll use a Supervised Classification Model (Random Forest) to predict the binary churn_label (0 or 1).**
**Prediction: Use the trained model to predict the probability of churn (a value between 0.0 and 1.0) for all 3,000 users.**

Churn_Api output will look like :-
{
  "user_id": "SPB1001",
  "churn_probability": 0.9542,
  "intervention_stage": "P-HIGH",
  "recommended_offer": "$25 Free Bet (Win-Back)"
}
<img width="1295" height="452" alt="image" src="https://github.com/user-attachments/assets/4166ecf4-c35a-4a0a-8c91-db886faa808f" />





