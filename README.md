Loan default is one of the biggest risks faced by banks and financial institutions. When borrowers fail to repay loans, it leads to huge losses. Traditional methods of credit evaluation are often slow, rule-based, and lack transparency.

This project builds an explainable Loan Default Prediction System that uses machine learning to predict whether a borrower will repay or default on a loan. Along with predictions, it provides feature-level explanations that show why a borrower is considered high or low risk.

The solution includes:

A training pipeline (train_model.py) to preprocess data, train models, and evaluate accuracy.

An interactive dashboard (app.py) built with Streamlit, where users can input borrower details and get predictions with probabilities.

A Jupyter Notebook (EDA) for data exploration and visualizations.

📊 Dataset

The dataset used for this project comes from Kaggle:
🔗 Loan Prediction / Loan Default Dataset

Sample Features:

Applicant Income

Loan Amount

Loan Term

Credit Score

Age

Employment Years

Existing Loans

Previous Defaults

Target: Loan Status (0 = Default, 1 = Repaid)

⚙️ Installation & Usage
1️⃣ Clone Repository
git clone https://github.com/<your-username>/loan-default-prediction.git
cd loan-default-prediction

2️⃣ Create Environment & Install Requirements
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

3️⃣ Train Model
python train_model.py


✔️ This trains a Logistic Regression model, evaluates accuracy, and saves it to artifacts/model.pkl.

4️⃣ Run Dashboard
streamlit run app.py


✔️ Opens a web app at http://localhost:8501
 where you can:

Enter borrower details (income, loan amount, credit score, etc.)

Get predictions: Default / Safe

See probability of default

📸 Demo (Example Screenshot)


(Add your Streamlit screenshot here)

🧾 Explainability

This project focuses on transparent predictions:

Global feature importance – which features overall affect loan defaults most.

Local explanation – for each borrower, shows factors that increased/decreased risk (e.g., High loan-to-income ratio → higher default probability).

🛠️ Tech Stack

Python 3.10+

Pandas, NumPy – data processing

Scikit-learn – ML model (Logistic Regression)

Joblib – model saving/loading

Streamlit – dashboard UI

Matplotlib, Seaborn – data visualization

🚀 Future Improvements

Try advanced models (Random Forest, XGBoost) with SHAP explainability.

Handle class imbalance (SMOTE, class weights).

Add automated deployment on Streamlit Cloud / Heroku.

Build alerts for high-risk borrowers.

📜 License

MIT License – free to use, modify, and share.