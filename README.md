# PhishGuard – AI Phishing Email Detection

A local web application for an internship project. It uses **Scikit-learn TF-IDF + Logistic Regression** to classify email text as **Phishing** or **Safe**, and extracts basic URL/language indicators.

## 1. Requirements
- Python 3.10 or newer
- Internet connection for the first installation only (to install Python packages)
- Windows, macOS, or Linux

## 2. Run on Windows
1. Extract the ZIP folder.
2. Install Python 3.10+ and select **Add Python to PATH** during installation.
3. Double-click `run_windows.bat`.
4. Wait for dependencies to install and the model to train.
5. Open **http://127.0.0.1:5000** in your browser.

Alternative manual commands:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## 3. Use on another computer on the same network
Run `python app.py` on the host computer and open `http://HOST-LAN-IP:5000` from another device on the same trusted network. Allow Python through the firewall if prompted. Do not expose this development server directly to the public internet.

## 4. Dataset format and retraining
Training data is in `data/emails.csv` with exactly these columns:
- `email`: email text (sender, subject, body and URLs can be included)
- `label`: `Phishing` or `Safe`

Add labeled examples to the CSV and click **Retrain model** in the web interface. Keep both classes represented. Use examples you have permission to use, remove personal information, and label carefully.

## 5. Model and features
- TF-IDF vectorization with unigrams and bigrams.
- Logistic Regression with balanced class weights.
- Additional extracted signals: URL count, IP-address URLs, URL shorteners, plain HTTP, uncommon TLDs, urgency language, and credential requests.
- The signals are appended as tokens to the text before TF-IDF vectorization.
- Metrics are calculated from a stratified 75/25 train/test split (random state 42). The confusion matrix uses label order **Safe, Phishing**.

## 6. Important limitations
The included CSV contains **20 small, hand-written educational examples** created for a local demonstration, not a representative real-world email corpus. The held-out test set is very small, so accuracy and other metrics are unstable and must not be presented as evidence of production-grade performance. For a credible evaluation, replace or expand the CSV with a larger, diverse, independently labeled dataset and keep a separate untouched test set.
The model may make false-positive and false-negative predictions. A “Safe” result does not prove that an email is safe. Never click suspicious links based only on this tool's result.

## 7. API health check
Open `http://127.0.0.1:5000/health` to check whether the model loaded.
