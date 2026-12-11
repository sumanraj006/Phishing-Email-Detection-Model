import re, os, csv
from urllib.parse import urlparse
from flask import Flask, render_template, request, flash
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline

APP_DIR=os.path.dirname(os.path.abspath(__file__))
DATA_PATH=os.path.join(APP_DIR,"data","emails.csv")
MODEL_PATH=os.path.join(APP_DIR,"model.joblib")
LABELS=["Safe","Phishing"]
URL_RE=re.compile(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+',re.I)
URGENT_WORDS=["urgent","immediately","within 24 hours","act now","final warning","suspended","verify now","limited time","expire","asap"]
CREDENTIAL_WORDS=["password","login","sign in","verify your account","bank details","credit card","otp","one-time password","security code"]
SHORTENERS={"bit.ly","tinyurl.com","t.co","goo.gl","ow.ly","is.gd","buff.ly"}

def extract_features(email):
    urls=URL_RE.findall(email or "")
    domains=[]; flags=[]
    for raw in urls:
        candidate=raw if raw.lower().startswith(("http://","https://")) else "http://"+raw
        try:
            host=(urlparse(candidate).hostname or "").lower()
            if host: domains.append(host)
            if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}",host): flags.append("URL_IP_ADDRESS")
            if host in SHORTENERS: flags.append("URL_SHORTENER")
            if candidate.lower().startswith("http://"): flags.append("URL_HTTP_NOT_HTTPS")
            if any(host.endswith(ext) for ext in [".xyz",".top",".click",".work",".zip"]): flags.append("UNCOMMON_TLD")
            if "@" in candidate: flags.append("URL_AT_SYMBOL")
        except Exception:
            pass
    low=(email or "").lower()
    flags += ["URGENT_LANGUAGE"] if any(w in low for w in URGENT_WORDS) else []
    flags += ["CREDENTIAL_REQUEST"] if any(w in low for w in CREDENTIAL_WORDS) else []
    flags += ["MANY_URLS"] if len(urls)>=3 else []
    # Add explicit machine-readable tokens so URL and language signals participate in TF-IDF.
    enriched=(email or "")+" "+" ".join("SIGNAL_"+x for x in sorted(set(flags)))
    return enriched, urls, sorted(set(flags)), domains

def load_dataset():
    rows=[]
    with open(DATA_PATH,encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            email=(r.get("email") or "").strip()
            label=(r.get("label") or "").strip().title()
            if email and label in LABELS: rows.append((email,label))
    if len(rows)<8 or len(set(y for _,y in rows))<2:
        raise ValueError("Training CSV must contain at least 8 valid rows and both Safe and Phishing labels.")
    return rows

def train_model():
    rows=load_dataset()
    X=[extract_features(e)[0] for e,y in rows]
    y=[y for e,y in rows]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
    pipe=Pipeline([
        ("tfidf",TfidfVectorizer(ngram_range=(1,2),max_features=5000,sublinear_tf=True,stop_words="english")),
        ("classifier",LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42))
    ])
    pipe.fit(X_train,y_train)
    pred=pipe.predict(X_test)
    cm=confusion_matrix(y_test,pred,labels=LABELS)
    metrics={
        "accuracy":accuracy_score(y_test,pred),
        "precision":precision_score(y_test,pred,pos_label="Phishing",zero_division=0),
        "recall":recall_score(y_test,pred,pos_label="Phishing",zero_division=0),
        "f1":f1_score(y_test,pred,pos_label="Phishing",zero_division=0),
        "confusion":cm.tolist(),"test_size":len(y_test),"train_size":len(y_train),
        "total":len(rows),"report":classification_report(y_test,pred,labels=LABELS,zero_division=0,output_dict=True)
    }
    joblib.dump(pipe,MODEL_PATH)
    return pipe,metrics

app=Flask(__name__)
app.secret_key=os.environ.get("SECRET_KEY","local-development-key-change-before-public-hosting")
model=None
metrics=None
try:
    model,metrics=train_model()
except Exception as e:
    print("Model startup warning:",e)

@app.route("/",methods=["GET","POST"])
def index():
    result=None
    if request.method=="POST":
        email=request.form.get("email","").strip()
        if not email:
            flash("Paste an email message before scanning.","error")
        elif model is None:
            flash("The model could not start. Check data/emails.csv and install requirements.","error")
        else:
            enriched,urls,flags,domains=extract_features(email)
            pred=model.predict([enriched])[0]
            probs=model.predict_proba([enriched])[0]
            confidence=float(max(probs))
            result={"label":pred,"confidence":confidence,"urls":urls,"flags":flags,"domains":domains,
                    "note":"This is a machine-learning estimate, not a guarantee. Verify senders and destinations independently."}
    return render_template("index.html",result=result,metrics=metrics,model_ready=model is not None)

@app.route("/retrain",methods=["POST"])
def retrain():
    global model,metrics
    try:
        model,metrics=train_model()
        flash("Model retrained successfully using the current CSV dataset. Metrics were recalculated on a held-out test split.","success")
    except Exception as e:
        flash("Retraining failed: "+str(e),"error")
    return render_template("index.html",result=None,metrics=metrics,model_ready=model is not None)

@app.route("/health")
def health():
    return {"status":"ok" if model is not None else "model_not_ready","model":"TF-IDF + Logistic Regression","metrics_available":metrics is not None}

if __name__=="__main__":
    app.run(host="0.0.0.0",port=5000,debug=False)
