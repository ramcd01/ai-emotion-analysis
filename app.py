import os
from flask import Flask, render_template, request
from konlpy.tag import Okt
import re
import joblib

app = Flask(__name__)

# 본인의 jvm.dll 파일이 있는 폴더까지의 경로를 설정합니다.
os.environ['JAVA_HOME'] = r'C:\Program Files\Microsoft\jdk-25.0.3.9-hotspot\bin\server' 

# TF-IDF 정의
okt = Okt()

def okt_tokenizer(text):
    return okt.morphs(text)

# 모델 및 TF-IDF 로드
base_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(base_dir, 'best_model.pkl')
TFIDF_PATH = os.path.join(base_dir, 'tfidf.pkl')
model = joblib.load(MODEL_PATH)
tfidf = joblib.load(TFIDF_PATH)

# 전처리
def preprocess(text):
    text = re.sub(r'[^ ㄱ-ㅣ가-힣]+', ' ', text)
    return text.strip()

# 메인 페이지
@app.route("/")
def index():
    return render_template("index.html")

# 감정 분석
@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["text"]
    clean_text = preprocess(text)

    # TF-IDF 변환
    vector = tfidf.transform([clean_text])

    # 예측
    pred = model.predict(vector)[0]
    # 확률
    prob = model.predict_proba(vector)[0]

    positive = round(prob[1] * 100, 2)
    negative = round(prob[0] * 100, 2)

    if pred == 1:
        result = "😊 현재 문장에서 긍정적인 감정이 느껴집니다."
    else:
        result = "😔 현재 문장에서 부정적인 감정이 느껴집니다."


    return render_template(
        "index.html",
        text=text,
        result=result,
        positive=positive,
        negative=negative
    )



if __name__ == "__main__":
    app.run(debug=True)