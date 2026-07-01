# 🧠 AI 감정 분석 서비스

Flask와 Scikit-learn을 활용하여 구현한 **한국어 문장 감정 분석 웹 서비스**입니다.

사용자가 자신의 기분이나 생각을 입력하면 AI가 문장을 분석하여 긍정 또는 부정 감정을 예측합니다.

---

## 프로젝트 소개

이 프로젝트는 네이버 영화 리뷰(NSMC) 데이터를 이용하여 학습한 머신러닝 모델을 기반으로 합니다.

학습된 모델을 Flask 웹 서비스와 연동하여 누구나 브라우저에서 감정 분석을 수행할 수 있도록 구현했습니다.

---

## 사용 기술

- Python
- Flask
- Scikit-learn
- KoNLPy (Okt)
- TF-IDF
- Logistic Regression
- HTML/CSS

---

## 모델 학습 과정

1. NSMC 데이터셋 로드
2. 결측치 제거
3. 한글 이외 문자 제거
4. Okt 형태소 분석
5. TF-IDF 벡터화
6. Logistic Regression 학습
7. GridSearchCV를 통한 하이퍼파라미터 최적화
8. 모델 저장(joblib)

---

## 프로젝트 구조

```text
.
├── app.py
├── sentiment_model.pkl
├── tfidf.pkl
├── requirements.txt
├── README.md
└── templates/
    └── index.html

```

---

## 실행 방법

### 저장소 클론

```bash
git clone https://github.com/ramcd01/ai-emotion-analysis.git
```

### 프로젝트 이동

```bash
cd flask-sentiment-analysis
```

### 패키지 설치

```bash
pip install -r requirements.txt
```

### 실행

```bash
python app.py
```

브라우저에서

```
http://127.0.0.1:5000
```

접속합니다.

---

## 예시

입력

```
오늘은 정말 행복한 하루였어요.
```

출력

```
😊 긍정적인 감정

긍정 확률 : 98.4%
부정 확률 : 1.6%
```

---

## 프로젝트 특징

- 한국어 형태소 분석(Okt)
- TF-IDF 기반 문장 벡터화
- Logistic Regression 분류 모델
- Flask 웹 서비스 구현
- 사용자 친화적인 감정 분석 UI

---

## 데이터셋

- Naver Sentiment Movie Corpus (NSMC)

---

## 개발자

Hancom AI Academy Mini Project