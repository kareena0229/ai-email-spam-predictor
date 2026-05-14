import streamlit as st
import pandas as pd
import pickle
import os
import re
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="AI Email Spam Predictor",
    page_icon="📧",
    layout="wide"
)

# ======================================================
# DARK MODE
# ======================================================
dark = st.sidebar.toggle("🌙 Dark Mode")

# ======================================================
# COLORS
# ======================================================
if dark:
    bg = "#081028"
    text = "#ffffff"
    card = "#16213e"
    border = "#253555"
    sub = "#cbd5e1"
    input_bg = "#1e293b"
    sidebar = "#16213e"

else:
    bg = "#fff7fb"
    text = "#111827"
    card = "#ffffff"
    border = "#e5e7eb"
    sub = "#4b5563"
    input_bg = "#ffffff"
    sidebar = "#ffeef6"

# ======================================================
# CSS
# ======================================================
st.markdown(f"""
<style>

.stApp {{
    background:{bg};
    color:{text};
}}

section[data-testid="stSidebar"] {{
    background:{sidebar};
}}

section[data-testid="stSidebar"] * {{
    color:{text} !important;
    font-weight:600;
}}

textarea {{
    background:{input_bg} !important;
    color:{text} !important;
}}

.stTextArea textarea {{
    background:{input_bg} !important;
    color:{text} !important;
    border-radius:14px;
}}

.card {{
    background:{card};
    padding:22px;
    border-radius:18px;
    border:1px solid {border};
    margin-bottom:20px;
    box-shadow:0 4px 12px rgba(0,0,0,0.06);
}}

.metric {{
    background:{card};
    padding:18px;
    border-radius:16px;
    border:1px solid {border};
    text-align:center;
}}

.metric h2 {{
    color:#ec4899;
}}

.gmail-btn {{
    background:linear-gradient(135deg,#ff758c,#ff7eb3);
    color:white !important;
    padding:10px 18px;
    border-radius:30px;
    text-decoration:none;
    font-weight:600;
}}

.stButton button {{
    background:linear-gradient(135deg,#ff758c,#ff7eb3);
    color:white;
    border:none;
    border-radius:12px;
    padding:10px 18px;
    font-weight:600;
}}

.highlight {{
    background:#fde68a;
    padding:2px 6px;
    border-radius:6px;
}}

.footer {{
    text-align:center;
    color:{sub};
    margin-top:30px;
}}

</style>
""", unsafe_allow_html=True)

# ======================================================
# TRAIN MODEL
# ======================================================
if not os.path.exists("spam_model.pkl"):

    df = pd.read_csv("spam.csv", encoding="latin1")

    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']

    df['label'] = df['label'].map({
        'ham': 0,
        'spam': 1
    })

    vec = TfidfVectorizer(stop_words='english')

    X = vec.fit_transform(df['message'])

    model = MultinomialNB()
    model.fit(X, df['label'])

    pickle.dump(model, open("spam_model.pkl", "wb"))
    pickle.dump(vec, open("vectorizer.pkl", "wb"))

# ======================================================
# LOAD MODEL
# ======================================================
model = pickle.load(open("spam_model.pkl", "rb"))
vec = pickle.load(open("vectorizer.pkl", "rb"))

# ======================================================
# HISTORY
# ======================================================
if "history" not in st.session_state:
    st.session_state.history = []

# ======================================================
# SIDEBAR
# ======================================================
st.sidebar.title("📂 Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Spam Predictor", "History", "About"]
)

# ======================================================
# HEADER
# ======================================================
c1, c2 = st.columns([6,1])

with c1:

    st.markdown(f"""
    <h1 style='color:{text}; margin-bottom:0px;'>
    📧 AI Email Spam Predictor
    </h1>

    <p style='color:{sub}; font-size:18px; margin-bottom:10px;'>
    Smart Email Classification using Machine Learning ✨
    </p>

    <div style="
        width:100%;
        height:16px;
        background:{border};
        border-radius:30px;
        overflow:hidden;
        margin-top:10px;
        margin-bottom:20px;
    ">

        <div style="
            width:100%;
            height:100%;
            background:linear-gradient(90deg,#ff758c,#ff7eb3);
            border-radius:30px;
        ">
        </div>

    </div>
    """, unsafe_allow_html=True)

with c2:

    st.markdown("""
    <div style='margin-top:25px;'>

    <a class='gmail-btn'
    href='https://accounts.google.com/signup'
    target='_blank'>
    💖 Sign Up
    </a>

    </div>
    """, unsafe_allow_html=True)

# ======================================================
# KEYWORDS
# ======================================================
fraud = ["bank","otp","account","urgent","verify","password"]
promo = ["offer","free","win","discount","sale"]
phishing = ["click","link","login","update","confirm"]

# ======================================================
# FUNCTIONS
# ======================================================
def category(msg):

    msg = msg.lower()

    if any(x in msg for x in fraud):
        return "Fraud"

    if any(x in msg for x in phishing):
        return "Phishing"

    if any(x in msg for x in promo):
        return "Promotion"

    return "General"


def risk_score(msg):

    score = 0
    msg = msg.lower()

    for x in fraud + phishing:
        if x in msg:
            score += 20

    for x in promo:
        if x in msg:
            score += 10

    return min(score,100)


def highlight(msg):

    words = msg.split()

    suspicious = fraud + phishing + promo

    result = []

    for w in words:

        clean = re.sub(r'[^\w]', '', w.lower())

        if clean in suspicious:
            result.append(
                f"<span class='highlight'>{w}</span>"
            )

        else:
            result.append(w)

    return " ".join(result)

# ======================================================
# MAIN PAGE
# ======================================================
if page == "Spam Predictor":

    left,right = st.columns([2,1])

    with left:

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        msg = st.text_area(
            "📨 Enter Email or Message",
            height=220,
            placeholder="Type your email here..."
        )

        btn = st.button("✨ Analyze Message")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class='card'>

        <h3>🌸 Features</h3>

        ✔ Spam Detection <br>
        ✔ Risk Analysis <br>
        ✔ Keyword Highlighting <br>
        ✔ History Tracking <br>
        ✔ Dark / Light Mode

        </div>
        """, unsafe_allow_html=True)

    if btn:

        if msg.strip() == "":

            st.warning("Please enter a message.")

        else:

            transformed = vec.transform([msg])

            pred = model.predict(transformed)[0]

            prob = model.predict_proba(transformed)[0]

            spam_prob = round(prob[1]*100,2)

            result = "Spam" if pred == 1 else "Safe"

            risk = risk_score(msg)

            cat = category(msg)

            highlighted = highlight(msg)

            if result == "Spam":

                st.error("""
                ⚠️ Suspicious email detected.
                Avoid clicking unknown links.
                """)

            else:

                st.success("""
                ✅ This email appears safe.
                """)

            # SAVE HISTORY
            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "message": msg,
                "result": result,
                "risk": risk
            })

            st.markdown("---")

            a,b,c = st.columns(3)

            with a:
                st.markdown(f"""
                <div class='metric'>
                <h2>{result}</h2>
                Prediction
                </div>
                """, unsafe_allow_html=True)

            with b:
                st.markdown(f"""
                <div class='metric'>
                <h2>{spam_prob}%</h2>
                Spam Probability
                </div>
                """, unsafe_allow_html=True)

            with c:
                st.markdown(f"""
                <div class='metric'>
                <h2>{risk}/100</h2>
                Risk Score
                </div>
                """, unsafe_allow_html=True)

            x,y = st.columns(2)

            with x:
                st.markdown(f"""
                <div class='card'>
                <h3>📂 Category</h3>
                <p>{cat}</p>
                </div>
                """, unsafe_allow_html=True)

            with y:
                st.markdown(f"""
                <div class='card'>
                <h3>📝 Highlighted Keywords</h3>
                <p>{highlighted}</p>
                </div>
                """, unsafe_allow_html=True)

# ======================================================
# HISTORY
# ======================================================
elif page == "History":

    st.title("📜 Detection History")

    if not st.session_state.history:

        st.info("No history available.")

    else:

        for item in reversed(st.session_state.history):

            st.markdown(f"""
            <div class='card'>

            <b>Time:</b> {item['time']}<br>
            <b>Prediction:</b> {item['result']}<br>
            <b>Risk Score:</b> {item['risk']}/100<br><br>

            <b>Message:</b><br>
            {item['message']}

            </div>
            """, unsafe_allow_html=True)

# ======================================================
# ABOUT
# ======================================================
else:

    st.markdown("""
    <div class='card'>

    <h2>ℹ️ About Project</h2>

    <p>
    This project uses Machine Learning and NLP
    to detect spam emails using TF-IDF Vectorization
    and Naive Bayes Classification.
    </p>

    <h3>Technologies Used</h3>

    ✔ Python <br>
    ✔ Streamlit <br>
    ✔ Scikit-learn <br>
    ✔ NLP <br>

    </div>
    """, unsafe_allow_html=True)

# ======================================================
# FOOTER
# ======================================================
st.markdown(
    "<div class='footer'>Built with 💖 using Streamlit & Machine Learning</div>",
    unsafe_allow_html=True
)