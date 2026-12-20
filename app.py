"""Public Streamlit dashboard for the frozen Telco classifier."""
import html
import re
import pandas as pd
import streamlit as st
from predict import Model, ROOT, ADDONS, LIMITS

st.set_page_config(page_title="Churn explorer | Lokesh Chaudhari", layout="wide")
st.markdown("""<style>
.block-container{max-width:1240px;padding-top:3.7rem}
.banner{background:linear-gradient(115deg,#102c41,#075e60);border-radius:20px;padding:24px 30px;color:white}
.banner b{font-size:2rem;letter-spacing:-1px}.banner small{letter-spacing:2px;color:#a2efe1}
.banner a{color:white;text-decoration:underline}.banner p{margin:6px 0 0;color:#dcf4f4}
.gauge{width:150px;height:150px;margin:auto;display:grid;place-items:center;border-radius:50%}
.core{width:125px;height:125px;border-radius:50%;display:grid;align-content:center;text-align:center;background:white;color:#103143}
.core b{font-size:1.7rem}.core small{font-size:.82rem}
</style><div class="banner"><small>TELCO &nbsp; / &nbsp; CUSTOMER RETENTION</small><br>
<b>Churn explorer</b><p>Explore a profile, compare customer scores or review the model.</p>
<p>Lokesh Chaudhari &nbsp; · &nbsp; <a href="https://github.com/Lokeshchaudhari24/customer-churn-prediction">View on GitHub ↗</a></p></div>""", unsafe_allow_html=True)
st.caption("Portfolio demo · Use synthetic or anonymized profiles only. Inputs are processed on the app server.")
if not all((ROOT/f).exists() for f in ["model.ubj","schema.json"]):
    st.error("Keep model.ubj and schema.json next to app.py.")
    st.stop()

@st.cache_resource
def load_model():
    return Model()

model = load_model()
cfg = model.cfg
cats = cfg["categories"]
profile,batch,report = st.tabs(["Customer profile","Batch scoring","Model report"])

def label(name):
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_"," · ")
    return words[:1].upper()+words[1:]

def pick(key, default=None):
    opts = cats[key]
    return st.selectbox(label(key),opts,index=opts.index(default) if default in opts else 0)

with profile:
    st.caption("Scores update automatically. Try changing the contract while keeping other inputs fixed.")
    result = st.container(border=True)
    a,b,c = st.columns(3)
    row = {}
    with a:
        st.subheader("Plan & billing")
        row["Contract"] = pick("Contract","Month-to-month")
        for k,v in zip(LIMITS,[8,79.5,636.]):
            title = "Tenure (months)" if k == "tenure" else label(k)
            row[k] = st.number_input(title,*LIMITS[k],value=v)
        row["PaymentMethod"] = pick("PaymentMethod","Electronic check")
        row["PaperlessBilling"] = pick("PaperlessBilling","Yes")
    with b:
        st.subheader("Customer")
        row["gender"] = pick("gender","Female")
        row["SeniorCitizen"] = int(st.checkbox("Senior citizen"))
        for k in ["Partner","Dependents","PhoneService"]:
            row[k] = pick(k,"Yes" if k=="PhoneService" else "No")
        row["MultipleLines"] = st.selectbox("Multiple lines",["No","Yes"]) if row["PhoneService"]=="Yes" else "No phone service"
    with c:
        st.subheader("Internet & extras")
        row["InternetService"] = pick("InternetService","Fiber optic")
        for k in ADDONS:
            row[k] = st.selectbox(label(k),["No","Yes"]) if row["InternetService"]!="No" else "No internet service"
    sample = pd.DataFrame([row])[cfg["inputs"]]
    scores,top = model.score(sample,True)
    score = float(scores[0])
    flagged = bool((scores >= model.threshold)[0])
    color = "#c65325" if flagged else "#098178"
    with result:
        left,mid,right = st.columns([1,1.45,2.4],vertical_alignment="center")
        with left:
            st.markdown(f"""<div class="gauge" style="background:conic-gradient({color} {score:.3%},#e0ebed 0)">
            <div class="core"><small>Churn score</small><b>{score:.2%}</b></div></div>""",unsafe_allow_html=True)
        with mid:
            st.subheader("Flagged for review" if flagged else "Below threshold")
            st.write(f"Decision threshold **{model.threshold:.2%}**")
            st.caption("A score signals risk. It does not guarantee an outcome.")
        with right:
            st.markdown("**Top contributions**")
            peak = max(top.abs().max(),.00001)
            for name,value in top.head(4).items():
                tone = "#ce602d" if value>0 else "#0b9689"
                st.markdown(f"""<div style="display:flex;justify-content:space-between;gap:8px;font-size:.87rem">
                <span>{html.escape(label(name))}</span><b>{value:+.2f}</b></div>
                <div style="background:{tone};height:5px;width:{abs(value)/peak:.1%};border-radius:5px;margin:3px 0 6px"></div>""",unsafe_allow_html=True)
            st.caption("SHAP log-odds · + raises the score, − lowers it. Category indicators also contribute when absent.")
with batch:
    st.subheader("Score a customer list")
    st.write("Use the 19 columns in the template. Results follow input order, starting at row 1.")
    st.download_button("Download current profile as CSV", sample.to_csv(index=False),"template.csv")
    file = st.file_uploader("Upload CSV · up to 5 MB and 5,000 rows",type=["csv"])
    if file:
        try:
            if file.size > 5000000:
                raise ValueError("File exceeds 5 MB.")
            data = pd.read_csv(file,nrows=5001)
            if not 1<=len(data)<=5000:
                raise ValueError("Provide between 1 and 5,000 profiles.")
            scores = model.score(data)
            output = pd.DataFrame({"Row":range(1,len(data)+1),"Score":scores,"Flagged":scores>=model.threshold})
            x,y,z = st.columns(3)
            x.metric("Profiles",len(data))
            y.metric("Flagged",int(output.Flagged.sum()))
            z.metric("Flagged share",f"{output.Flagged.mean():.1%}")
            st.dataframe(output,hide_index=True)
            st.download_button("Download scores",output.to_csv(index=False),"scores.csv")
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
with report:
    st.subheader("Held-out performance")
    st.caption("Original portfolio run · XGBoost · 1,409 test customers · 374 actual churners")
    for col,(name,value) in zip(st.columns(4),[("Recall","78.61%"),("Precision","53.36%"),("F1","63.57%"),("ROC-AUC","0.8485")]):
        col.metric(name,value,border=True)
    st.table(pd.DataFrame({"Predicted retained":[778,80],"Predicted churn":[257,294]},index=["Actually retained","Actually churned"]))
    st.write("The model flagged 551 customers. It identified 294 churners, missed 80 and raised 257 false alerts.")
    st.caption("Accuracy 76.08% · Average precision 0.6586. The cutoff maximized out-of-fold F1 on training data. SHAP explains model behavior, not causality.")
