import streamlit as st
import pandas as pd
from predict import ROOT, Model, ADDONS, LIMITS

st.set_page_config(page_title='Churn | Customer retention',layout='wide')
st.caption('CUSTOMER RETENTION   /   TELCO DEMO')
st.title('Churn explorer')
st.write('Explore a customer profile or score a small CSV. Use synthetic or anonymized data only.')
if not (ROOT/'schema.json').exists() or not (ROOT/'model.ubj').exists():
    st.warning('Model export required. Run export.py in your training notebook before publishing.')
    st.stop()

@st.cache_resource
def load():
    return Model()

model = load()
cfg = model.cfg
cats = cfg['categories']
single,batch,about = st.tabs(['Customer profile','Batch scoring','Model report'])
with single:
    st.caption('Example profile loaded. Change any inputs to explore a different customer.')
    a,b,c = st.columns(3,gap='large')
    row = {}
    def pick(k,default=None):
        opts = cats[k]
        row[k] = st.selectbox(k,opts,index=opts.index(default) if default in opts else 0)
    with a:
        st.subheader('Account')
        pick('Contract','Month-to-month')
        for k,v in zip(LIMITS,[8,79.5,636.]):
            row[k] = st.number_input(k,*LIMITS[k],value=v)
        pick('PaymentMethod','Electronic check')
        pick('PaperlessBilling','Yes')
    with b:
        st.subheader('Customer')
        pick('gender')
        row['SeniorCitizen'] = int(st.checkbox('Senior citizen'))
        for k in ['Partner','Dependents','PhoneService']:
            pick(k,'Yes' if k=='PhoneService' else 'No')
        row['MultipleLines'] = st.selectbox('MultipleLines',['No','Yes']) if row['PhoneService']=='Yes' else 'No phone service'
    with c:
        st.subheader('Internet')
        pick('InternetService','Fiber optic')
        for k in ADDONS:
            row[k] = st.selectbox(k,['No','Yes']) if row['InternetService']!='No' else 'No internet service'
    sample = pd.DataFrame([row])[cfg['inputs']]
    if st.button('Score customer',type='primary'):
        scores,top = model.score(sample,True)
        p = scores[0]
        x,y,z = st.columns(3)
        x.metric('Churn score',f'{p:.2%}')
        y.metric('Decision threshold',f'{model.threshold:.2%}')
        z.metric('Prediction','Churn' if p>=model.threshold else 'Retained')
        st.subheader('What influenced the score?')
        st.caption('Positive values raise the model score. Negative values lower it. Contributions are in log-odds.')
        st.bar_chart(top.rename('SHAP contribution'),horizontal=True,sort=False,color='#087F77')
with batch:
    st.write('Up to 5,000 rows and 5 MB. Results preserve row order and use row numbers instead of identifiers.')
    st.download_button('Download input template', sample.to_csv(index=False),'example.csv')
    file = st.file_uploader('Customer profiles',type=['csv'])
    if file:
        try:
            if file.size>5000000:
                raise ValueError('File exceeds 5 MB.')
            data = pd.read_csv(file,nrows=5001)
            if not 1<=len(data)<=5000:
                raise ValueError('Provide between 1 and 5,000 customers.')
            scores = model.score(data)
            result = pd.DataFrame({'Row':range(1,len(data)+1),'Score':scores,'Flagged':scores>=model.threshold})
            st.metric('Flagged customers',int(result.Flagged.sum()))
            st.dataframe(result,hide_index=True)
            st.download_button('Download scores',result.to_csv(index=False),'scores.csv')
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
with about:
    st.subheader('Held-out evaluation')
    st.write('XGBoost · 19 inputs · 4 engineered features · threshold selected on training folds')
    if cfg.get('metrics'):
        st.table(pd.DataFrame([cfg['metrics']]).T.rename(columns={0:'Test result'}).map(lambda v:f'{v:.2%}'))
    st.write('Scores help prioritize outreach. They are not calibrated guarantees. Explanations describe model behavior and cannot establish why a customer leaves.')
