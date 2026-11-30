import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="LuxeEstate | AI House Price Prediction", page_icon="🏛️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
:root{--bg:#070B13;--gold:#D8B56D;--green:#27C58B;--muted:#91A0B2}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 80% 0%,#18313b55,transparent 35%),linear-gradient(135deg,#070B13,#0C1421 60%,#080D16);color:#F3EEE5}
[data-testid="stHeader"]{background:#070b13aa}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#080D16,#101D2C);border-right:1px solid #d8b56d33}
[data-testid="stSidebar"] *{color:#E9E5DC}
.block-container{max-width:1480px;padding-top:1.5rem}
h1,h2,h3{font-family:'Playfair Display',serif;color:#F3EEE5}
[data-testid="stWidgetLabel"] p{color:#C0C9D2!important}
@keyframes enter{from{opacity:0;transform:translateY(22px);filter:blur(3px)}to{opacity:1;transform:translateY(0);filter:blur(0)}}
@keyframes glow{0%,100%{box-shadow:0 0 8px #d8b56d10}50%{box-shadow:0 0 28px #d8b56d35}}
@keyframes drift{from{transform:translate(0,0)}to{transform:translate(-45px,35px)}}
.ambient{position:fixed;width:330px;height:330px;border-radius:50%;filter:blur(100px);opacity:.13;pointer-events:none;z-index:0;animation:drift 12s ease-in-out infinite alternate}
.ambient.a{background:#c99a4b;right:2%;top:8%}.ambient.b{background:#168c83;left:15%;bottom:0;animation-delay:-4s}
.hero{position:relative;overflow:hidden;padding:42px;border-radius:22px;border:1px solid #d8b56d66;background:linear-gradient(110deg,#0c1727f5,#142b3cf2 65%,#123a3af0);box-shadow:0 20px 55px #0008;animation:enter .8s ease both}
.hero:before{content:"";position:absolute;width:380px;height:380px;right:-100px;top:-200px;border:1px solid #d8b56d55;border-radius:50%;box-shadow:0 0 0 28px #d8b56d0a,0 0 0 60px #d8b56d08}
.eyebrow{color:#D8B56D;font-size:10px;letter-spacing:3px;font-weight:800}
.hero h1{font-size:clamp(34px,4vw,56px);line-height:1.08;margin:13px 0;color:#F8F1E5}
.hero p{max-width:720px;color:#B8C4D0;line-height:1.7;font-size:15px}
.tag{display:inline-block;color:#E7D3A5;border:1px solid #d8b56d66;border-radius:30px;padding:8px 13px;font-size:10px;letter-spacing:1.5px;margin-top:10px}
.kicker{color:#D8B56D;font-size:10px;font-weight:800;letter-spacing:2.5px;margin:27px 0 5px}
.heading{font:25px 'Playfair Display',serif;color:#F3EEE5;margin-bottom:14px}
.metric{background:linear-gradient(145deg,#142236,#0d1827);border:1px solid #d8b56d2e;border-radius:15px;padding:19px;min-height:116px;animation:enter .7s ease both;transition:.25s}
.metric:hover{transform:translateY(-5px);border-color:#d8b56d99;animation:glow 2s infinite}
.mlabel{font-size:10px;color:#91A0B2;letter-spacing:1.3px}.mvalue{font-size:26px;font-weight:700;color:#F4EBDD;margin:9px 0 2px}.mnote{font-size:11px;color:#27C58B}
.panel{background:linear-gradient(145deg,#142236ee,#0c1726ee);border:1px solid #d8b56d2c;border-radius:17px;padding:22px;animation:enter .7s ease both}
.result{background:radial-gradient(circle at 90% 10%,#27c58b25,transparent 32%),linear-gradient(120deg,#142b40,#0c1929);border:1px solid #d8b56d99;border-radius:20px;padding:28px;animation:enter .65s ease both,glow 3s infinite}
.rlabel{color:#D8B56D;font-size:11px;letter-spacing:2px;font-weight:800}.rprice{font:clamp(35px,4vw,53px) 'Playfair Display',serif;color:#FFF6E7;margin:8px 0}.rnote{font-size:12px;color:#9EAFBF}
div.stButton>button{width:100%;background:linear-gradient(100deg,#bd914a,#f0d69b,#bd914a);background-size:200% 100%;color:#111b28;border:1px solid #e6c77f;border-radius:10px;font-weight:800;padding:.75rem;transition:.25s}
div.stButton>button:hover{background-position:100% 0;transform:translateY(-2px);box-shadow:0 8px 25px #d8b56d44;color:#08111d}
div[data-testid="stDataFrame"]{border:1px solid #d8b56d33;border-radius:12px;overflow:hidden}
footer,#MainMenu{visibility:hidden}
</style>
<div class="ambient a"></div><div class="ambient b"></div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    return joblib.load("house_price_model.pkl"), joblib.load("feature_columns.pkl")

try:
    model, features = load_artifacts()
except Exception as e:
    st.error("Model files missing. Keep house_price_model.pkl and feature_columns.pkl beside app.py.")
    st.code(str(e))
    st.stop()

def hero(title, desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">LUXEESTATE &nbsp; / &nbsp; PROPERTY INTELLIGENCE</div><h1>{title}</h1><p>{desc}</p><span class="tag">✦ &nbsp; AI-POWERED HOUSE PRICE PREDICTION</span></div>', unsafe_allow_html=True)

def section(k, title):
    st.markdown(f'<div class="kicker">{k}</div><div class="heading">{title}</div>', unsafe_allow_html=True)

def metric(label, value, note):
    st.markdown(f'<div class="metric"><div class="mlabel">{label}</div><div class="mvalue">{value}</div><div class="mnote">{note}</div></div>', unsafe_allow_html=True)
def predict(values):
    return float(model.predict(pd.DataFrame([values]).reindex(columns=features, fill_value=0))[0])

with st.sidebar:
    st.markdown("<div style='color:#D8B56D;font-weight:800;letter-spacing:3px'>◆ LUXEESTATE</div><div style='font:23px Playfair Display;color:#F4EEE3;margin:7px 0'>Property Intelligence</div><div style='color:#8798AA;font-size:10px;letter-spacing:2px'>VALUATION PLATFORM</div>", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("WORKSPACE", ["⌂  Dashboard", "✦  Predict Price", "◈  Model Analytics", "▤  Project Overview"])
    st.markdown("---")
    st.markdown("<div style='border:1px solid #d8b56d44;border-radius:12px;padding:14px;background:#d8b56d0b'><div style='color:#D8B56D;font-size:10px;letter-spacing:2px'>MODEL STATUS</div><b>Random Forest loaded</b><div style='color:#27C58B;font-size:11px'>● Ready for prediction</div></div>", unsafe_allow_html=True)
    st.caption("STATISTICAL MACHINE LEARNING")

if page == "⌂  Dashboard":
    hero("Know the value.<br>Before the market does.", "An intelligent house price prediction experience. Explore property characteristics, estimate a home's value and understand the machine learning model behind every prediction.")
    section("PROJECT SNAPSHOT", "A smarter view of residential value")
    a,b,c,d=st.columns(4)
    with a: metric("DATASET RECORDS","1,460","Residential properties")
    with b: metric("SELECTED FEATURES","08","Property characteristics")
    with c: metric("BEST MODEL","Random Forest","Selected after evaluation")
    with d: metric("R² SCORE","0.8919","Test-set evaluation")
    st.write("")
    x,y=st.columns([1.2,.8],gap="large")
    with x:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        section("THE PREDICTION ENGINE","From property details to price estimate")
        st.markdown("""
        <div style="padding:10px 0"><b style="color:#D8B56D">01 &nbsp; Property inputs</b><p style="color:#9EAFBF;font-size:12px">Quality, living area, garage, basement and more</p></div>
        <div style="height:1px;background:#d8b56d33"></div>
        <div style="padding:15px 0"><b style="color:#27C58B">02 &nbsp; Machine learning model</b><p style="color:#9EAFBF;font-size:12px">Trained Random Forest Regressor processes the inputs</p></div>
        <div style="height:1px;background:#d8b56d33"></div>
        <div style="padding:15px 0 5px"><b style="color:#D8B56D">03 &nbsp; Estimated house price</b><p style="color:#9EAFBF;font-size:12px">Get a model-generated price estimate</p></div>
        """,unsafe_allow_html=True)
        st.markdown('</div>',unsafe_allow_html=True)
    with y:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        section("MODEL HIGHLIGHT","Random Forest performance")
        st.markdown("<div style='font:48px Playfair Display;color:#D8B56D'>89.19%</div><p style='color:#9EAFBF;font-size:12px'>R² score on held-out test data</p><div style='height:8px;background:#26364b;border-radius:9px'><div style='height:8px;width:89.19%;background:linear-gradient(90deg,#16866B,#D8B56D);border-radius:9px'></div></div><p style='color:#9EAFBF;font-size:12px;margin-top:18px'>R² measures the variation explained by the model. It is not exact prediction accuracy.</p>",unsafe_allow_html=True)
        st.markdown('</div>',unsafe_allow_html=True)

elif page == "✦  Predict Price":
    hero("The art of property valuation.", "Enter the home's characteristics and let the trained machine learning model estimate its selling price.")
    section("PROPERTY PROFILE","Tell us about the home")
    with st.form("property_form"):
        left,right=st.columns(2,gap="large")
        with left:
            st.markdown("**01 · QUALITY & SPACE**")
            quality=st.slider("Overall material and finish quality",1,10,7)
            living=st.number_input("Above-ground living area (sq ft)",300,6000,1710,step=25)
            first=st.number_input("First-floor area (sq ft)",200,4000,1000,step=25)
            rooms=st.slider("Total rooms above ground",2,14,7)
        with right:
            st.markdown("**02 · FACILITIES & AGE**")
            garage=st.selectbox("Garage capacity (cars)",[0,1,2,3,4],index=2)
            basement=st.number_input("Total basement area (sq ft)",0,6000,800,step=25)
            baths=st.selectbox("Full bathrooms",[1,2,3,4],index=1)
            year=st.slider("Year built",1870,2010,2000)
        submitted=st.form_submit_button("✦  GENERATE PRICE ESTIMATE")
    if submitted:
        vals={"OverallQual":quality,"GrLivArea":living,"GarageCars":garage,"TotalBsmtSF":basement,"1stFlrSF":first,"FullBath":baths,"YearBuilt":year,"TotRmsAbvGrd":rooms}
        try:
            st.session_state["values"]=vals
            st.session_state["price"]=predict(vals)
        except Exception as e:
            st.error("Prediction failed");st.code(str(e))
    if "price" in st.session_state:
        section("VALUATION RESULT","Your estimated house price")
        st.markdown(f'<div class="result"><div class="rlabel">✦ &nbsp; RANDOM FOREST PRICE ESTIMATE</div><div class="rprice">{st.session_state["price"]:,.2f}</div><div class="rnote">Model-generated estimate · Based on the property characteristics entered</div></div>',unsafe_allow_html=True)
        st.caption("This is a model estimate, not a guaranteed selling price or formal appraisal.")
        section("WHAT-IF STUDIO","Explore the impact of overall quality")
        base=st.session_state["values"]
        q=st.slider("Adjust quality to compare scenarios",1,10,int(base["OverallQual"]),key="whatif")
        qs=sorted(set([max(1,q-2),q,min(10,q+2)]))
        data=[]
        for v in qs:
            changed=base.copy();changed["OverallQual"]=v
            data.append({"Overall Quality":v,"Predicted Price":predict(changed)})
        df=pd.DataFrame(data)
        p1,p2=st.columns([1.15,.85],gap="large")
        with p1:
            st.markdown('<div class="panel">**Estimated price by quality level**',unsafe_allow_html=True)
            st.bar_chart(df.set_index("Overall Quality")["Predicted Price"])
            st.markdown('</div>',unsafe_allow_html=True)
        with p2:
            st.markdown('<div class="panel">**Scenario comparison**',unsafe_allow_html=True)
            st.dataframe(df.style.format({"Predicted Price":"{:,.2f}"}),use_container_width=True,hide_index=True)
            st.caption("All other inputs remain unchanged.")
            st.markdown('</div>',unsafe_allow_html=True)

elif page == "◈  Model Analytics":
    hero("Behind the intelligence.", "Explore model evaluation results and the property characteristics that influence the Random Forest predictions.")
    section("PERFORMANCE OVERVIEW","Regression model comparison")
    a,b,c=st.columns(3)
    with a: metric("RANDOM FOREST · R²","0.8919","Higher is better")
    with b: metric("RANDOM FOREST · MAE","19,007.07","Lower is better")
    with c: metric("RANDOM FOREST · RMSE","28,799.79","Lower is better")
    st.write("")
    comparison=pd.DataFrame({"Regression Model":["Linear Regression","Random Forest"],"MAE":[25123.51176,19007.06872],"RMSE":[39608.48360,28799.79020],"R² Score":[.795467,.891865]})
    st.markdown('<div class="panel">**Test-set evaluation results**',unsafe_allow_html=True)
    st.dataframe(comparison.style.format({"MAE":"{:,.2f}","RMSE":"{:,.2f}","R² Score":"{:.4f}"}),use_container_width=True,hide_index=True)
    st.markdown('</div>',unsafe_allow_html=True)
    st.caption("MAE and RMSE measure prediction error (lower is better). R² measures explained variation (higher is better).")
    section("MODEL EXPLAINABILITY","Which features matter most?")
    if hasattr(model,"feature_importances_"):
        imp=pd.DataFrame({"Feature":features,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
        p1,p2=st.columns([1.2,.8],gap="large")
        with p1:
            st.markdown('<div class="panel">**Feature importance distribution**',unsafe_allow_html=True)
            st.bar_chart(imp.set_index("Feature")["Importance"])
            st.markdown('</div>',unsafe_allow_html=True)
        with p2:
            st.markdown('<div class="panel">**Importance ranking**',unsafe_allow_html=True)
            st.dataframe(imp.style.format({"Importance":"{:.2%}"}),use_container_width=True,hide_index=True)
            st.markdown('</div>',unsafe_allow_html=True)
        st.caption("Feature importance reflects the model's relative reliance on each feature; it does not establish causation.")
    else:
        st.info("Feature importance is not available for this estimator.")

elif page == "▤  Project Overview":
    hero("A machine learning approach to house prices.", "Project objective, dataset structure and implementation methodology behind this AI-powered House Price Prediction system.")
    section("PROJECT OBJECTIVE","What are we building?")
    st.markdown('<div class="panel">The main objective of this project is to develop a <b>Machine Learning-based House Price Prediction system</b> that estimates the selling price of a residential property using important characteristics such as overall quality, living area, garage capacity, basement area, bathrooms and year of construction.</div>',unsafe_allow_html=True)
    section("DATASET AT A GLANCE","Understanding the data")
    a,b,c=st.columns(3)
    with a: metric("TOTAL RECORDS","1,460","House observations")
    with b: metric("ORIGINAL COLUMNS","81","Dataset variables")
    with c: metric("MODEL FEATURES","08","Selected predictors")
    section("FEATURE SET","Eight selected property characteristics")
    feat=pd.DataFrame([["OverallQual","Overall material and finish quality"],["GrLivArea","Above-ground living area"],["GarageCars","Garage capacity in number of cars"],["TotalBsmtSF","Total basement area"],["1stFlrSF","First-floor area"],["FullBath","Full bathrooms above ground"],["YearBuilt","Original construction year"],["TotRmsAbvGrd","Total rooms above ground"]],columns=["Feature","Description"])
