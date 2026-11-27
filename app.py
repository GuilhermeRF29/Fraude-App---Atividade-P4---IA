"""Passo 4: tela do produto. Rode: streamlit run app.py"""
import json
import joblib
import keras
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Detector de Fraude", page_icon="💳")

@st.cache_resource
def carregar():
    cfg = json.load(open("config.json"))
    return keras.models.load_model("modelo.keras"), joblib.load("escala.joblib"), cfg

modelo, escala, cfg = carregar()
exemplos = pd.read_csv("exemplos.csv")

def prever(linha: pd.DataFrame) -> float:
    """Recebe 1 transação (colunas originais) e devolve a probabilidade de fraude."""
    x = escala.transform(linha[cfg["colunas"]])
    return float(modelo.predict(x, verbose=0)[0, 0])

st.title("💳 Detector de fraude em cartão")
st.caption("Rede neural treinada no dataset Credit Card Fraud (cartões europeus, 2013). Projeto acadêmico.")

aba1, aba2 = st.tabs(["Analisar transação", "Desempenho no teste"])

with aba1:
    i = st.selectbox("Transação de exemplo", exemplos.index,
                     format_func=lambda k: f"#{k} · R$ {exemplos.loc[k, 'Amount']:.2f}")
    linha = exemplos.loc[[i]].drop(columns="Class")
    valor = st.number_input("Valor (Amount) — edite para testar", value=float(linha["Amount"].iloc[0]), min_value=0.0)
    linha = linha.assign(Amount=valor)
    limiar = st.slider("Limiar de alerta", 0.01, 0.99, float(cfg["limiar"]), 0.01,
                       help="Menor = pega mais fraudes, mas gera mais alarmes falsos.")

    prob = prever(linha)
    st.metric("Probabilidade de fraude", f"{prob*100:.1f}%")
    st.progress(min(prob, 1.0))
    if prob >= limiar:
        st.error("🚨 ALERTA: encaminhar para revisão humana")
    else:
        st.success("✅ Transação liberada")
    real = "FRAUDE" if exemplos.loc[i, "Class"] == 1 else "normal"
    st.caption(f"Rótulo real desta transação: **{real}**")

with aba2:
    t = cfg["teste"]
    st.info(cfg["frase"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Recall", f"{t['recall']*100:.0f}%")
    c2.metric("Precisão", f"{t['precisao']*100:.0f}%")
    c3.metric("AUC-PR", f"{t['auc_pr']:.2f}")
    st.write("Matriz de confusão (teste)")
    st.dataframe(pd.DataFrame([[t["tn"], t["fp"]], [t["fn"], t["tp"]]],
                              index=["Real: normal", "Real: fraude"],
                              columns=["Previsto: normal", "Previsto: fraude"]))
    b = cfg["baseline_teste"]
    st.caption(f"Baseline (regressão logística): recall {b['recall']*100:.0f}%, precisão {b['precisao']*100:.0f}%.")
    st.warning("Não usar para bloquear cartões automaticamente sem revisão humana, nem com dados de outro banco ou país.")
