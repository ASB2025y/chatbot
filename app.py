import json
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Chatbot com ML", page_icon="🤖")
st.title("Chatbot Teste")


@st.cache_resource
def treinar_modelo():
    dados = pd.read_csv("perguntas.csv")
    X = dados["frase"].astype(str)
    y = dados["categoria"].astype(str)

    modelo = Pipeline([
        ("vetorizador", TfidfVectorizer(ngram_range=(1, 2))),
        ("classificador", LogisticRegression(max_iter=1000)),
    ])

    modelo.fit(X, y)
    return modelo


def carregar_respostas():
    with open("respostas.json", "r", encoding="utf-8-sig") as arquivo:
        return json.load(arquivo)


modelo = treinar_modelo()
respostas = carregar_respostas()

if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

pergunta = st.chat_input("Digite sua pergunta...")

if pergunta:
    with st.chat_message("user"):
        st.write(pergunta)
    st.session_state.mensagens.append({"role": "user", "content": pergunta})

    vetorizador = modelo.named_steps["vetorizador"]
    entrada = vetorizador.transform([pergunta])

    categoria = modelo.predict([pergunta])[0]
    confianca = max(modelo.predict_proba([pergunta])[0])

    if entrada.nnz == 0 or confianca < 0.25:
        resposta = "Desculpe, não entendi sua pergunta."
    else:
        resposta = respostas.get(categoria, "Desculpe, não encontrei uma resposta para essa categoria.")

    with st.chat_message("assistant"):
        st.write(resposta)
    st.session_state.mensagens.append({"role": "assistant", "content": resposta})
