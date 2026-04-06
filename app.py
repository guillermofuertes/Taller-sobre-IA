import streamlit as st
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import tiktoken

# CONFIG
st.set_page_config(layout="wide")

# CACHE MODELO
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# NAVEGACIÓN
pagina = st.sidebar.radio(
    "Navegación",
    [
        "Inicio",
        "Tokenizer",
        "De token a embedding",
        "Embeddings reales",
        "Analogías",
        "Visualización"
    ]
)

# -------------------------
# PANTALLA 1 — INICIO
# -------------------------
if pagina == "Inicio":

    st.markdown("# Comenzar a entender cómo funciona realmente la IA")
    st.markdown("### Guillermo Fuertes")

    st.write("---")

    # ANIMACIÓN palabra → vector
    st.subheader("¿Qué ve realmente una IA?")

    placeholder = st.empty()

    placeholder.markdown("# 🐱 gato")
    time.sleep(1.5)

    placeholder.markdown("# [0.21, -0.34, 0.88, ...]")
    time.sleep(1.5)

    st.info("Esto… es lo que la IA realmente procesa.")

# -------------------------
# TOKENIZER
# -------------------------
elif pagina == "Tokenizer":

    st.title("De texto a tokens")

    texto = st.text_area("Introduce un texto", "El gato duerme en el sofá")

    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(texto)

    st.subheader("Tokens:")

    colores = ["#FFCCCC", "#CCFFCC", "#CCCCFF", "#FFFFCC"]

    decoded = [encoding.decode([t]) for t in tokens]

    html = ""
    for i, tok in enumerate(decoded):
        html += f"<span style='background-color:{colores[i%4]}; padding:6px; margin:3px; border-radius:6px;'>{tok} ({tokens[i]})</span>"

    st.markdown(html, unsafe_allow_html=True)

# -------------------------
# CONSTRUIR EMBEDDINGS
# -------------------------
elif pagina == "De token a embedding":

    st.title("Construyendo embeddings")

    dimensiones = [
        "Tiene cola",
        "Es animal",
        "Es comible",
        "Es fruta",
        "Es felino",
        "Transporte",
        "Es mascota"
    ]

    palabras = ["Gato", "Perro", "Tigre", "Caballo", "Manzana", "Pera", "Autobus"]

    df = pd.DataFrame(0, index=dimensiones, columns=palabras)

    df_editado = st.data_editor(df)

    if st.button("Generar embeddings"):

        st.subheader("Vectores:")

        for col in df_editado.columns:
            vector = df_editado[col].values
            st.write(f"{col}: {vector}")

        # ANIMACIÓN mapa progresivo
        st.subheader("Espacio semántico")

        pca = PCA(n_components=2)
        reduced = pca.fit_transform(df_editado.T)

        fig, ax = plt.subplots()

        placeholder = st.empty()

        for i, palabra in enumerate(df_editado.columns):

            x, y = reduced[i]

            ax.scatter(x, y)
            ax.text(x, y, palabra)

            placeholder.pyplot(fig)
            time.sleep(0.8)

# -------------------------
# EMBEDDINGS REALES
# -------------------------
elif pagina == "Embeddings reales":

    st.title("Embeddings reales")

    texto = st.text_input("Palabras separadas por coma", "gato, perro, coche")

    words = [w.strip() for w in texto.split(",")]

    embeddings = model.encode(words)

    st.subheader("Vectores (primeros valores):")

    for word, emb in zip(words, embeddings):
        st.write(word, [round(x, 3) for x in emb[:10]])

    st.subheader("Similitudes:")

    for i in range(len(words)):
        for j in range(i+1, len(words)):
            sim = cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]

            st.metric(
                f"{words[i]} vs {words[j]}",
                f"{sim:.2f}"
            )

# -------------------------
# ANALOGÍAS (REVEAL)
# -------------------------
elif pagina == "Analogías":

    st.title("Analogías")

    a = st.text_input("A", "rey")
    b = st.text_input("B", "hombre")
    c = st.text_input("C", "mujer")

    if st.button("✨ Calcular analogía"):

        placeholder = st.empty()

        # ANIMACIÓN REVEAL
        placeholder.markdown(f"# {a} - {b} + {c} = ?")
        time.sleep(2)

        result = model.encode(a) - model.encode(b) + model.encode(c)

        palabras = ["rey", "reina", "hombre", "mujer"]
        embeddings = model.encode(palabras)

        sims = []

        for word, emb in zip(palabras, embeddings):
            sim = cosine_similarity([result], [emb])[0][0]
            sims.append((word, sim))

        mejor = sorted(sims, key=lambda x: x[1], reverse=True)[0][0]

        placeholder.markdown(f"# {mejor}")

        st.write("---")

        for word, sim in sims:
            st.write(f"{word}: {sim:.3f}")

# -------------------------
# VISUALIZACIÓN
# -------------------------
elif pagina == "Visualización":

    st.title("Espacio real de embeddings")

    st.markdown(
        """
        <iframe src="https://projector.tensorflow.org/" 
        width="100%" height="600"></iframe>
        """,
        unsafe_allow_html=True
    )
