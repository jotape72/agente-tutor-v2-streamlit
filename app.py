# --- CÓDIGO FINAL CORREGIDO CON EL MODELO VERIFICADO Y AJUSTES DE RAG ---

import streamlit as st
import sqlite3
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# --- 1. CONFIGURACIÓN INICIAL Y CARGA DE API KEY ---
load_dotenv()
st.set_page_config(page_title="Tutor Personalizado", page_icon="🤖")

# --- 2. BASE DE DATOS PARA PERSONALIZACIÓN ---
conn = sqlite3.connect('estudiantes.db', check_same_thread=False)
c = conn.cursor()

def crear_tablas():
    c.execute('CREATE TABLE IF NOT EXISTS estudiantes (id INTEGER PRIMARY KEY, nombre TEXT UNIQUE)')
    c.execute('''
        CREATE TABLE IF NOT EXISTS interacciones (
            id INTEGER PRIMARY KEY,
            estudiante_id INTEGER,
            pregunta TEXT,
            respuesta TEXT,
            FOREIGN KEY (estudiante_id) REFERENCES estudiantes (id)
        )
    ''')
    conn.commit()

crear_tablas()

# --- 3. LÓGICA DEL AGENTE RAG (CON EMBEDDINGS LOCALES) ---

@st.cache_resource
def cargar_y_procesar_pdf():
    pdf_path = os.path.join("documentos", "curso.pdf")
    if not os.path.exists(pdf_path):
        st.error("No se encuentra el archivo 'curso.pdf' en la carpeta 'documentos'.")
        st.stop()

    loader = PyPDFLoader(pdf_path)
    documentos = loader.load()
    
    # --- CAMBIO 1: Ajuste de chunk_size y chunk_overlap ---
    # Se ha modificado el tamaño de los fragmentos de texto y su solapamiento
    # para optimizar la recuperación de información.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=140) 
    fragmentos = text_splitter.split_documents(documentos)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(fragmentos, embeddings, persist_directory="./chroma_db_tutor")
    return vectorstore

vector_store = cargar_y_procesar_pdf()

# Configuramos el LLM con el nombre de modelo verificado de tu lista
# La librería Langchain espera el nombre sin el prefijo "models/"
llm = ChatGoogleGenerativeAI(
    model="gemini-pro-latest",
    temperature=0.7,
    convert_system_message_to_human=True,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# --- 4. INTERFAZ GRÁFICA CON STREAMLIT ---

st.title("🤖 Tutor Personalizado de tu Curso")
st.caption("Este agente responderá preguntas basándose en el material del curso y aprenderá de tus interacciones.")

if "nombre_estudiante" not in st.session_state:
    st.session_state.nombre_estudiante = ""

nombre_estudiante_input = st.text_input("Ingresa tu nombre para comenzar:", key="login_input")

if nombre_estudiante_input:
    st.session_state.nombre_estudiante = nombre_estudiante_input

if st.session_state.nombre_estudiante:
    nombre_estudiante = st.session_state.nombre_estudiante
    st.success(f"¡Hola, {nombre_estudiante}! Listo para ayudarte.")

    c.execute("SELECT id FROM estudiantes WHERE nombre = ?", (nombre_estudiante,))
    resultado = c.fetchone()
    if resultado is None:
        c.execute("INSERT INTO estudiantes (nombre) VALUES (?)", (nombre_estudiante,))
        conn.commit()
        estudiante_id = c.lastrowid
    else:
        estudiante_id = resultado[0]

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("¿Qué quieres saber sobre el curso?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Buscando en el material y pensando..."):
                # --- CAMBIO 2: Ajuste del valor de k para la búsqueda de similitud ---
                # Ahora se recuperarán 4 documentos más relevantes en lugar de 3.
                documentos_relevantes = vector_store.similarity_search(prompt, k=4)
                contexto_documento = "\n".join([doc.page_content for doc in documentos_relevantes])
                
                c.execute("SELECT pregunta, respuesta FROM interacciones WHERE estudiante_id = ? ORDER BY id DESC LIMIT 3", (estudiante_id,))
                historial = c.fetchall()
                contexto_historial = "\n".join([f"El estudiante preguntó anteriormente: '{p}' y la respuesta fue: '{r}'" for p, r in historial])
                
                template_prompt = """
                Eres un tutor virtual amigable y útil. Tu objetivo es ayudar a un estudiante llamado {nombre_estudiante}.
                Responde a su pregunta actual basándote ESTRICTAMENTE en el siguiente contexto extraído del material del curso.
                Si la respuesta no está en el contexto, di amablemente que no tienes esa información en el material.

                CONTEXTO DEL MATERIAL DEL CURSO:
                {contexto_documento}

                HISTORIAL DE CONVERSACIÓN PREVIA:
                {contexto_historial}

                PREGUNTA ACTUAL DEL ESTUDIANTE: {pregunta}

                Respuesta del Tutor:
                """
                
                prompt_final = PromptTemplate(
                    template=template_prompt,
                    input_variables=["nombre_estudiante", "contexto_documento", "contexto_historial", "pregunta"]
                )

                cadena_llm = LLMChain(llm=llm, prompt=prompt_final)
                
                resultado_llm = cadena_llm.invoke({
                    "nombre_estudiante": nombre_estudiante,
                    "contexto_documento": contexto_documento,
                    "contexto_historial": contexto_historial,
                    "pregunta": prompt
                })
                respuesta = resultado_llm.get('text', 'No pude generar una respuesta.')

                st.markdown(respuesta)
                st.session_state.messages.append({"role": "assistant", "content": respuesta})
                
                c.execute("INSERT INTO interacciones (estudiante_id, pregunta, respuesta) VALUES (?, ?, ?)",
                          (estudiante_id, prompt, respuesta))
                conn.commit()