# --- CÓDIGO VERSIÓN 2 (FINAL): BÚSQUEDA AVANZADA CON ANÁLISIS INTEGRADO PARA TESTERS ---

import streamlit as st
import sqlite3
import os
from dotenv import load_dotenv
import pandas as pd
import chromadb

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers.multi_query import MultiQueryRetriever
import logging

# --- 1. CONFIGURACIÓN INICIAL Y CARGA DE API KEY ---
load_dotenv()
st.set_page_config(page_title="Tutor Personalizado v2", page_icon="🤖")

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
    
    documentos_unicos_por_contenido = {}
    for doc in documentos:
        documentos_unicos_por_contenido[doc.page_content] = doc
    
    documentos_sin_duplicados = list(documentos_unicos_por_contenido.values())

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100) 
    fragmentos = text_splitter.split_documents(documentos_sin_duplicados)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(fragmentos, embeddings, persist_directory="./chroma_db_tutor")
    return vectorstore

vector_store = cargar_y_procesar_pdf()

# Configuramos el LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-pro-latest",
    temperature=0.7,
    convert_system_message_to_human=True,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Configuración del Retriever (Multi-Query + MMR)
logging.basicConfig()
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

base_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={'k': 6, 'fetch_k': 25}
)
retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever, llm=llm
)

# --- NUEVA SECCIÓN: FUNCIÓN DE ANÁLISIS PARA LA INTERFAZ ---
def mostrar_datos_de_analisis():
    with st.sidebar.expander("🔬 Análisis de Bases de Datos (para Testers)", expanded=False):
        st.markdown("### 🕵️ Base de Datos de Estudiantes")
        try:
            # Usamos una nueva conexión para evitar conflictos de hilos con la principal
            conn_debug = sqlite3.connect('estudiantes.db', check_same_thread=False)
            df_interacciones = pd.read_sql_query("SELECT * FROM interacciones ORDER BY id DESC LIMIT 20", conn_debug)
            st.write("Últimas 20 interacciones:")
            st.dataframe(df_interacciones)
            conn_debug.close()
        except Exception as e:
            st.warning(f"No se pudo leer la base de datos de estudiantes: {e}")

        st.markdown("### 📚 Base de Datos Vectorial (ChromaDB)")
        try:
            client = chromadb.PersistentClient(path="./chroma_db_tutor")
            collection = client.get_collection("langchain")
            
            st.write(f"Total de fragmentos en DB: {collection.count()}")
            
            # Permitir al tester elegir cuántos fragmentos ver
            num_fragmentos = st.slider("Número de fragmentos a visualizar:", 1, 20, 5)
            data = collection.get(limit=num_fragmentos)
            
            st.write(f"Muestra de {num_fragmentos} fragmentos:")
            for i, doc_content in enumerate(data['documents']):
                st.text_area(f"Fragmento {i+1}", doc_content, height=150, key=f"chroma_doc_{i}")
        except Exception as e:
            st.warning(f"No se pudo leer la base de datos vectorial: {e}")

# --- 4. INTERFAZ GRÁFICA CON STREAMLIT ---

st.title("🤖 Tutor Personalizado v2")
st.caption(
    "¡Bienvenido a esta prueba! He estudiado a fondo un libro sobre **Gestión de la Cadena de Suministro**. "
    "Puedes preguntarme desde conceptos básicos hasta escenarios más complejos. "
    "Por ejemplo, intenta con preguntas como: *'¿Cuál es la diferencia entre el inventario de ciclo y el de seguridad?'* o *'Explícame en qué consiste el ajuste estratégico'*."
)

if "nombre_estudiante" not in st.session_state:
    st.session_state.nombre_estudiante = ""

nombre_estudiante_input = st.text_input("Ingresa tu nombre para comenzar:", key="login_input")

if nombre_estudiante_input:
    st.session_state.nombre_estudiante = nombre_estudiante_input

if st.session_state.nombre_estudiante:
    nombre_estudiante = st.session_state.nombre_estudiante
    st.success(f"¡Hola, {nombre_estudiante}! Listo para ayudarte.")

    # --- LLAMADA A LA FUNCIÓN DE ANÁLISIS ---
    mostrar_datos_de_analisis()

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
            with st.spinner("Generando preguntas, buscando documentos diversos y pensando..."):
                
                documentos_relevantes = retriever.invoke(prompt)
                
                seen_content = set()
                documentos_unicos = []
                for doc in documentos_relevantes:
                    if doc.page_content not in seen_content:
                        documentos_unicos.append(doc)
                        seen_content.add(doc.page_content)
                
                documentos_a_procesar = documentos_unicos

                contexto_documento = "\n".join([doc.page_content for doc in documentos_a_procesar])
                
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