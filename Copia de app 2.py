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

# --- NUEVAS IMPORTACIONES PARA MULTI-QUERY RETRIEVER ---
from langchain.retrievers.multi_query import MultiQueryRetriever
import logging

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

# --- SECCIÓN MEJORADA: CONFIGURACIÓN DEL RETRIEVER (MULTI-QUERY + MMR) ---
# (Opcional) Configura el logging para ver las preguntas generadas en la terminal
logging.basicConfig()
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

# 1. Crea el retriever base, ahora configurado para usar Maximal Marginal Relevance (MMR).
#    MMR busca un conjunto de resultados DIVERSOS para evitar la redundancia.
base_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={'k': 6, 'fetch_k': 25}
)
# Explicación de search_kwargs:
# 'k': 6 -> El número final de documentos DIVERSOS que queremos por cada pregunta generada.
# 'fetch_k': 25 -> Para encontrar esos 6 documentos, primero buscará los 25 más relevantes
#                  y luego seleccionará los más diversos de entre ellos.

# 2. Configura el MultiQueryRetriever (esto no cambia).
#    Seguirá usando el LLM para generar preguntas, pero ahora cada búsqueda usará MMR.
retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever, llm=llm
)
# --- FIN DE LA SECCIÓN MEJORADA ---


# --- 4. INTERFAZ GRÁFICA CON STREAMLIT ---

st.title("🤖 Tutor Personalizado de tu Curso")
st.caption("Este agente responde preguntas basándose en un libro de texto sobre Gestión de la Cadena de Suministro. Puedes consultar sobre temas clave como estrategias, gestión de inventarios, pronósticos de la demanda, logística o aprovisionamiento. ¡Pon a prueba su conocimiento!.")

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
            with st.spinner("Generando preguntas, buscando documentos diversos y pensando..."):
                
                # Invocamos al retriever combinado (Multi-Query + MMR)
                documentos_relevantes = retriever.invoke(prompt)
                
                # La lógica de desduplicación sigue siendo una buena capa de seguridad final
                seen_content = set()
                documentos_unicos = []
                for doc in documentos_relevantes:
                    if doc.page_content not in seen_content:
                        documentos_unicos.append(doc)
                        seen_content.add(doc.page_content)
                
                documentos_a_procesar = documentos_unicos

                # El código de depuración sigue siendo útil para ver el resultado final
                st.subheader("🔍 Documentos Recuperados (Solo para depuración):")
                st.write(f"Se recuperaron {len(documentos_relevantes)} documentos en total (de todas las preguntas), de los cuales {len(documentos_unicos)} son únicos.")
                for i, doc in enumerate(documentos_a_procesar):
                    st.write(f"**Documento {i+1} (Fuente: {doc.metadata.get('source', 'N/A')}, Página: {doc.metadata.get('page', 'N/A')}):**")
                    st.markdown(f"```\n{doc.page_content[:500]}...\n```")
                    st.markdown("---")
                st.subheader("--- Fin Depuración ---")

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