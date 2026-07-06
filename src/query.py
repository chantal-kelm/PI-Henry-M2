import os
import json
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# Cargar las variables de entorno desde el archivo .env en la raíz del proyecto
load_dotenv()

def execute_rag_query(query: str, index_dir: str, top_k: int = 3) -> dict:
    """
    Carga el índice FAISS persistido localmente, realiza una búsqueda por similitud
    semántica y genera una respuesta estructurada utilizando OpenAI (gpt-4o-mini).
    """
    if not os.path.exists(index_dir):
        raise FileNotFoundError(f"Índice vectorial no encontrado en {index_dir}. Debe correr build_index.py primero.")
    
    # Inicializar el modelo de embeddings local autorizado de la lista
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Carga del almacén de vectores FAISS local habilitando deserialización segura
    vector_store = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    
    # Recuperación (Retrieval) de los k bloques semánticamente más cercanos
    matched_docs = vector_store.similarity_search(query, k=top_k)
    retrieved_chunks = [doc.page_content for doc in matched_docs]
    
    # Consolidación estructurada del contexto inyectado en el prompt
    formatted_context = "\n\n".join([f"[Bloque de Información]: {content}" for content in retrieved_chunks])
    
    system_instruction = (
        "Eres un asistente de soporte técnico experto. Tu único objetivo es responder a la consulta "
        "del usuario basándote de manera estricta y exclusiva en los bloques de información proveídos en el contexto.\n"
        "Si la respuesta no puede ser inferida lógicamente a partir de dicho contexto, debes responder textualmente: "
        "'Lo siento, la información solicitada no está disponible en la base de conocimientos'. No inventes hechos.\n\n"
        f"Contexto disponible:\n{formatted_context}"
    )
    
    # Instanciación de gpt-4o-mini
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    
    messages = [
        SystemMessage(content=system_instruction),
        HumanMessage(content=query)
    ]
    
    response = llm.invoke(messages)
    
    # Formato JSON de salida
    return {
        "user_question": query,
        "system_answer": response.content.strip(),
        "chunks_related": retrieved_chunks
    }

def execute_evaluation_agent(rag_output: dict) -> dict:
    """
    Agente Supervisor que actúa de forma independiente auditando los resultados del RAG.
    Devuelve un puntaje (0-10) y justificación estructurada forzada a nivel API en formato JSON.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    
    evaluation_instruction = (
        "Actúas como un Agente Auditor de Calidad especializado en Arquitecturas RAG.\n"
        "Analiza detalladamente los componentes de la ejecución que se te presentan a continuación:\n\n"
        f"Pregunta del Usuario: {rag_output['user_question']}\n"
        f"Respuesta Generada por el Sistema: {rag_output['system_answer']}\n"
        f"Fragmentos de Contexto Utilizados: {json.dumps(rag_output['chunks_related'], ensure_ascii=False)}\n\n"
        "Tu tarea obligatoria es emitir un dictamen y responder ÚNICAMENTE con un objeto JSON estructurado que "
        "tenga exactamente las siguientes claves:\n"
        "1. 'score': un número entero del 0 al 10 indicando el grado de precisión y ausencia de alucinaciones.\n"
        "2. 'reason': una cadena de texto (mínimo 50 caracteres) detallando los fundamentos de tu puntaje de manera objetiva.\n"
    )
    
    # Forzar estructura JSON nativa
    json_llm = llm.bind(response_format={"type": "json_object"})
    eval_response = json_llm.invoke([HumanMessage(content=evaluation_instruction)])
    
    return json.loads(eval_response.content)

if __name__ == "__main__":
    FAISS_INDEX_DIR = "data/faiss_index"
    OUTPUT_FILE = "outputs/sample_queries.json"
    
    print("========================================================")
    print("  SISTEMA RAG INTERACTIVO - CONTROL DE FAQs MÓDULO 2    ")
    print("========================================================")
    print("Escriba su consulta y presione Enter.")
    print("Para salir del sistema, escriba 'salir' o 'exit'.\n")

    while True:
        try:
            # Captura dinámica de consultas por consola
            user_query = input("\nuser_query > ").strip()
            
            # Condiciones de salida seguras
            if user_query.lower() in ["salir", "exit", "quit"]:
                print("Cerrando el sistema de consultas. ¡Hasta luego!")
                break
                
            if not user_query:
                continue
                
            print("\n--- Ejecutando Pipeline RAG ---")
            rag_result = execute_rag_query(user_query, FAISS_INDEX_DIR, top_k=3)
            print(json.dumps(rag_result, ensure_ascii=False, indent=4))
            
            print("\n--- Activando Agente de Evaluación Autónoma ---")
            evaluation_report = execute_evaluation_agent(rag_result)
            print(json.dumps(evaluation_report, ensure_ascii=False, indent=4))
            print("\n" + "="*50)
            
            # Persistencia automática de la última consulta ejecutada en la carpeta de outputs
            os.makedirs("outputs", exist_ok=True)
            registro_actual = {
                "rag_output": rag_result,
                "evaluator_agent_report": evaluation_report
            }
            with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
                json.dump([registro_actual], out_f, ensure_ascii=False, indent=4)
            
        except KeyboardInterrupt:
            print("\nSistema interrumpido por el usuario. Saliendo...")
            break
        except Exception as e:
            print(f"\n[-] Error en la ejecución del flujo de consulta: {e}")