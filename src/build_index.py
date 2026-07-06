import os
from langchain_text_splitters import TokenTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_and_save_index(file_path: str, output_dir: str, chunk_size: int = 150, overlap: int = 30):
    """
    Carga el archivo de texto plano, realiza el proceso de chunking por tokens
    y almacena de forma persistente el índice vectorial FAISS localmente.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No se encontró el documento de origen en: {file_path}")
    
    print(f"Leyendo documento desde: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Fragmentación precisa controlada por tamaño de tokens
    print("Iniciando segmentación de texto (Chunking)...")
    text_splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = text_splitter.split_text(text)
    print(f"Documento segmentado exitosamente en {len(chunks)} bloques de texto.")
    
    # Carga del modelo local de embeddings admitido de la lista
    print("Cargando modelo de embeddings de Sentence-Transformers...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Creación de la base de datos vectorial
    print("Indexando vectores en FAISS...")
    vector_store = FAISS.from_texts(chunks, embeddings)
    
    # Persistencia local del índice estructurado
    os.makedirs(output_dir, exist_ok=True)
    vector_store.save_local(output_dir)
    print(f"Índice vectorial guardado con éxito en el directorio: {output_dir}")

if __name__ == "__main__":
    INPUT_DOCUMENT = "data/faq_document.txt"
    INDEX_DIRECTORY = "data/faiss_index"
    
    try:
        build_and_save_index(
            file_path=INPUT_DOCUMENT, 
            output_dir=INDEX_DIRECTORY, 
            chunk_size=150, 
            overlap=30
        )
    except Exception as e:
        print(f"[-] Error crítico en el pipeline de indexación: {e}")