# Arquitectura RAG Avanzada — Sistema de Consulta de FAQs (Módulo 2)

Este proyecto implementa una solución modular e independiente de Recuperación Aumentada por Generación (RAG). El sistema está diseñado para la ingesta de documentos planos (políticas y procedimientos), su fragmentación controlada por tokens, indexación vectorial local mediante FAISS y resolución de consultas automatizadas utilizando el modelo `gpt-4o-mini` a través de LangChain, garantizando un estricto control contra alucinaciones y un módulo de auditoría autónoma mediante un Agente Evaluador.

---

## 1. Estructura del Proyecto

El directorio del proyecto se organiza bajo la siguiente arquitectura modular e independiente:

```text
PI-HENRY-M2/
│
├── data/
│   ├── faq_document.txt     # Base de conocimiento (Políticas institucionales con ≥ 1000 palabras)
│   └── faiss_index/         # Índice vectorial local autogenerado por FAISS (index.faiss, index.pkl)
│
├── outputs/
│   └── sample_queries.json  # Al menos 3 pares reales de consulta-respuesta mostrando formato JSON de punta a punta
│
├── src/
│   ├── __init__.py
│   ├── build_index.py       # Pipeline de ingesta, segmentación por tokens y generación de base vectorial
│   └── query.py             # Pipeline de consulta al LLM y ejecución del Agente Evaluador
│
├── .env                     # Variables de entorno locales (Excluido de producción / gitignore)
├── requirements.txt         # Lista explícita de dependencias autorizadas
└── README.md                # Documentación técnica obligatoria del sistema

```

---

## 2. Configuración del Entorno (Setup)

### Requisitos Previos
* **Versión de Python:** Python 3.10 o superior.

### Instalación de Dependencias
Si utilizas el gestor `uv`, puedes sincronizar e instalar automáticamente todas las dependencias del proyecto ejecutando en la raíz:
```bash
uv sync
```

Nota: En caso de utilizar un entorno virtual tradicional con pip, puede instalar el manifiesto de dependencias autorizado ejecutando pip install -r requirements.txt.

**Activación del Entorno Virtual (macOS):**
```bash
source .venv/bin/activate
```

### Configuración de Credenciales y API Keys

Para la interacción segura con la API de generación, configure su variable de entorno mediante la terminal o persistiendo el valor localmente en el archivo `.env`:

* **Opción por Terminal (Exportación Directa):**
```bash
export OPENAI_API_KEY="tu_openai_api_key_aqui"
```


* **Opción por Archivo (Recomendado):** Cree un archivo `.env` en la raíz con el formato:
```env
OPENAI_API_KEY=tu_openai_api_key_aqui
```



---

## 3. Uso y Guía de Ejecución

Para ejecutar el pipeline completo de punta a punta, la terminal debe tener el entorno virtual activo y las variables cargadas. Ejecute de forma secuencial los siguientes comandos mediante el intérprete del entorno:

### Paso 1: Ejecutar el Pipeline de Indexación

Lee el documento base, procesa la segmentación y crea la base vectorial en la carpeta `data/`:

```bash
python src/build_index.py
```

![alt text](image.png)

### Paso 2: Ejecutar el Pipeline de Consultas y Agente Evaluador
Ejecuta el motor de búsqueda interactivo por consola. El sistema quedará esperando que ingreses cualquier pregunta de forma dinámica:

```bash
python src/query.py
```

![alt text](image-1.png)

### Comando de Ejemplo con Pregunta de Muestra

Al ejecutar el script anterior, la consola te solicitará una entrada. Puedes probar el sistema escribiendo directamente de la siguiente manera:

```bash
# ¿Cuál es el proceso formal para tramitar una solicitud de reembolso del servicio?
```

---

## 4. Decisiones Técnicas

* **Estrategia de Chunking (Segmentación de Texto):** Se implementó una fragmentación de tamaño fijo con solapamiento dinámico utilizando `TokenTextSplitter`. El tamaño de ventana se configuró a **150 tokens** por bloque con un solapamiento (overlap) de **30 tokens**. Esta aproximación basada en límites de tokens evita el truncamiento arbitrario de oraciones, manteniendo la coherencia conceptual exacta para los modelos de embedding.

* **Método de Búsqueda Vectorial:** En lugar de delegar la infraestructura a una base de datos en la nube, se construyó un almacén vectorial local empleando **FAISS (Facebook AI Similarity Search)**. El índice calcula la vecindad semántica más cercana de la consulta del usuario aplicando métricas de distancia sobre los vectores generados de forma local por la librería abierta `sentence-transformers` (`all-MiniLM-L6-v2`), garantizando respuestas deterministas de alta precisión en milisegundos.

---

## 5. Módulo de Supervisión: Agente Evaluador Autónomo

El sistema incluye un **Agente Evaluador Especializado** independiente que intercepta de forma inmediata cada salida generada por el pipeline RAG para auditar su calidad. Su funcionamiento técnico se detalla a continuación:

* **Mecanismo de Evaluación:** El agente toma como entradas la pregunta original del usuario, la respuesta en texto plano generada por el sistema RAG y los contenidos exactos de los fragmentos recuperados de la base vectorial (`chunks_related`).

* **Control de Alucinaciones:** Analiza de manera estricta si la respuesta del LLM está soportada fidedignamente por el contexto inyectado o si el modelo incurrió en alucinaciones o supuestos externos.

* **Salida Estructurada Forzada:** Mediante la configuración de la API de OpenAI (`response_format={"type": "json_object"}`), el agente evalúa los componentes y restringe su salida de forma obligatoria a un objeto JSON puro con dos claves estrictas:
  1. `score`: Un valor numérico entero del `0` al `10` que califica la fidelidad y precisión de la respuesta.
  2. `reason`: Un argumento de texto argumentativo (con una extensión mínima obligatoria de 50 caracteres) que justifica técnicamente el puntaje asignado.

  ![alt text](image-2.png)
