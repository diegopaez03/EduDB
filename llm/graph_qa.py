import os
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM
from langchain_community.graphs import Neo4jGraph
from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = OllamaLLM(
    model=os.getenv("LLM_MODEL", "mistral:7b"),
    base_url=os.getenv("CLOUD_OLLAMA_URL", "http://localhost:11434"),
    temperature=float(os.getenv("TEMPERATURE", "0.2")),
)

graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USER", "neo4j"),
    password=os.getenv("NEO4J_PASSWORD"),
    refresh_schema=True,
)

# Prompt para GENERAR CYPHER (EduDB)
cypher_prompt = PromptTemplate(
    input_variables=["schema", "question"],
    template=(
        "Sos un experto en normalización (1FN/2FN/3FN) y Cypher.\n"
        "Usá SOLO etiquetas/relaciones/props del ESQUEMA provisto.\n\n"
        "ESQUEMA DEL GRAFO:\n{schema}\n\n"
        "REGLAS:\n"
        "- Si preguntan '¿qué evalúa 1FN/2FN/3FN?' consultá las relaciones REQUIERE y los Slots del criterio.\n"
        "- Para resultados de evaluación (CUMPLE/NO_CUMPLE) partí de una instancia de evaluación "
        "EVALUAR_FORMA_NORMAL y su relación con ESQUEMA y FORMA NORMAL.\n"
        "- De existir, devolvé también detalle (ej. atributos multivaluados, parciales, transitivas) si están en las relaciones.\n"
        "- Generá SOLO la consulta Cypher (sin explicaciones).\n\n"
        "PREGUNTA:\n{question}\n\n"
        "Cypher:"
    ),
)

# Prompt QA (respuesta natural)
qa_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Sos el asistente EduDB. Respondé en español, breve y claro, "
        "usando EXCLUSIVAMENTE el CONTEXTO recuperado del grafo.\n\n"
        "PREGUNTA:\n{question}\n\n"
        "CONTEXTO:\n{context}\n\n"
        "RESPUESTA:"
    ),
)

chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    cypher_prompt=cypher_prompt,
    qa_prompt=qa_prompt,
    top_k=5,
    verbose=False,
    return_direct=False,
    allow_dangerous_requests=False,
)

def ask_edudb(question: str) -> str:
    try:
        resp = chain.invoke({"query": question})
        return resp.get("result", str(resp))
    except Exception as e:
        return f"Ocurrió un error procesando la consulta: {e}"
