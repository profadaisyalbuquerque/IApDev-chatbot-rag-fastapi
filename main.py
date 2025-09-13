import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFaceHub
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Carrega as variáveis de ambiente (o HUGGINGFACEHUB_API_TOKEN)
load_dotenv()

# Caminho para o banco de dados vetorial salvo
DB_FAISS_PATH = 'vectorstore/db_faiss'

# Define o modelo de Prompt para guiar o LLM
prompt_template = """
Use somente o contexto abaixo para responder à pergunta.
Se você não sabe a resposta com base no contexto, apenas diga "Desculpe, não encontrei a informação necessária nos meus documentos.", não tente inventar uma resposta.

Contexto: {context}

Pergunta: {question}

Resposta:
"""
PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

# Inicializa a aplicação FastAPI
app = FastAPI(
    title="Chatbot de FAQ com RAG",
    description="Uma API para responder perguntas sobre políticas da loja usando documentos internos.",
    version="1.0.0"
)

# Modelo Pydantic para o corpo da requisição
class Pergunta(BaseModel):
    texto: str

# Função para configurar a cadeia de QA (é chamada uma vez quando a API inicia)
def configurar_cadeia_qa():
    """
    Configura e retorna a cadeia de Pergunta e Resposta (QA).
    """
    try:
        embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2',
                                           model_kwargs={'device': 'cpu'})
        
        db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)

        llm = HuggingFaceHub(repo_id="google/flan-t5-large",
                             model_kwargs={"temperature": 0.1, "max_length": 512})

        chain_type_kwargs = {"prompt": PROMPT}
        
        qa_chain = RetrievalQA.from_chain_type(llm=llm,
                                               chain_type="stuff",
                                               retriever=db.as_retriever(search_kwargs={'k': 2}),
                                               chain_type_kwargs=chain_type_kwargs,
                                               return_source_documents=False)
        return qa_chain
    except Exception as e:
        # Lidar com erros de inicialização, como token não encontrado ou modelo inválido
        raise RuntimeError(f"Erro ao configurar a cadeia de QA: {e}")

# Configura a cadeia de QA uma vez para toda a aplicação
qa_chain = configurar_cadeia_qa()

@app.post("/perguntar", summary="Faz uma pergunta ao chatbot")
def fazer_pergunta(pergunta: Pergunta):
    """
    Recebe uma pergunta, processa através do pipeline RAG e retorna a resposta.
    """
    if not pergunta.texto:
        raise HTTPException(status_code=400, detail="O texto da pergunta não pode estar vazio.")

    try:
        resultado = qa_chain({"query": pergunta.texto})
        return {"resposta": resultado['result']}
    except Exception as e:
        # Em um app real, seria bom logar o erro `e`
        raise HTTPException(status_code=500, detail="Ocorreu um erro ao processar sua pergunta.")


# Rota raiz para uma mensagem de boas-vindas
@app.get("/", summary="Rota raiz")
def ler_raiz():
    return {"mensagem": "Bem-vindo à API do Chatbot de FAQ! Use o endpoint /docs para testar."}