from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

# Caminhos para os dados e para o banco de dados vetorial
DATA_PATH = "dados/"
DB_FAISS_PATH = "vectorstore/db_faiss"

# Função para criar o banco de dados vetorial
def create_vector_db():
    """
    Cria um banco de dados vetorial a partir dos documentos de texto.
    """
    # Carrega os documentos da pasta 'dados'
    loader = DirectoryLoader(DATA_PATH, glob='*.txt', loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    documents = loader.load()
    print(f"Carregados {len(documents)} documentos.")

    # Divide os documentos em pedaços menores (chunks)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    print(f"Documentos divididos em {len(texts)} pedaços.")

    # Define o modelo de embeddings que será usado (do Hugging Face)
    embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2',
                                       model_kwargs={'device': 'cpu'})

    # Cria o banco de dados FAISS a partir dos textos e embeddings
    db = FAISS.from_documents(texts, embeddings)

    # Salva o banco de dados localmente
    db.save_local(DB_FAISS_PATH)
    print(f"Banco de dados vetorial criado e salvo em {DB_FAISS_PATH}")

if __name__ == "__main__":
    create_vector_db()