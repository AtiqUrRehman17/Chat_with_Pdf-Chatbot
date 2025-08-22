from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv
import shutil

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize models globally (so we don’t reload every time)
model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
llm = ChatGoogleGenerativeAI(model='gemini-1.5-flash', api_key=api_key)
parser = StrOutputParser()
prompt_template = "You are a helpful assistant. Provide answers using the uploaded document context. If you don't know, say 'I DON'T KNOW'.\nContext: {context}\nQuery: {query}"
prompt = ChatPromptTemplate.from_template(prompt_template)

# Global variable to store the RAG chain
rag_chain = None

@app.get("/")
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return JSONResponse({"status": "error", "message": "Please upload a PDF file."})

    # Save the uploaded file temporarily
    file_path = f"uploads/{file.filename}"
    os.makedirs("uploads", exist_ok=True)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Load PDF and create vector store
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    vector_store = Chroma.from_documents(
        documents=splitter.split_documents(docs),
        embedding=model,
        persist_directory='MY_DB',
        collection_name='Sample'
    )
    retriever = vector_store.as_retriever(search_kwargs={'k':5})

    global rag_chain
    rag_chain = (
        {'context': retriever, "query": RunnablePassthrough()}
        | prompt
        | llm
        | parser
    )

    return JSONResponse({"status": "success", "message": f"{file.filename} uploaded successfully!"})

@app.post("/ask")
async def ask(request: Request):
    data = await request.json()
    question = data.get("question")
    if not question:
        return JSONResponse({"answer": "Please ask a valid question."})

    global rag_chain
    if rag_chain is None:
        return JSONResponse({"answer": "No PDF uploaded yet."})

    result = rag_chain.invoke(question)
    return JSONResponse({"answer": result})
