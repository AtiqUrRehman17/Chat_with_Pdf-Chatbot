from langchain_community.vectorstores import Chroma
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain import retrievers
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import StructuredOutputParser
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the model using the API key explicitly
model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key = api_key)
# Chat model
llm = ChatGoogleGenerativeAI(model='gemini-1.5-flash',api_key=api_key)


loader = PyPDFLoader('NIPS-2017-attention-is-all-you-need-Paper.pdf')

parser = StrOutputParser()

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)

# Step 3 generate embaddings
vector_store = Chroma.from_documents(
    documents=splitter.split_documents(docs),
    embedding=model,
    persist_directory='MY_DB',
    collection_name='Sample'
)

retriver = vector_store.as_retriever(search_kwargs={'k':5})

tempelate = 'You are a Helpfull Assistant Your Job is to provide context aware answers to the user query form the uploaded document'
'If you Dont know the answer just say i dont know'
template = {
    "You are Helpfull Assistant provide information to the user query form the uploaded file.\n"
    "if the the answer is not avilable in the file just say I DON'T KNOW.\n"
    "{context}.\n"
    "{query}"
}
prompt = ChatPromptTemplate.from_template(tempelate)

# Create a prompt template for RAG
prompt = ChatPromptTemplate(template)
rag_chain = (
    {'context': retriver, "query": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

result = rag_chain.invoke('Why Self-Attention')
print(result)