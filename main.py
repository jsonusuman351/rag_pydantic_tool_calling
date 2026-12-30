from dotenv import load_dotenv 
from fastapi import FastAPI
from pydantic import BaseModel,Field


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableParallel



load_dotenv()

app=FastAPI(
    title="simple rag with fastapi ",
    description="basic pdf rag pipeline exposed via rest api"
)

class QueryRequest(BaseModel):
    question:str=Field(...,min_length=2,description="user query")

class AnswerResponse(BaseModel):
    status:str
    result:str

PDF_path="data/sample.pdf"


loader=PyPDFLoader(PDF_path)
docs=loader.load()


splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
chunks=splitter.split_documents(docs)
embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vectorstore=InMemoryVectorStore.from_documents(chunks,embedding=embeddings)

retriever=vectorstore.as_retriever(search_kwargs={"k":2})

model=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser=StrOutputParser()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


prompt=ChatPromptTemplate.from_messages([
    ("system","generate response based on the given context only"),
    ("human","context:{context}\n\n,question:{question}")

])

rag_chain={
    "question":RunnablePassthrough(),
    "context":retriever|format_docs
}|prompt|model|parser


#query=input("input your query")

#response=rag_chain.invoke(query)

#print(response)
#print(response)


#end point resgiter

@app.get("/")
def home():
    return {"status":"online","message":"rag pipeline is working"}

@app.post("/ask",response_model=AnswerResponse)
def ask_question(req:QueryRequest):
    answer=rag_chain.invoke(req.question)
    return AnswerResponse(status="sucess 200",result=answer)








    
