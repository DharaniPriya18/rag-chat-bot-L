import streamlit as st
import os
#wrapper class of groq by langchain . just to standard all llm calls
from langchain_groq import ChatGroq
# loads data from webs , removes tags extracts texts 
from langchain_community.document_loaders import WebBaseLoader
# converts text into embeddings ollamaEmbeddings uses 
# nomic-embed-text — a BERT-style transformer encoder trained with contrastive learning
# mxbai-embed-large — also a transformer-based encoder
# all-minilm — a distilled sentence-transformer (MiniLM architecture)
from langchain_community.embeddings import OllamaEmbeddings
# split texts into smaller chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter
#This combines retrieved documents into the prompt sent to the LLM.
from langchain.chains.combine_documents import create_stuff_documents_chain
# Used to create prompts with placeholders.
from langchain_core.prompts import ChatPromptTemplate
# Creates the entire RAG pipeline.
from langchain.chains import create_retrieval_chain
# Vector db declaration , similarity search , nearest neighbor search
from langchain_community.vectorstores import FAISS
#to measure the time taken for the response
import time

#func to load the env var
from dotenv import load_dotenv
load_dotenv() #reads

groq_api_key=os.environ['GROQ_API_KEY']

#checks whether the vector db alrdy exits
if "vectors" not in st.session_state:
    #building the pipeline text to vector db
    # creates the loader object not yet downloaded 
    # loads the data from the web and creates the doc obj
    st.session_state.embeddings=OllamaEmbeddings(model="nomic-embed-text")
    st.session_state.loader=WebBaseLoader("https://docs.smith.langchain.com/")
    st.session_state.docs=st.session_state.loader.load()

    # doc split into chunks
    # selects the docs , here it is firrst 50
    # then fiass stores it in the name of vectors
    st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
    st.session_state.vectors=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)


#title,groq llm init,chatprompt
st.title("ChatGroq Demo")
llm=ChatGroq(groq_api_key=groq_api_key,
             model_name="llama-3.1-8b-instant")

prompt=ChatPromptTemplate.from_template(
"""
Answer the questions based on the provided context only.
Please provide the most accurate response based on the question
<context>
{context}
<context>
Questions:{input}

"""
)
# doc r stuffed into llm
document_chain = create_stuff_documents_chain(llm, prompt)
# converts fiasss into retriver obj
# before to this its just a fiass obj with .index,.docsote,embedding_function
# retriver just wraps it inside new thin obj
retriever = st.session_state.vectors.as_retriever()
#builds rag pipeline 
retrieval_chain = create_retrieval_chain(retriever, document_chain)

prompt=st.text_input("Input you prompt here")

if prompt:
    start=time.process_time()
    # user ques-> embed->faiss serch->top match chunk->prompt construct-> llm->ans
    response=retrieval_chain.invoke({"input":prompt})
    print("Response time :",time.process_time()-start)
    st.write(response['answer'])
    # It's a debug/transparency window that shows exactly which document chunks the retriever pulled, 
    # so you (and the user) can verify the answer is actually grounded in real retrieved text rather than 
    # trusting the LLM's output blindly.
    # the fed retrived chunks also be in th response so it is in collapsed form
    with st.expander("Document Similarity Search"):
        # Find the relevant chunks
        for i, doc in enumerate(response["context"]):
            st.write(doc.page_content)
            st.write("--------------------------------")
    