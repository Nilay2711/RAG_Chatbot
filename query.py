from dotenv import load_dotenv
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_community.vectorstores import  FAISS

load_dotenv()

embeddings = OpenAIEmbeddings()

vectorstores = FAISS.load_local("faiss_index",embeddings,allow_dangerous_deserialization=True)

retriver = vectorstores.as_retriever(search_kwargs={"k":3})

llm = ChatOpenAI()

query = input("Ask a Question : ")

docs = retriver.invoke(query)

context = "\n".join([doc.page_content for doc in docs])

prompt = f"""
Alright, So I want you to act as an English Teacher and a mastermind. I will provide you with a context and a question. If the question is out of context then you can reply as "Sorry, This Question is not related to the subject." Other wise I want you to reply in a proper manner. The answer should be in proper and easy to understand language. Dont use much difficult words. 

The Context is {context} and the question is {query}. Now Make sure to keep your answer short and simple. Dont over-explain it, Unless asked to. 
"""

response = llm.invoke(prompt)

print(f"Answer : {response.content}")