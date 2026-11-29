from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
from core.vector_store import build_vector_store, load_vector_store, get_retriever #core. was necessary because its not just only this rag_engine file uses vector_store module but bigger picture is that we can have another module which is in diff package can call or use this rag_engine module - which is main.py
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

model = ChatOpenAI(model="gpt-6-luna")
parser = StrOutputParser()

def format_docs(docs):
    return "\n".join(d.page_content for d in docs)


def build_rag_chain(transcript: str):

    vector_store = build_vector_store(transcript)
    retriever = get_retriever(vector_store, k=5)

    prompt = ChatPromptTemplate.from_messages(
        [(
            "system",
            """You are an expert meeting assistant. Answer the user's question 
            based ONLY on the meeting transcript context provided below.

            If the answer is not found in the context, say: 
            "I could not find this information in the meeting transcript."

            Always be concise and precise. If quoting someone, mention it clearly.
            Context from meeting transcript:
            {context}""",
        ),
        ("human", "{question}"),
    ]
    )
    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()} | prompt | model | parser
    )#RunnablePassthrough because here we are returning rag_chain not invoking it right here. so when we r going to use rag chain else where we need not bother to pass context since context is already been delt with here and what is left when passing while invoking is jsut question so...passthrough.

    return rag_chain


def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=5)
    
    prompt = ChatPromptTemplate.from_messages(
        [(
            "system",
                """You are an expert meeting assistant. Answer the user's question 
                based ONLY on the meeting transcript context provided below.
    
                If the answer is not found in the context, say: 
                "I could not find this information in the meeting transcript."
    
                Always be concise and precise. If quoting someone, mention it clearly.
                Context from meeting transcript:
                {context}""",
            ),
            ("human", "{question}"),
        ]
    )
    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()} 
        | prompt | model | parser
    )
    
    return rag_chain

def ask_question(rag_chain, question:str) -> str:
    print(f"Question : {question}")
    answer = rag_chain.invoke(question)
    print(f"answer :{answer}")
    return answer