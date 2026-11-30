from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv
load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")
parser = StrOutputParser()

# This approach helps prevent context-window limitations by avoiding the need to send the entire transcript of a lengthy audio recording to the model in a single request.
def split_transcript(transcript:str)->list:
    splitter = RecursiveCharacterTextSplitter(chunk_size= 3000, chunk_overlap=100)
    return splitter.split_text(transcript)

def summarize(transcript:str)->str:
    #summary of each chunk
    map_prompt = ChatPromptTemplate.from_messages(
        [
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ]
    )

    map_chain = map_prompt | model | parser

    chunk_list = split_transcript(transcript)
    chunk_summaries= [map_chain.invoke({"text":chunk}) for chunk in chunk_list]

    #generate a combined summary using combined summary text:
    combined_summary_text = "\n\n".join(chunk_summaries) #join expects an iterable

    combined_prompt = ChatPromptTemplate.from_messages(
        [
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one final professional meeting summary in bullet points.",
        ),
        ("human", "{text}"),
    ]
    )
    combined_chain = combined_prompt | model | parser
    return combined_chain.invoke({"text":combined_summary_text})

def generate_title(transcript:str)->str:
    title_prompt = ChatPromptTemplate.from_messages([
                 (
                    "system",
                    "Based on the meeting transcript, generate a short professional meeting title "
                    "(max 8 words). Only return the title, nothing else.",
                ),
                ("human", "{text}"),
            ])

    title_chain = ( title_prompt | model | parser )
    return title_chain.invoke({"text": transcript[:2000]})


#testing
if __name__ == "__main__":
    with open("test.txt", "r") as x:
        t = x.read()
    print(summarize(t)) 
