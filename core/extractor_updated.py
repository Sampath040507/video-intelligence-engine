from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")
parser = StrOutputParser()


# 1. Split lengthy transcripts into smaller chunks
def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter( chunk_size=5000, chunk_overlap=100 )
    return splitter.split_text(transcript)


# 2. Build an LCEL chain
def build_chain(system_prompt: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}")
    ])
    chain = prompt | model | parser
    return chain


# 3. Generic Map-Reduce extraction function
def extract_in_chunks(transcript: str, extraction_prompt: str, final_prompt: str) -> str:

    chunks = split_transcript(transcript) # MAP: Split transcript  

    # PART1 - MAP: Extract information from each chunk
    map_chain = build_chain(extraction_prompt)  

    partial_results = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"Processing chunk {i}/{len(chunks)}...")
        result = map_chain.invoke({"text": chunk})
        partial_results.append(result)

    # If there is only one chunk, no need for another LLM call
    if len(partial_results) == 1:
        return partial_results[0]

    # PART2 - REDUCE: Combine extracted information
    combined_text = "\n\n".join(partial_results)
    reduce_chain = build_chain(final_prompt)

    final_result = reduce_chain.invoke({"text": combined_text})

    return final_result


# 4. Extract action items
def extract_action_items(transcript: str) -> str:

    extraction_prompt = (
        "You are an expert meeting analyst. "
        "Analyze this portion of a meeting transcript and extract "
        "all explicitly mentioned action items.\n\n"
        "For each action item, provide:\n"
        "- Task description\n"
        "- Owner (who is responsible)\n"
        "- Deadline (if mentioned, otherwise write 'Not specified')\n\n"
        "Do not invent owners, tasks, or deadlines. "
        "If responsibility is unclear, write 'Not specified'. "
        "If no action items are found, say 'No action items found.'"
    )

    final_prompt = (
        "You are an expert meeting analyst. "
        "Consolidate the action items extracted from different "
        "portions of the same meeting transcript.\n\n"
        "Instructions:\n"
        "- Remove duplicate action items caused by overlapping chunks.\n"
        "- Preserve distinct tasks, even if they have similar descriptions.\n"
        "- Preserve task descriptions, owners and deadlines.\n"
        "- Do not invent missing information.\n"
        "- If the same task has additional owner or deadline details "
        "in another chunk, combine the available information.\n\n"
        "Format the final result as a numbered list with:\n"
        "- Task description\n"
        "- Owner\n"
        "- Deadline\n\n"
        "If no action items were found, say 'No action items found.'"
    )

    return extract_in_chunks(transcript, extraction_prompt, final_prompt)


# 5. Extract key decisions
def extract_key_decisions(transcript: str) -> str:

    extraction_prompt = (
        "You are an expert meeting analyst. "
        "Analyze this portion of a meeting transcript and extract "
        "all explicitly made key decisions.\n\n"
        "For each decision, briefly explain what was decided. "
        "Do not confuse suggestions, proposals or discussions "
        "with finalized decisions.\n"
        "Do not invent decisions.\n"
        "If none are found, say 'No key decisions found.'"
    )

    final_prompt = (
        "You are an expert meeting analyst. "
        "Consolidate the key decisions extracted from different "
        "portions of the same meeting transcript.\n\n"
        "Instructions:\n"
        "- Remove duplicate decisions.\n"
        "- Preserve distinct decisions.\n"
        "- Do not convert suggestions or proposals into decisions.\n"
        "- Do not introduce information that was not extracted.\n\n"
        "Format the final result as a numbered list.\n"
        "If no key decisions were found, say 'No key decisions found.'"
    )

    return extract_in_chunks(transcript, extraction_prompt, final_prompt)


# 6. Extract unresolved questions
def extract_questions(transcript: str) -> str:

    extraction_prompt = (
        "You are an expert meeting analyst. "
        "Analyze this portion of a meeting transcript and extract "
        "all unresolved questions and topics requiring follow-up.\n\n"
        "Include questions that were raised but not answered, "
        "and issues explicitly left for further discussion.\n"
        "Do not include questions that were already answered.\n"
        "Do not invent questions.\n"
        "If none are found, say 'No open questions found.'"
    )

    final_prompt = (
        "You are an expert meeting analyst. "
        "Consolidate the unresolved questions extracted from "
        "different portions of the same meeting transcript.\n\n"
        "Instructions:\n"
        "- Remove duplicate questions.\n"
        "- Preserve distinct unresolved topics.\n"
        "- Do not include questions that were answered.\n"
        "- Do not invent additional questions.\n\n"
        "Format the final result as a numbered list.\n"
        "If none were found, say 'No open questions found.'"
    )

    return extract_in_chunks( transcript, extraction_prompt, final_prompt )


# 7. Test the extraction pipeline
if __name__ == "__main__":
    with open("test.txt", "r", encoding="utf-8") as file:
        transcript = file.read()

    print("\n========== ACTION ITEMS ==========\n")
    print(extract_action_items(transcript))

    print("\n========== KEY DECISIONS ==========\n")
    print(extract_key_decisions(transcript))

    print("\n========== OPEN QUESTIONS ==========\n")
    print(extract_questions(transcript))