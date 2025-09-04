from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers.utils.logging import set_verbosity_error
set_verbosity_error()


summarizer_pipeline = pipeline("summarization", model="facebook/bart-large-cnn", device=0)  
summarizer=HuggingFacePipeline(pipeline=summarizer_pipeline)

refinement_pipeline = pipeline("text2text-generation", model="google/flan-t5-small", device=0)
refiner=HuggingFacePipeline(pipeline=refinement_pipeline)

qa_pipeline=pipeline("question-answering", model="deepset/roberta-base-squad2", device=0)

summary_template = PromptTemplate.from_template("Summarize the following text in a {length} way:\n\n{text}")
summarizer_chain = summary_template | summarizer | refiner

text_to_summarize = input("\nEnter text to summarize:\n")
length = input("Enter summary length (e.g., short, detailed):\n")

summary=summarizer_chain.invoke({"text": text_to_summarize, "length": length})
print("\n🔹 **Generated Summary:**")
print(summary)

while True:
    question = input("\nEnter your question about the summary (or type 'exit' to quit):\n")
    if question.lower() == 'exit':
        break
    answer = qa_pipeline(question=question, context=summary)
    print("\n🔹 **Answer:**")
    print(answer['answer'])

































# from langchain_community.llms import OpenAI
# from dotenv import load_dotenv

# load_dotenv()
# def generate_pet_name():
#     llm = OpenAI(temperature=0.6)

#     name = llm("Suggest 2 names for a pet dog.")

#     return name
# if __name__ == "__main__":
#     print(generate_pet_name())