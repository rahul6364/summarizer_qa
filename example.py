# from transformers import pipeline
# from langchain_huggingface import HuggingFacePipeline
# from langchain.prompts import PromptTemplate
# from transformers.utils.logging import set_verbosity_error
# set_verbosity_error()

# # Load Hugging Face Summarization Pipeline
# model = pipeline("summarization", model="facebook/bart-large-cnn", device=0)

# # Wrap it inside LangChain
# llm = HuggingFacePipeline(pipeline=model)

# # Create the prompt template for summarization
# template = PromptTemplate.from_template(
#     "Summarize the following text in a way a {age} year old would understand:\n\n{text}"
# )

# summarizer_chain = template | llm

# # Get user input
# text_to_summarize = input("\nEnter text to summarize:\n")
# age = input("Enter target age for simplification:\n")

# # Execute the summarization chain
# summary = summarizer_chain.invoke({"text": text_to_summarize, "age": age})

# print("\n🔹 **Generated Summary:**")
# print(summary)

from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain.prompts import PromptTemplate
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
model = pipeline("summarization", model="facebook/bart-large-cnn")
# model=pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.1", device=0)
# model = pipeline(task="summarization", model="facebook/bart-large-cnn", device=0)
# model = pipeline("text-generation",
#                  model="google/flan-t5-small",   # small & works on RTX 2050
#                  device=0,
#                  max_new_tokens=200,
#                  torch_dtype=torch.float16)


# model=pipeline(task="summarization",model="facebook/bart-large-cnn",device=0)
# response=model("Summarize this text for me.")
# print(response)
llm=HuggingFacePipeline(pipeline=model)
template=PromptTemplate.from_template("explain {topic} in detail for a {age} year old")
chain= template | llm

topic=input("topic:")
age=input("age:")

response=chain.invoke({"topic": topic,"age": age})

print(response)