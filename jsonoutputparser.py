import os

from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
load_dotenv()


model = ChatOllama(
    model="llama3.2:1b",
    temperature=0.7
)

parser = JsonOutputParser()

template = PromptTemplate(
    template='Give me the name, age & city of a fictional person \n {format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)


# prompt = template.format()
# result = model.invoke(prompt)
# final_result = parser.parse(result.content)

#instead of above 3 line use chain

chain = template | model | parser

final_result = chain.invoke({})
print(final_result)
print(type(final_result))


# one drawback is json structure is not specified 
# does not enforce schemas 
# so use StructuredOutputParser