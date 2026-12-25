import os

from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()


model = ChatOllama(
    model="llama3.2:1b",
    temperature=0.7
)


#1st  prompt -> detailed report 
template1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)
#2nd prompt -> line summery
template2 = PromptTemplate(
    template='Write a 5 line summary on the following text. /n {text}',
    input_variables=['text']
)

parser = StrOutputParser()


# here we create the chain 
# first template1 output ->is passed to ->output is passed to model & model gives an output->
# then parser (parser can only get conten/string value) -> this content msg is passed to template2-> this output is passed to model ->
# then pass output to parser 
chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic':'black hole'})
print(result)