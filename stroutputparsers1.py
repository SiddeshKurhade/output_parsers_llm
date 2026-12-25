import os

from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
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

prompt1 = template1.invoke({'topic':'Black Hole'})
result = model.invoke(prompt1)

prompt2 = template2.invoke({'text':result.content})

result = model.invoke(prompt2)
print(result.content)