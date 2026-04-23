from langchain_ollama import OllamaLLM

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template='generate 5 interesting facts about {topic}',
    input_variables=['topic']

)

model = OllamaLLM(
    base_url="http://localhost:11434",
    model="llama2"
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic':'tennis'})

print(result)

chain.get_graph().print_ascii()