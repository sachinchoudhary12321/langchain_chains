from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt1 = PromptTemplate(
    template='generate a detail report about {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='generate a 5 line summary for following text \n {text}',
    input_variables=['text']
)

model = OllamaLLM(
    base_url="http://localhost:11434",
    model="llama2"
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic':'f1 racing'})

print(result)

chain.get_graph().print_ascii()
