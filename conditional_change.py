from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal

load_dotenv()



model1 = ChatGroq(
    model="qwen/qwen3-32b")

parser = StrOutputParser()

class feedback(BaseModel):
    sentiment : Literal['positive','negative']=Field(description='give the sentiment of the feedback')

parser2= PydanticOutputParser(pydantic_object=feedback)

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)

classifier_chain = prompt1|model1|parser2

prompt2 = PromptTemplate(
    template='write an appropriate feedback to positive feedback\n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='write an appropriate feedback to negative feedback \n {feedback}',
    input_variables=['feedback']
)
branch_chain = RunnableBranch(
    (lambda x:x.sentiment=='positive',prompt2|model1|parser),
    (lambda x:x.sentiment=='negative',prompt3|model1|parser),
    RunnableLambda(lambda x:"could not get any sentiment")
)

chain = classifier_chain|branch_chain

result = chain.invoke({'feedback':'this thing is great'})
print(result)