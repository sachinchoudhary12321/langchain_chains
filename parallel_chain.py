from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()



model1 = ChatGroq(
    model="qwen/qwen3-32b")

model2 = ChatGroq(
    model="meta-llama/llama-4-scout-17b-16e-instruct"
)

prompt1 = PromptTemplate(
    template='generate short and simple notes from the following text \n {text}',
    input_variables=['text']
)
prompt2 = PromptTemplate(
    template='generate 5 short question answer from the following text \n {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='merge the provided notes and quiz into a single document \n notes->{notes} and quiz->{quiz}', 
    input_variables=['notes','quiz']
)
parser = StrOutputParser()

parallel = RunnableParallel({
    'notes':prompt1|model1|parser,
    'quiz': prompt2 | model2 | parser
})
merge_chain = prompt3|model1|parser
chain = parallel|merge_chain
result = chain.invoke({
    'text':"""Machine learning (ML) is a field of study in artificial intelligence concerned with the development and study of statistical algorithms that can learn from data and generalize to unseen data, and thus perform tasks without explicit programming language instructions.[1] Within a subdiscipline of machine learning, advances in the field of deep learning have allowed neural networks, a class of statistical algorithms, to surpass many previous machine learning approaches in performance.

Statistics and mathematical optimisation (mathematical programming) methods compose the foundations of machine learning. Data mining is a related field of study, focusing on exploratory data analysis (EDA) through unsupervised learning.[3][4]

From a theoretical viewpoint, probably approximately correct learning provides a mathematical and statistical framework for describing machine learning. Most traditional machine learning and deep learning algorithms can be described as empirical risk minimisation under this framework."""
})

print(result)


chain.get_graph().print_ascii()