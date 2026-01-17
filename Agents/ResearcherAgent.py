from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from typing import List


class Researcher:
    def __init__(self):
        self.llm = ChatOllama(model="llama3.2", temperature=0)
        
    def research(self, question: str, context: List[str])-> str:
        prompt = ChatPromptTemplate.from_messages([(
                "system",
                """
                You are an AI assistant designed to provide precise and factual answers based on the given context.

                **Instructions:**
                - Answer the following question using only the provided context.
                - Be clear, concise, and factual.
                - Return as much information as you can get from the context.
                - Always answer only from context
                """
            ),
            (
                "human",
                "**Question:** {question}\n**Context:**\n{context}"
            )]
        )
        
        research_chain = prompt | self.llm
        response = research_chain.invoke({"question":question, "context":context})
        print(f"Researcher Agent: {response.content}")
        return response.content
    
if __name__ == "__main__":
    r = Researcher()
    question = "What is Backpropagation?",
    context = "Backpropagation is a supervised learning algorithm used to train neural networks..."
    response = r.research(question,context)
    print(response)