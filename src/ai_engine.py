from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from src.utils.logger import get_logger, handle_errors
import os

logger = get_logger("ai_engine")

class AIEngine:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            logger.warning("GROQ_API_KEY not found. AI features will be limited.")
            self.llm = None
        else:
            self.llm = ChatGroq(
                api_key=self.api_key,
                model_name="llama-3.3-70b-versatile",
                temperature=0.1
            )

    @handle_errors
    def generate_summary(self, feedback_context: str):
        """Generate high-level product insights from feedback."""
        if not self.llm: return "AI Engine not configured."
        
        prompt = ChatPromptTemplate.from_template("""
        You are a Product Information Specialist. Analyze the following customer reviews and provide:
        1. Top 3 common complaints.
        2. Top 3 most requested features or improvements.
        3. Overall sentiment summary.
        
        Feedback Context:
        {context}
        
        Respond in professional bullet points.
        """)
        
        chain = prompt | self.llm
        response = chain.invoke({"context": feedback_context})
        return response.content

    @handle_errors
    def answer_query(self, query: str, retrieved_docs: list):
        """Answer specific queries using RAG."""
        if not self.llm: return "AI Engine not configured."
        
        context = "\n".join([doc.page_content for doc in retrieved_docs])
        
        prompt = ChatPromptTemplate.from_template("""
        You are a Feedback Intelligence Analyst. Your goal is to answer questions using ONLY the provided feedback context.
        
        Guidelines:
        1. If the user asks for "worst" or "bad" things, look for reviews with negative sentiment or low ratings in the context.
        2. If you find even a single relevant review, explain it in detail.
        3. Only say "I don't have enough data" if there is absolutely NO mention of the topic at all.
        4. Be descriptive and cite specific patterns found in the feedback.
        
        Context from Reviews:
        {context}
        
        Question: {query}
        """)
        
        # Simple evaluation logic: Ask the LLM to rate its own confidence based on context
        evaluation_prompt = ChatPromptTemplate.from_template("""
        Evaluate the following answer for 'Answer Faithfulness' to the context.
        Provide a score from 0 to 1 and a brief reason.
        
        Context: {context}
        Answer: {answer}
        
        Respond only in JSON: {{"score": float, "reason": "string"}}
        """)
        
        chain = prompt | self.llm
        answer_response = chain.invoke({"context": context, "query": query})
        
        # Evaluate
        eval_chain = evaluation_prompt | self.llm | JsonOutputParser()
        try:
            eval_results = eval_chain.invoke({"context": context, "answer": answer_response.content})
        except:
            eval_results = {"score": "N/A", "reason": "Eval failed"}
            
        return {
            "answer": answer_response.content,
            "evaluation": eval_results
        }
    @handle_errors
    def generate_roadmap(self, feedback_data: str):
        """Generate a strategic product roadmap."""
        if not self.llm: return "AI Engine not configured."
        
        prompt = ChatPromptTemplate.from_template("""
        As a Product Strategist, convert the following feedback into a prioritized Roadmap.
        Use a table format: Feature/Fix | Impact (High/Med/Low) | Difficulty (High/Med/Low) | Rationale
        IMPORTANT: Provide text-only output. Do NOT use any emojis.
        
        Feedback Context:
        {context}
        """)
        
        chain = prompt | self.llm
        response = chain.invoke({"context": feedback_data})
        return response.content

    @handle_errors
    def generate_swot(self, feedback_data: str):
        """Perform a SWOT analysis based on feedback."""
        if not self.llm: return "AI Engine not configured."
        
        prompt = ChatPromptTemplate.from_template("""
        Analyze the following feedback and provide a professional SWOT analysis (Strengths, Weaknesses, Opportunities, Threats).
        Focus on competitive positioning. Provide text-only output without any emojis.
        
        Feedback:
        {context}
        """)
        
        chain = prompt | self.llm
        response = chain.invoke({"context": feedback_data})
        return response.content
