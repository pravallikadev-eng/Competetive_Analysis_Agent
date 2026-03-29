import google.generativeai as genai

class CompetitiveAnalysisAgent:
    def __init__(self, index):
        self.index = index
        self.query_engine = index.as_query_engine()
        self.history = []

    def reason_and_act(self, query: str):
        reasoning_steps = []

        # 🔹 Reasoning: Intent detection
        if "compare" in query.lower():
            intent = "comparison"
        elif "advantage" in query.lower() or "strength" in query.lower():
            intent = "strength_analysis"
        else:
            intent = "general_analysis"

        reasoning_steps.append(f"Detected intent: {intent}")

        # 🔹 Action: Retrieve relevant data
        retrieved_info = self.query_engine.query(query)
        reasoning_steps.append("Retrieved relevant competitor data")

        # 🔹 Action: Generate insight using Gemini
        prompt = f"""
        You are a competitive market analyst.
        Based on the following data, answer the query clearly and practically.

        Data:
        {retrieved_info}

        Query:
        {query}
        """

        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)

        final_answer = response.text

        reasoning_steps.append("Generated strategic insights using Gemini")

        self.history.append((query, final_answer))

        return reasoning_steps, final_answer

    def show_history(self):
        return self.history[-5:]
