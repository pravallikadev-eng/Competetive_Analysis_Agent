from agent.rag import build_index
from agent.agent import CompetitiveAnalysisAgent

def main():
    print("\n🚀 Competitive Analysis Agent (Agentic RAG + Gemini)\n")

    index = build_index("data/competitors.csv")
    agent = CompetitiveAnalysisAgent(index)

    while True:
        user_input = input("\nEnter query (or 'history' / 'exit'): ")

        if user_input.lower() == "exit":
            print("👋 Exiting agent.")
            break

        if user_input.lower() == "history":
            for q, r in agent.show_history():
                print(f"\nQ: {q}\nA: {r}")
            continue

        steps, answer = agent.reason_and_act(user_input)

        print("\n🧠 Reasoning Steps:")
        for step in steps:
            print(" -", step)

        print("\n📊 Final Insight:")
        print(answer)

if __name__ == "__main__":
    main()
