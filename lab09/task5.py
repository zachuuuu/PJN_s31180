# Zadanie 2
# 1) Załaduj klucz Gemini API key
# 2) Stwórz funkcję wiki-search, która przyjmuje temat zapytania i zwraca krótki opis z wikipedii
# 3) Tworzymy Agenta LangChain sugerowany model="gemini-2.5-flash"
# 4) Agent korzysta z narzędzia jeśli nie zna odpowiedzi
# 5) Agent zwraca odpwiedź 

def run():
    import os
    import wikipedia  
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.messages import AIMessage
    from langchain.tools import tool
    from langchain_classic.agents import AgentExecutor, create_openai_tools_agent


    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    user_inputs = [
        "Remind me to buy milk",
        "Tell me about Python programming",
        "Tell me about the Eiffel Tower"
    ]

    @tool("wiki-search")
    def wiki_search(topic):
        """
        Search Wikipedia for a topic and return a short description. Use this when you don't know the answer or need facts about a topic.
        """
        try:
            return wikipedia.summary(topic, sentences=3)
        except Exception as e:
            return f"Wikipedia search failed: {e}"

    tools = [wiki_search]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    prompt = ChatPromptTemplate([
        ("system", "You are a helpful AI bot. Your name is Bob. If you don't know the answer, use the wiki-search tool."),
        ("user", "{question}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent,
                                   tools=tools,
                                   verbose=True)

    for user_input in user_inputs:
        response = agent_executor.invoke({"question": user_input})
        answer = AIMessage(content=response["output"])

        print("User:", user_input)
        print("Bob:", answer.text)
        print()