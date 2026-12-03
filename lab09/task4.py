# Zadanie 1
# Uwaga: zadanie może być wykonane na przeróżne sposoby
# Stwórz Agenta AI, który zapamięta konwersacje - zarówno prompty użytkownika jak i własne odpowiedzi
# Przetestuj na podanej kowersacji

def run():
    import os
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.messages import HumanMessage, AIMessage
    from langchain_classic.agents import AgentExecutor, create_openai_tools_agent


    load_dotenv() 
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    
    # Test rozmowy
    messages = [
        "My name is John",
        "I live in Berlin",
        "Where do I live and what is my name?"
    ]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    tools = []

    prompt = ChatPromptTemplate([
        ("system", "You are a helpful AI bot. Your name is Bob."),
        MessagesPlaceholder("chat_history"),
        ("user", "{question}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent,
                                   tools=tools,
                                   verbose=True)

    chat_history = []

    for message in messages:
        response = agent_executor.invoke({"question": message, "chat_history": chat_history})
        answer = AIMessage(content=response["output"])

        chat_history.append(HumanMessage(content=message))
        chat_history.append(answer)

        print("User:", message)
        print("Bob:", answer.text)
        print()