# Zadanie 3
# Utwórz agenta z dwoma narzędziami dostępnymi:
# - ładowarką pdfów
# - narzędzie do streszcznia tekstów (tu moze być inny llm, dowolnie)
# Agent dostaje pdf (przykłąd w folderze: example.pdf) i zwraca streszczoną wersję użytkownikowi

def run():
    import os
    from pathlib import Path
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.messages import AIMessage
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.tools import tool
    from langchain_classic.agents import AgentExecutor, create_openai_tools_agent


    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    user_request = "Please load and summarize the PDF file: example.pdf"

    summarizer_llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    summary_prompt = ChatPromptTemplate([
        ("system", "You are an expert at summarizing texts. Write a short and clear summary of the given text."),
        ("user", "{text}"),
    ])

    summary_chain = summary_prompt | summarizer_llm | StrOutputParser()

    @tool("pdf-loader")
    def load_pdf(file_path):
        """
        Load a PDF file and return its text. Use this when user wants to read or summarize a PDF file.
        """
        try:
            pdf_path = Path(__file__).parent / file_path
            pages = PyPDFLoader(str(pdf_path)).load()
            return "\n".join(page.page_content for page in pages)
        except Exception as e:
            return f"Could not load PDF: {e}"

    @tool("summarize-text")
    def summarize_text(text):
        """
        Summarize a given text. Use this to create a short summary of a long text, for example the content of a loaded PDF.
        """
        return summary_chain.invoke({"text": text})

    tools = [load_pdf, summarize_text]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    prompt = ChatPromptTemplate([
        ("system", "You are a helpful AI bot. Your name is Bob. To summarize a PDF file, first load it with the pdf-loader tool, then summarize its text with the summarize-text tool."),
        ("user", "{question}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent,
                                   tools=tools,
                                   verbose=True)

    response = agent_executor.invoke({"question": user_request})
    answer = AIMessage(content=response["output"])

    print("User:", user_request)
    print("Bob:", answer.text)