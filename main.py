from dotenv import load_dotenv
load_dotenv()

from langchain_core import __version__ as langchain_core_version

print(f"LangChain Core version: {langchain_core_version}")


model_name = "gemini-3.1-flash-lite"

from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model=model_name)
response = llm.invoke("Say setup complete in a sentence.")
print(response.content[0]['text'])
