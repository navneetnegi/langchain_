import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# from langchain.prompts import ChatPromptTemplate
# from langchain.chains import LLMChain

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def main():
    print("Hello to the langchain learning")


if __name__ == "__main__":
    main()
