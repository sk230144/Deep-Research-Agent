from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv()
from rich import print


tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """
     Search the web for recent and reliable information on a Topic. Returns Title, Urls and Snippet of the top result.
    """
    results = tavily.search(query=query,max_results=2)
    out = []
    for r in results["results"]:
        out.append(f"Title: {r['title']}\nUrl: {r['url']}\nSnippet: {r['content'][:300]}\n")
    return "\n".join(out)

print(web_search.invoke("What is the latest news on Cricket?"))