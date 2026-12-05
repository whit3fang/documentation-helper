import asyncio
import certifi
import os
import re
import requests
import ssl
import time
from typing import Any, Dict, List


from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
from langchain_text_splitters import RecursiveCharacterTextSplitter

from logger import (Colors, log_error, log_info, log_warning, log_header, log_success)


# Configure SSL context to use certifi certificates.
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = OpenAIEmbeddings(
    model="text=embedding-3-small", show_progress_bar=True, chunk_size=50, retry_min_seconds=10
)

vector_store = PineconeVectorStore(index_name="langchain-docs", embedding=embeddings)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

LLMS_TXT = 'https://docs.langchain.com/llms.txt'

def get_documentation_urls() -> List[str]:
    """Find every page of LangChain Python docs page through sites llms.txt."""
    llms_txt = requests.get(LLMS_TXT, timeout=30).text
    python_line = next(line for line in llms_txt.splitlines() if "Build / Python" in line)
    python_index = re.search(r"\((https://\S+?\.txt)", python_line).group(1)
    index = requests.get(python_index, timeout=30).text
    # Return all .md files that start with https://docs.langchain.com/oss/python
    return re.findall(r"\((https://docs\.langchain\.com/oss/python\S+?\.md)\)", index)


def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract."""
    return [urls[i : i + chunk_size] for i in range(0, len(urls), chunk_size)]

async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract one batch of URLs witj TavilyExtract."""
    log_info(f"TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs")
    response = await tavily_extract.ainvoke(input={"urls": urls})
    results = response.get("results", [])
    log_success(f"TavilyExtract: Complete batch {batch_num} - Processed {len(results)} URLs")
    return results

async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain Document."""
    log_header("DOCUMENT EXTRACTION PHASE")
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_docs = []
    for batch_num, batch_results in enumerate(results, start=1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Exception while processing batch {batch_num} - {batch_results}")
            continue

        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Skipping {result.get('url')} - no content")
                continue

            all_docs.append(
                Document(
                    page_content=result.get("raw_content"),
                    metadata={"source": result.get("url")},
                )
            )

    log_success(f"TavilyExtractL Extracted {len(all_docs)} documents")

    return all_docs




async def main():
    """Main async function to orchestrate ingestion process."""
    log_header("DOCUMENTS INGESTION PIPELINE")

    log_info(f"llms.txt: Reading the documentation index from {LLMS_TXT}", Colors.PURPLE)
    urls = get_documentation_urls()
    log_success(f"llms.txt: Found {len(urls)} documentation pages")

    url_batches = chunk_urls(urls, chunk_size=20)
    start = time.perf_counter()
    all_docs = await async_extract(url_batches)
    end = time.perf_counter()
    log_info(f"Elapsed time: {end - start:.6f} seconds")



if __name__ == "__main__":
    asyncio.run(main())
