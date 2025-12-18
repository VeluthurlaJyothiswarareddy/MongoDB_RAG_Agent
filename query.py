import argparse
from pymongo import MongoClient
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
import params


# # Process arguments
parser = argparse.ArgumentParser(description='Atlas Vector Search Demo')
parser.add_argument('-q', '--question', help="The question to ask")
args = parser.parse_args()

if args.question is None:
    # Some questions to try...
    query = "How big is the telecom company?"
    query = "Who started AT&T?"
    #query = "Where is AT&T based?"
    #query = "What venues are AT&T branded?"
    #query = "How big is BofA?"
    #query = "When was the financial institution started?"
    #query = "Does the bank have an investment arm?"
    #query = "Where does the bank's revenue come from?"
    #query = "Tell me about charity."
    #query = "What buildings are BofA branded?"

else:
    query = args.question

print("\nYour question:")
print("-------------")
print(query)

# Initialize MongoClient 
client = MongoClient(params.mongodb_conn_string)
collection = client[params.db_name][params.collection_name]

# Initialize vector store
embeddings = OpenAIEmbeddings(
    openai_api_key=params.openrouter_api_key,
    openai_api_base=params.openrouter_base_url,
    model=params.EMBEDDING_MODEL
)

vectorStore = MongoDBAtlasVectorSearch(
    collection,
    embeddings,
    index_name=params.index_name
)

# perform a similarity search btwn the embedding of the query and the embeddings of the documents
print("\nQuery Response:")
print("-----------------------")

# retrieve the data matching the user query embedding
docs = vectorStore.max_marginal_relevance_search(query, k=1)

print(docs[0].metadata['title'])
print(docs[0].page_content)

print("----------------------------------------------")

# docs = vectorStore.similarity_search(query, k = 1)
# print("\nAI Response:")
# print("-----------")
# print(docs[0].page_content)


# Contextual Compression
llm = ChatOpenAI(
    openai_api_key=params.openrouter_api_key,
    openai_api_base=params.openrouter_base_url,
    model=params.LLM_MODEL,
    temperature=0
)

# Rate Limits exceeds(quota based) (Given this document and this query, extract only the relevants)
# The LLM never invents, it only selects.
# compressor = LLMChainExtractor.from_llm(llm)
# compression_retriever = ContextualCompressionRetriever(
#     base_compressor=compressor,
#     base_retriever=vectorStore.as_retriever()
# )
# compressed_docs = compression_retriever.invoke(query)


print("\nAI Response:")
print("-----------")
# print("compressed_docs:", compressed_docs)
# print(compressed_docs[0].page_content)