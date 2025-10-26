from dotenv import load_dotenv
import os
from pinecone import Pinecone

load_dotenv()
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
# 如果已有同名索引请先删除或使用新名字
pc.create_index(name="navigateu-courses", dimension=1536, metric="cosine")
print("Created index navigateu-courses with dimension 1536")
# ...existing code...