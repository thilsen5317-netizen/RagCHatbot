import os
from dotenv import load_dotenv
from langchain_community.document_loaders import S3DirectoryLoader

# Load environment variables
load_dotenv()

# Get S3 config from .env
BUCKET_NAME = os.getenv("my-rag-chatbot-docsenthil")
PREFIX = os.getenv("S3_PREFIX")
AWS_REGION = os.getenv("AWS_REGION")
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET = os.getenv("AWS_SECRET_ACCESS_KEY")

def load_documents():
    """Load all documents from S3 bucket"""
    print(f"📁 Loading from S3 bucket: {BUCKET_NAME}/{PREFIX}")
    
    try:
        loader = S3DirectoryLoader(
            bucket=BUCKET_NAME,
            prefix=PREFIX,
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET
        )
        
        # Load documents
        documents = loader.load()
        
        print(f"✅ Successfully loaded {len(documents)} documents!\n")
        
        # Show preview of loaded documents
        for i, doc in enumerate(documents, 1):
            print(f"📄 Document {i}:")
            print(f"   Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"   Content preview: {doc.page_content[:200]}...")
            print()
        
        return documents
    
    except Exception as e:
        print(f"❌ Error loading documents: {e}")
        print("Troubleshooting tips:")
        print("1. Check AWS credentials in .env file")
        print("2. Verify bucket name and prefix are correct")
        print("3. Ensure S3 bucket exists and has files")
        return []

if __name__ == "__main__":
    docs = load_documents()
