from dotenv import load_dotenv
load_dotenv()
import os

keys=['AWS_REGION','AWS_ACCESS_KEY_ID','AWS_SECRET_ACCESS_KEY','OPENAI_API_KEY','OPENAI_MODEL','BEDROCK_KNOWLEDGE_BASE_ID']
for k in keys:
    val = os.getenv(k)
    if val:
        print(f"{k}: SET")
    else:
        print(f"{k}: MISSING")
