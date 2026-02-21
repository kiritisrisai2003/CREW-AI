import os
from dotenv import load_dotenv
from crewai import Agent
from langchain_openai import ChatOpenAI
from crewai_tools import YoutubeChannelSearchTool

# Load environment variables from .env (if used)
load_dotenv()

# Or set directly here (for testing only — avoid this in production)
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["OPENAI_MODEL_NAME"] = "gpt-3.5-turbo"

# Define the LLM (after setting the env variable)
llm = ChatOpenAI(model=os.environ["OPENAI_MODEL_NAME"], temperature=0.7)

#  Initialize YouTube search tool for a specific channel
yt_tool = YoutubeChannelSearchTool(youtube_channel_handle='@krishnaik06')

# Create blog researcher agent
blog_researcher = Agent(
    role='Blog Researcher from Youtube Videos',
    goal='Get the relevant video transcription for the topic {topic} from the provided YouTube channel',
    verbose=True,
    memory=True,
    backstory="Expert in understanding AI, Data Science, Machine Learning, and Gen AI videos and providing insights.",
    tools=[yt_tool],
    llm=llm,
    allow_delegation=True
)

# Create blog writer agent
blog_writer = Agent(
    role='Blog Writer',
    goal='Narrate compelling tech stories about the video topic {topic} from the YouTube content',
    verbose=True,
    memory=True,
    backstory="With a flair for simplifying complex topics, you craft engaging narratives that captivate and educate readers.",
    tools=[yt_tool],
    llm=llm,
    allow_delegation=False
)
