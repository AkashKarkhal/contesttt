import os
from crewai import Agent, Task, Crew, LLM
from dotenv import load_dotenv

from tools import get_campaign_ads, get_campaign_brief

load_dotenv()

llm = LLM(
model="gemini/gemini-3.5-flash-lite",    
api_key=os.getenv("GEMINI_API_KEY")
)


def analyze_campaign(campaign_id):

    ads = get_campaign_ads(campaign_id)
    brief = get_campaign_brief(campaign_id)

    marketing_agent = Agent(
        role="Marketing Campaign Analyst",
        goal="Analyze campaign information and recommend improvements",
        backstory="Expert in digital advertising and campaign optimization.",
        llm=llm,
        verbose=True
    )

    task = Task(
        description=f"""
        Analyze this marketing campaign.

        Campaign ID: {campaign_id}

        Client Brief:
        {brief}

        Available Ads:
        {ads.to_string(index=False)}

        Explain:
        1. What the campaign wants to achieve.
        2. Which ads are available.
        3. What performance evidence is still needed.
        4. What should be analyzed before allocating budget.

        Do not invent performance numbers.
        """,
        expected_output="A concise campaign analysis",
        agent=marketing_agent
    )

    crew = Crew(
        agents=[marketing_agent],
        tasks=[task],
        verbose=True
    )

    return crew.kickoff()