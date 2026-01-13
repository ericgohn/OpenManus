from typing import Dict, List, Optional

from pydantic import Field

from app.agent.research_lab import (
    DataAnalystAgent,
    LatexWriterAgent,
    LibrarianAgent,
    PrincipalInvestigatorAgent,
    ReviewerAgent,
)
from app.flow.base import BaseFlow
from app.logger import logger


class PaperFlow(BaseFlow):
    """
    Orchestrates the creation of a scientific paper using a multi-agent team.
    """

    def __init__(self, **kwargs):
        # Initialize the team
        agents = {
            "pi": PrincipalInvestigatorAgent(),
            "librarian": LibrarianAgent(),
            "analyst": DataAnalystAgent(),
            "writer": LatexWriterAgent(),
            "reviewer": ReviewerAgent(),
        }
        super().__init__(agents=agents, **kwargs)

    async def execute(self, input_text: str) -> str:
        """
        Executes the scientific method flow.
        input_text: The path to the data file or a description of the goal.
        """
        logger.info("Starting Scientific Paper Flow")

        # 0. Setup
        pi = self.agents["pi"]
        analyst = self.agents["analyst"]
        librarian = self.agents["librarian"]
        writer = self.agents["writer"]
        reviewer = self.agents["reviewer"]

        # Phase 1: Discovery (Data Analysis)
        logger.info("Phase 1: Discovery (Data Analysis)")
        analysis_result = await analyst.run(
            f"Load the data from '{input_text}'. Summarize it and generate usage charts (histograms/boxplots) "
            "for key variables. Save the charts. Report the statistical findings."
        )
        logger.info(f"Analysis Complete: {analysis_result[:100]}...")

        # Phase 2: Hypothesis & Plan (PI)
        logger.info("Phase 2: Hypothesis Formulation")
        hypothesis = await pi.run(
            f"Based on these findings:\n{analysis_result}\n\n"
            "Formulate a scientific hypothesis and a specialized search query for the Librarian "
            "to find related literature."
        )

        # Phase 3: Deep Research (Librarian)
        logger.info("Phase 3: Deep Literature Research")
        research_summary = await librarian.run(
            f"The PI's hypothesis is: {hypothesis}\n"
            "Search for relevant papers, read them, and add them to the KnowledgeBase. "
            "Summarize the key evidence that supports or refutes this hypothesis."
        )

        # Phase 4: Writing (Writer)
        logger.info("Phase 4: Drafting Paper")
        # We break this down usually, but for the demo we'll try a one-shot or section-by-section
        draft_request = (
            f"Write a complete scientific paper in LaTeX.\n"
            f"Hypothesis: {hypothesis}\n"
            f"Data Findings: {analysis_result}\n"
            f"Literature Evidence: {research_summary}\n"
            "Structure: Abstract, Introduction, Methods, Results (include figures), Discussion, References.\n"
            "Use \\textbf for headers. Ensure you use \\cite{} and valid BibTeX."
        )
        draft_result = await writer.run(draft_request)

        # Phase 5: Review (Reviewer)
        logger.info("Phase 5: Peer Review")
        review_feedback = await reviewer.run(
            f"Review the following execution log and the generated LaTeX file (if available).\n"
            f"Writer Output: {draft_result}\n"
            "Critique the logic and citations. If it's good, say 'APPROVE'. If not, list the issues."
        )

        if "APPROVE" in review_feedback:
            return f"Paper generated and approved!\nFinal Output: {draft_result}"
        else:
            # Optional: Loop back to writer (omitted for simple MVP flow)
            return f"Paper generated but needs revision.\nReviewer Feedback: {review_feedback}"
